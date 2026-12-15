# SPDX-License-Identifier: MIT
"""Solver-agnostic generic adapters & symmetric Solver Registry loader for polybench.

Enables running ANY polynomial solver invocable from Python, CLI (any language),
or C++ headers inside Jupyter/Colab/CI with per-case hang/timeout isolation,
without coupling polybench core to any concrete solver library.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import select
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .adapter import (
    CAP_COMPLEX_COEFFS,
    CAP_NONE,
    CAP_REAL_ONLY,
    MultiLaneRequest,
    MultiLaneResponse,
    SolveStatus,
    SolverAdapter,
    SolverMetadata,
)
from .format import NumericType


def _repo_root_hint() -> Path:
    """Locate the polybench repository root containing `adapters/registry.json` if present."""
    here = Path(__file__).resolve()
    for p in (here.parents[2], here.parents[1], Path.cwd()):
        if (p / "adapters" / "registry.json").is_file():
            return p
    return here.parents[2]


def load_registry(registry_path: Optional[Union[str, Path]] = None) -> List[Dict[str, Any]]:
    """Load the symmetric Solver Registry (`adapters/registry.json`), sorted alphabetically by id."""
    p = Path(registry_path) if registry_path else (_repo_root_hint() / "adapters" / "registry.json")
    data = json.loads(p.read_text(encoding="utf-8"))
    solvers = list(data.get("solvers", []))
    solvers.sort(key=lambda s: str(s.get("id", "")).lower())
    return solvers


def get_solver_entry(solver_id: str, registry_path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Look up a single solver entry by id in the Solver Registry."""
    key = solver_id.strip().lower()
    for entry in load_registry(registry_path):
        if str(entry.get("id", "")).lower() == key:
            return entry
    raise KeyError(f"Solver {solver_id!r} not found in polybench registry.")


class CallableAdapter(SolverAdapter):
    """Universal Python callable adapter (NumPy, SciPy, PyTorch, JAX, Julia, Rust-PyO3, etc.).

    `fn` receives ascending coefficients `c` (`1D np.ndarray` of length `D+1` when `batched=False`,
    or `2D np.ndarray` of shape `(D+1, N)` SoA ascending when `batched=True`) and returns either:
      - `roots`: 1D array of `D` roots (or `(N, D)` when batched), OR
      - `(roots, nreal)` tuple for real-roots-only solvers.
    """

    def __init__(
        self,
        name: str,
        fn: Callable[..., Any],
        *,
        version: str = "custom",
        isa: str = "python",
        precision_bits: int = 53,
        supports_complex: bool = True,
        real_only: bool = False,
        batched: bool = False,
    ) -> None:
        self._name = name
        self._fn = fn
        self._version = version
        self._isa = isa
        self._precision_bits = precision_bits
        self._supports_complex = supports_complex and (not real_only)
        self._real_only = real_only
        self._batched = batched
        self.timeout_cases: List[str] = []

    def metadata(self) -> SolverMetadata:
        caps = CAP_NONE
        if self._supports_complex:
            caps |= CAP_COMPLEX_COEFFS
        if self._real_only:
            caps |= CAP_REAL_ONLY
        return SolverMetadata(
            name=self._name,
            version=self._version,
            isa=self._isa,
            threads=1,
            coeff_type=NumericType.FP32 if self._precision_bits <= 24 else NumericType.FP64,
            precision_bits=self._precision_bits,
            caps=caps,
            ascending=True,
        )

    def solve(self, req: MultiLaneRequest, resp: MultiLaneResponse) -> SolveStatus:
        if req.is_complex and not self._supports_complex:
            return SolveStatus.UNSUPPORTED

        if self._batched and req.degree > 0:
            res = self._fn(req.flat_view())
            if isinstance(res, tuple) and len(res) == 2:
                roots_arr, nreal_arr = res
                roots_arr = np.asarray(roots_arr, dtype=np.complex128)
                resp.nreal = np.asarray(nreal_arr, dtype=np.int32)
                resp.set_flat_roots(roots_arr)
            else:
                resp.set_flat_roots(np.asarray(res, dtype=np.complex128))
            return SolveStatus.OK

        if self._real_only:
            resp.nreal = np.zeros(req.num_polys, dtype=np.int32)
        lat = np.full(req.num_polys, np.nan, dtype=np.float64)

        for m in range(req.num_lanes):
            for t, c in enumerate(req.lane(m)):
                idx = resp.poly_index(m, t)
                deg = len(c) - 1
                t0 = time.perf_counter_ns()
                res = self._fn(c)
                t1 = time.perf_counter_ns()
                lat[idx] = float(t1 - t0)
                if isinstance(res, tuple) and len(res) == 2:
                    r_raw, nr = res
                    nr_i = max(0, min(deg, int(nr)))
                    z = np.zeros(deg, dtype=np.complex128)
                    r_arr = np.asarray(r_raw, dtype=np.complex128).ravel()
                    if nr_i > 0:
                        z[:nr_i] = r_arr[:nr_i]
                    resp.roots[idx] = z
                    if resp.nreal is not None:
                        resp.nreal[idx] = nr_i
                else:
                    r_arr = np.asarray(res, dtype=np.complex128).ravel()
                    if len(r_arr) < deg:
                        z = np.zeros(deg, dtype=np.complex128)
                        z[: len(r_arr)] = r_arr
                        if resp.nreal is not None:
                            resp.nreal[idx] = len(r_arr)
                        resp.roots[idx] = z
                    else:
                        resp.roots[idx] = r_arr[:deg]
                        if resp.nreal is not None:
                            resp.nreal[idx] = int(np.sum(np.abs(r_arr[:deg].imag) <= 1e-12 * np.maximum(1.0, np.abs(r_arr[:deg].real))))
        resp.case_latency_ns = lat
        return SolveStatus.OK


class SubprocessCliAdapter(SolverAdapter):
    """Language-agnostic CLI solver adapter using JSON-lines over stdin/stdout with per-case timeouts.

    Protocol (1 JSON object per line):
      -> stdin:  {"case_id": "...", "degree": D, "is_complex": false, "coeffs": [c0, ..., cD]}
                 (complex coeffs encoded as [[re0, im0], ...])
      <- stdout: {"status": "ok"|"timeout"|"error", "roots": [[re, im], ...], "nreal": k}

    If a polynomial exceeds `timeout_s`, the worker process is terminated and restarted,
    `case_id` is recorded in `self.timeout_cases`, and its roots are set to NaN so
    `polybench` flags the hang cleanly without freezing Jupyter/Colab.
    """

    def __init__(
        self,
        name: str,
        cmd: Sequence[str],
        *,
        version: str = "cli",
        isa: str = "subprocess-jsonl",
        precision_bits: int = 53,
        supports_complex: bool = True,
        real_only: bool = False,
        supported_degrees: Optional[Sequence[int]] = None,
        timeout_s: float = 2.0,
        env: Optional[Dict[str, str]] = None,
    ) -> None:
        self._name = name
        self._cmd = [str(x) for x in cmd]
        self._version = version
        self._isa = isa
        self._precision_bits = precision_bits
        self._supports_complex = supports_complex and (not real_only)
        self._real_only = real_only
        self._supported_degrees = set(supported_degrees) if supported_degrees is not None else None
        self._timeout_s = float(timeout_s)
        self._env = env
        self.timeout_cases: List[str] = []
        self.error_cases: Dict[str, str] = {}

    def metadata(self) -> SolverMetadata:
        caps = CAP_NONE
        if self._supports_complex:
            caps |= CAP_COMPLEX_COEFFS
        if self._real_only:
            caps |= CAP_REAL_ONLY
        return SolverMetadata(
            name=self._name,
            version=self._version,
            isa=self._isa,
            threads=1,
            coeff_type=NumericType.FP32 if self._precision_bits <= 24 else NumericType.FP64,
            precision_bits=self._precision_bits,
            caps=caps,
            ascending=True,
        )

    def _spawn(self) -> subprocess.Popen[str]:
        proc_env = os.environ.copy()
        if self._env:
            proc_env.update(self._env)
        return subprocess.Popen(
            self._cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=proc_env,
        )

    def _readline_with_timeout(self, proc: subprocess.Popen[str], timeout_s: float) -> Optional[str]:
        assert proc.stdout is not None
        if os.name == "posix":
            rlist, _, _ = select.select([proc.stdout], [], [], timeout_s)
            if not rlist:
                return None
            return proc.stdout.readline()
        # Windows fallback: use a helper thread for non-blocking readline
        import queue
        import threading

        q: "queue.Queue[str]" = queue.Queue(maxsize=1)

        def _reader() -> None:
            try:
                q.put(proc.stdout.readline())  # type: ignore[union-attr]
            except Exception:
                q.put("")

        th = threading.Thread(target=_reader, daemon=True)
        th.start()
        try:
            return q.get(timeout=timeout_s)
        except queue.Empty:
            return None

    def solve(self, req: MultiLaneRequest, resp: MultiLaneResponse) -> SolveStatus:
        if req.is_complex and not self._supports_complex:
            return SolveStatus.UNSUPPORTED
        if self._supported_degrees is not None and req.degree > 0 and req.degree not in self._supported_degrees:
            return SolveStatus.UNSUPPORTED

        if self._real_only:
            resp.nreal = np.zeros(req.num_polys, dtype=np.int32)
        lat = np.full(req.num_polys, np.nan, dtype=np.float64)

        proc = self._spawn()
        try:
            for m in range(req.num_lanes):
                for t, c in enumerate(req.lane(m)):
                    idx = resp.poly_index(m, t)
                    deg = len(c) - 1
                    cid = req.case_ids[idx] if idx < len(req.case_ids) else f"poly_{idx}"
                    if self._supported_degrees is not None and deg not in self._supported_degrees:
                        resp.roots[idx] = np.full(deg, np.nan + 0j, dtype=np.complex128)
                        continue

                    if req.is_complex:
                        c_enc: Any = [[float(z.real), float(z.imag)] for z in c]
                    else:
                        c_enc = [float(x) for x in c]
                    payload = json.dumps({
                        "case_id": cid,
                        "degree": deg,
                        "is_complex": bool(req.is_complex),
                        "coeffs": c_enc,
                    }) + "\n"

                    if proc.poll() is not None:
                        proc = self._spawn()
                    assert proc.stdin is not None
                    t_req0 = time.perf_counter_ns()
                    try:
                        proc.stdin.write(payload)
                        proc.stdin.flush()
                    except BrokenPipeError:
                        proc = self._spawn()
                        assert proc.stdin is not None
                        t_req0 = time.perf_counter_ns()
                        proc.stdin.write(payload)
                        proc.stdin.flush()

                    # Allow slight extra grace beyond inner alarm() if worker uses fork+alarm
                    line = self._readline_with_timeout(proc, self._timeout_s + 0.5)
                    t_req1 = time.perf_counter_ns()
                    if not line:
                        try:
                            proc.kill()
                            proc.wait(timeout=1.0)
                        except Exception:
                            pass
                        if cid not in self.timeout_cases:
                            self.timeout_cases.append(cid)
                        resp.roots[idx] = np.full(deg, np.nan + 0j, dtype=np.complex128)
                        if resp.nreal is not None:
                            resp.nreal[idx] = -1
                        proc = self._spawn()
                        continue

                    obj = json.loads(line)
                    st = str(obj.get("status", "ok"))
                    if st == "timeout":
                        if cid not in self.timeout_cases:
                            self.timeout_cases.append(cid)
                        resp.roots[idx] = np.full(deg, np.nan + 0j, dtype=np.complex128)
                        if resp.nreal is not None:
                            resp.nreal[idx] = -1
                        continue
                    if st != "ok":
                        self.error_cases[cid] = str(obj.get("reason", st))
                        resp.roots[idx] = np.full(deg, np.nan + 0j, dtype=np.complex128)
                        if resp.nreal is not None:
                            resp.nreal[idx] = -1
                        continue

                    raw_roots = obj.get("roots", [])
                    z = np.zeros(deg, dtype=np.complex128)
                    for k, pair in enumerate(raw_roots[:deg]):
                        if isinstance(pair, (list, tuple)) and len(pair) >= 2:
                            re_v = float("nan") if pair[0] is None else float(pair[0])
                            im_v = float("nan") if pair[1] is None else float(pair[1])
                            z[k] = complex(re_v, im_v)
                        else:
                            re_v = float("nan") if pair is None else float(pair)
                            z[k] = complex(re_v, 0.0)
                    resp.roots[idx] = z
                    if resp.nreal is not None:
                        nr = obj.get("nreal", len(raw_roots))
                        resp.nreal[idx] = max(0, min(deg, int(nr)))
                    if "solve_ns" in obj and obj["solve_ns"] is not None:
                        lat[idx] = float(obj["solve_ns"])
                    else:
                        lat[idx] = float(t_req1 - t_req0)
        finally:
            try:
                if proc.stdin:
                    proc.stdin.close()
                proc.wait(timeout=1.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        resp.case_latency_ns = lat
        return SolveStatus.OK


_CPP_JSONL_HARNESS_TEMPLATE = r"""
// Auto-generated polybench cached C++ JSONL troubleshooting harness (MIT)
#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>
#if defined(__unix__) || defined(__APPLE__)
#include <sys/wait.h>
#include <unistd.h>
#define PB_HAS_POSIX_FORK 1
#else
#define PB_HAS_POSIX_FORK 0
#endif

__INCLUDES__

namespace pb_bridge {

static bool parse_double_array(const std::string& line, std::vector<double>& out) {
    out.clear();
    auto pos = line.find("\"coeffs\"");
    if (pos == std::string::npos) return false;
    auto lb = line.find('[', pos);
    auto rb = line.find(']', lb);
    if (lb == std::string::npos || rb == std::string::npos) return false;
    std::string sub = line.substr(lb + 1, rb - lb - 1);
    std::replace(sub.begin(), sub.end(), ',', ' ');
    std::istringstream iss(sub);
    double v;
    while (iss >> v) out.push_back(v);
    return !out.empty();
}

static bool parse_cmplx_array(const std::string& line, std::vector<std::complex<double>>& out) {
    out.clear();
    auto pos = line.find("\"coeffs\"");
    if (pos == std::string::npos) return false;
    auto lb = line.find('[', pos);
    if (lb == std::string::npos) return false;
    std::size_t i = lb + 1;
    while (i < line.size()) {
        auto p0 = line.find('[', i);
        if (p0 == std::string::npos) break;
        auto p1 = line.find(']', p0);
        if (p1 == std::string::npos) break;
        std::string sub = line.substr(p0 + 1, p1 - p0 - 1);
        std::replace(sub.begin(), sub.end(), ',', ' ');
        std::istringstream iss(sub);
        double re = 0.0, im = 0.0;
        if (iss >> re >> im) out.emplace_back(re, im);
        i = p1 + 1;
    }
    return !out.empty();
}

struct SolveOut {
    int nreal = 0;
    double solve_ns = 0.0;
    std::vector<std::complex<double>> roots;
};

static SolveOut user_solve(int degree, bool is_complex,
                           const std::vector<double>& c_real,
                           const std::vector<std::complex<double>>& c_cmplx) {
    SolveOut out;
    out.roots.assign(static_cast<std::size_t>(degree), {0.0, 0.0});
    (void)is_complex; (void)c_real; (void)c_cmplx;
    __SOLVE_BODY__
    return out;
}

static void emit_json(const SolveOut& res) {
    std::cout << "{\"status\":\"ok\",\"nreal\":" << res.nreal
              << ",\"solve_ns\":" << std::setprecision(9) << res.solve_ns << ",\"roots\":[";
    std::cout << std::setprecision(17);
    for (std::size_t i = 0; i < res.roots.size(); ++i) {
        if (i) std::cout << ",";
        double re = std::isfinite(res.roots[i].real()) ? res.roots[i].real() : 0.0;
        double im = std::isfinite(res.roots[i].imag()) ? res.roots[i].imag() : 0.0;
        if (!std::isfinite(res.roots[i].real()) || !std::isfinite(res.roots[i].imag())) {
            std::cout << "[null,null]";
        } else {
            std::cout << "[" << re << "," << im << "]";
        }
    }
    std::cout << "]}\n" << std::flush;
}

} // namespace pb_bridge

int main(int argc, char** argv) {
    unsigned int timeout_sec = 2;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--timeout") {
            timeout_sec = static_cast<unsigned int>(std::max(1, std::atoi(argv[i + 1])));
        }
    }
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        bool is_complex = (line.find("\"is_complex\": true") != std::string::npos ||
                           line.find("\"is_complex\":true") != std::string::npos);
        std::vector<double> c_real;
        std::vector<std::complex<double>> c_cmplx;
        int deg = 0;
        if (is_complex) {
            if (!pb_bridge::parse_cmplx_array(line, c_cmplx) || c_cmplx.size() < 2) {
                std::cout << "{\"status\":\"error\",\"reason\":\"parse_complex\"}\n" << std::flush;
                continue;
            }
            deg = static_cast<int>(c_cmplx.size()) - 1;
        } else {
            if (!pb_bridge::parse_double_array(line, c_real) || c_real.size() < 2) {
                std::cout << "{\"status\":\"error\",\"reason\":\"parse_real\"}\n" << std::flush;
                continue;
            }
            deg = static_cast<int>(c_real.size()) - 1;
        }

#if PB_HAS_POSIX_FORK
        int pipefd[2];
        if (pipe(pipefd) != 0) {
            std::cout << "{\"status\":\"error\",\"reason\":\"pipe\"}\n" << std::flush;
            continue;
        }
        pid_t pid = fork();
        if (pid == 0) {
            close(pipefd[0]);
            alarm(timeout_sec);
            auto t0 = std::chrono::steady_clock::now();
            auto res = pb_bridge::user_solve(deg, is_complex, c_real, c_cmplx);
            auto t1 = std::chrono::steady_clock::now();
            double solve_ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
            int nr = res.nreal;
            int cnt = static_cast<int>(res.roots.size());
            std::vector<double> buf(static_cast<std::size_t>(3 + 2 * cnt));
            buf[0] = static_cast<double>(nr);
            buf[1] = static_cast<double>(cnt);
            buf[2] = solve_ns;
            for (int k = 0; k < cnt; ++k) {
                buf[static_cast<std::size_t>(3 + 2 * k)] = res.roots[static_cast<std::size_t>(k)].real();
                buf[static_cast<std::size_t>(3 + 2 * k + 1)] = res.roots[static_cast<std::size_t>(k)].imag();
            }
            ssize_t w = write(pipefd[1], buf.data(), buf.size() * sizeof(double));
            (void)w;
            close(pipefd[1]);
            _exit(0);
        }
        close(pipefd[1]);
        int status = 0;
        waitpid(pid, &status, 0);
        if (WIFSIGNALED(status)) {
            close(pipefd[0]);
            if (WTERMSIG(status) == SIGALRM) {
                std::cout << "{\"status\":\"timeout\"}\n" << std::flush;
            } else {
                std::cout << "{\"status\":\"error\",\"reason\":\"signal_" << WTERMSIG(status) << "\"}\n" << std::flush;
            }
            continue;
        }
        std::vector<double> buf(static_cast<std::size_t>(3 + 2 * deg), 0.0);
        ssize_t nread = read(pipefd[0], buf.data(), buf.size() * sizeof(double));
        close(pipefd[0]);
        if (nread < static_cast<ssize_t>(3 * sizeof(double))) {
            std::cout << "{\"status\":\"error\",\"reason\":\"short_read\"}\n" << std::flush;
            continue;
        }
        pb_bridge::SolveOut res;
        res.nreal = static_cast<int>(buf[0]);
        int cnt = std::min(deg, std::max(0, static_cast<int>(buf[1])));
        res.solve_ns = buf[2];
        res.roots.resize(static_cast<std::size_t>(deg), {0.0, 0.0});
        for (int k = 0; k < cnt; ++k) {
            res.roots[static_cast<std::size_t>(k)] = {
                buf[static_cast<std::size_t>(3 + 2 * k)],
                buf[static_cast<std::size_t>(3 + 2 * k + 1)]
            };
        }
        pb_bridge::emit_json(res);
#else
        (void)timeout_sec;
        auto t0 = std::chrono::steady_clock::now();
        auto res = pb_bridge::user_solve(deg, is_complex, c_real, c_cmplx);
        auto t1 = std::chrono::steady_clock::now();
        res.solve_ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
        pb_bridge::emit_json(res);
#endif
    }
    return 0;
}
"""


def build_cpp_cli_adapter(
    name: str,
    *,
    includes_cpp: str,
    solve_body_cpp: str,
    header_urls: Optional[Dict[str, str]] = None,
    include_dirs: Optional[Sequence[Union[str, Path]]] = None,
    link_flags: Optional[Sequence[str]] = None,
    cxx_flags: Optional[Sequence[str]] = None,
    compiler: Optional[str] = None,
    cache_dir: Optional[Union[str, Path]] = None,
    version: str = "cpp",
    isa: str = "g++-cli",
    supports_complex: bool = True,
    real_only: bool = False,
    supported_degrees: Optional[Sequence[int]] = None,
    timeout_s: float = 2.0,
) -> SubprocessCliAdapter:
    """Compile a self-contained C++ solver snippet ONCE into a cached CLI runner binary
    with per-case POSIX fork()+alarm() hang isolation, returning a `SubprocessCliAdapter`."""
    cdir = Path(cache_dir) if cache_dir else (Path.home() / ".cache" / "polybench" / "cpp_adapters")
    cdir.mkdir(parents=True, exist_ok=True)

    cxx = compiler or os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++") or "c++"
    src_code = (
        _CPP_JSONL_HARNESS_TEMPLATE
        .replace("__INCLUDES__", includes_cpp)
        .replace("__SOLVE_BODY__", solve_body_cpp)
    )
    key_blob = json.dumps({
        "name": name,
        "src": src_code,
        "urls": header_urls or {},
        "inc": [str(p) for p in (include_dirs or [])],
        "link": list(link_flags or []),
        "flags": list(cxx_flags or []),
        "cxx": cxx,
    }, sort_keys=True).encode("utf-8")
    h = hashlib.sha256(key_blob).hexdigest()[:16]
    work_dir = cdir / f"{name}_{h}"
    work_dir.mkdir(parents=True, exist_ok=True)

    bin_path = work_dir / ("runner.exe" if os.name == "nt" else "runner")
    if not bin_path.is_file():
        if header_urls:
            for fname, url in header_urls.items():
                dst = work_dir / fname
                dst.parent.mkdir(parents=True, exist_ok=True)
                if not dst.is_file():
                    urllib.request.urlretrieve(url, dst)
        src_path = work_dir / "runner.cpp"
        src_path.write_text(src_code, encoding="utf-8")
        cmd = [cxx, "-std=c++17", "-O3", f"-I{work_dir}"]
        for d in (include_dirs or []):
            cmd.append(f"-I{d}")
        if cxx_flags:
            cmd.extend(cxx_flags)
        cmd.extend([str(src_path), "-o", str(bin_path)])
        if link_flags:
            cmd.extend(link_flags)
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"Failed to compile C++ adapter {name!r}:\n{res.stderr}")

    return SubprocessCliAdapter(
        name=name,
        cmd=[str(bin_path), "--timeout", str(max(1, int(math.ceil(timeout_s))))],
        version=version,
        isa=isa,
        supports_complex=supports_complex,
        real_only=real_only,
        supported_degrees=supported_degrees,
        timeout_s=timeout_s,
    )


def load_yuksel_cypoly_adapter(
    *,
    commit: str = "62da186e0b2f2d3673d1f18386c66caf5798cd9b",
    x_error: float = 1e-12,
    timeout_s: float = 2.0,
    include_dir: Optional[Union[str, Path]] = None,
    cache_dir: Optional[Union[str, Path]] = None,
) -> SubprocessCliAdapter:
    """Convenience loader for Cem Yuksel's MIT `cyPolynomial.h` with per-case hang protection.

    Point `commit` at any branch/SHA of `cemyuksel/cyCodeBase` (or pass local `include_dir`)
    to reproduce issues or verify fixes in 1 click inside Jupyter/Colab.
    """
    urls = None if include_dir else {
        "cyPolynomial.h": f"https://raw.githubusercontent.com/cemyuksel/cyCodeBase/{commit}/cyPolynomial.h",
        "cyCore.h": f"https://raw.githubusercontent.com/cemyuksel/cyCodeBase/{commit}/cyCore.h",
    }
    includes = """
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wtype-limits"
#pragma GCC diagnostic ignored "-Wparentheses"
#endif
#include "cyPolynomial.h"
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif
"""
    body = f"""
    const double x_err = {x_error:.17g};
    double r[20] = {{}};
    int nr = 0;
    switch (degree) {{
        case 1:  nr = cy::PolynomialRoots<1, double>(r, c_real.data(), x_err); break;
        case 2:  nr = cy::PolynomialRoots<2, double>(r, c_real.data(), x_err); break;
        case 3:  nr = cy::PolynomialRoots<3, double>(r, c_real.data(), x_err); break;
        case 4:  nr = cy::PolynomialRoots<4, double>(r, c_real.data(), x_err); break;
        case 5:  nr = cy::PolynomialRoots<5, double>(r, c_real.data(), x_err); break;
        case 6:  nr = cy::PolynomialRoots<6, double>(r, c_real.data(), x_err); break;
        case 8:  nr = cy::PolynomialRoots<8, double>(r, c_real.data(), x_err); break;
        case 10: nr = cy::PolynomialRoots<10, double>(r, c_real.data(), x_err); break;
        case 12: nr = cy::PolynomialRoots<12, double>(r, c_real.data(), x_err); break;
        case 16: nr = cy::PolynomialRoots<16, double>(r, c_real.data(), x_err); break;
        case 20: nr = cy::PolynomialRoots<20, double>(r, c_real.data(), x_err); break;
        default: nr = 0; break;
    }}
    nr = std::max(0, std::min(degree, nr));
    out.nreal = nr;
    for (int k = 0; k < nr; ++k) out.roots[static_cast<std::size_t>(k)] = {{r[k], 0.0}};
"""
    return build_cpp_cli_adapter(
        name=f"yuksel-cyPoly-{commit[:8]}",
        includes_cpp=includes,
        solve_body_cpp=body,
        header_urls=urls,
        include_dirs=[include_dir] if include_dir else None,
        cache_dir=cache_dir,
        version=commit[:8],
        isa="cy-rolle-newton",
        supports_complex=False,
        real_only=True,
        supported_degrees=[1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20],
        timeout_s=timeout_s,
    )
