#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Generate the collaborative Jupyter/Colab troubleshooting notebooks in polybench/notebooks/."""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf


REPO_ROOT = Path(__file__).resolve().parent.parent
NB_DIR = REPO_ROOT / "notebooks"


def _make_nb(cells):
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb.cells = cells
    return nb


def build_workbench_notebook() -> Path:
    colab_url = (
        "https://colab.research.google.com/github/cristianburrini/polybench/"
        "blob/master/notebooks/polybench_workbench.ipynb"
    )
    cells = [
        nbf.v4.new_markdown_cell(
            f"# `polybench` Interactive Solver Evaluation & Troubleshooting Workbench\n\n"
            f"[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]({colab_url})\n\n"
            "Welcome to **`polybench`** — an open, MIT-licensed, solver-neutral evaluation workbench for "
            "univariate polynomial root-finders backed by 256-bit / 512-bit dual-oracle `.pbench` shards.\n\n"
            "Use this notebook to:\n"
            "1. Browse the **symmetric Solver Registry** (with links & install commands for open-source and commercial solvers).\n"
            "2. Wrap **any solver** in Python (`CallableAdapter`), any language/CLI (`SubprocessCliAdapter`), or C++ (`build_cpp_cli_adapter`) with per-case hang/timeout isolation.\n"
            "3. Inspect an **inline troubleshooting dashboard** and **visual complex-plane / $P(x)$ diagnostics** for any failing `case_id`."
        ),
        nbf.v4.new_code_cell(
            "# Environment bootstrap (works both locally inside polybench repo and in Google Colab)\n"
            "import os, sys, subprocess\n"
            "from pathlib import Path\n\n"
            "REPO_ROOT = None\n"
            "for cand in [Path.cwd(), Path.cwd().parent, Path.cwd().parent.parent]:\n"
            "    if (cand / 'python' / 'polybench').is_dir():\n"
            "        REPO_ROOT = cand\n"
            "        break\n"
            "if REPO_ROOT is None:\n"
            "    REPO_ROOT = Path('/content/polybench')\n"
            "    if not REPO_ROOT.is_dir():\n"
            "        subprocess.check_call(['git', 'clone', '--depth', '1', 'https://github.com/cristianburrini/polybench.git', str(REPO_ROOT)])\n"
            "    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'numpy', 'matplotlib'])\n\n"
            "for p in [str(REPO_ROOT / 'python'), str(REPO_ROOT)]:\n"
            "    if p not in sys.path:\n"
            "        sys.path.insert(0, p)\n\n"
            "import numpy as np\n"
            "import polybench as pb\n"
            "print(f'polybench {pb.__version__} ready from {REPO_ROOT}')"
        ),
        nbf.v4.new_markdown_cell(
            "## 1. Symmetric Solver Registry\n\n"
            "All registered solvers are listed alphabetically with identical metadata fields. "
            "Community PRs adding new solvers to `adapters/registry.json` are welcome."
        ),
        nbf.v4.new_code_cell(
            "pb.notebook.show_solver_registry(REPO_ROOT / 'adapters' / 'registry.json')\n"
        ),
        nbf.v4.new_markdown_cell(
            "## 2. Select Curated 256-bit Oracle Datasets\n\n"
            "Shards are fetched on demand (or loaded from local `datasets_out/` / cache) and SHA-256 verified."
        ),
        nbf.v4.new_code_cell(
            "CACHE_DIR = REPO_ROOT / 'datasets_out' if (REPO_ROOT / 'datasets_out').is_dir() else Path('/tmp/polybench_cache')\n"
            "store = pb.DatasetStore.from_manifests([REPO_ROOT / 'manifests' / 'public_manifest.json'], cache_dir=CACHE_DIR)\n"
            "DATASET_IDS = ['quartic_toms_table1_26', 'quartic_near_biquad_stress', 'quartic_extreme_scales']\n"
            "datasets = store.select(ids=DATASET_IDS)\n"
            "for ds in datasets:\n"
            "    print(f'{ds.dataset_id:30s} | polys={ds.num_polys:4d} | deg={ds.header.degree_min}..{ds.header.degree_max} | oracle={ds.header.oracle_bits}b')"
        ),
        nbf.v4.new_markdown_cell(
            "## 3. Plug In Any Solver (Python Callable, Community Adapter, or Any Language CLI)\n\n"
            "Below we compare:\n"
            "- **`numpy-batched-eigvals`** (from `adapters/python/numpy_adapters.py`)\n"
            "- **`ferrari-closed-form-numpy`** (illustrating closed-form instability on TOMS Table 1 & near-biquadratic stress)\n"
            "- **Custom 1-line `pb.CallableAdapter`** wrapping `np.roots` (showing how any Python/Julia/PyO3 solver plugs in)\n"
            "- *(Optional)* `polypp` wheel automatically included if installed (`pip install polypp`)."
        ),
        nbf.v4.new_code_cell(
            "from adapters.python.numpy_adapters import NumpyBatchedEigvalsAdapter, FerrariNumpyAdapter\n\n"
            "custom_callable = pb.CallableAdapter(\n"
            "    'custom-np-roots',\n"
            "    lambda c_asc: np.roots(c_asc[::-1]),\n"
            "    version=np.__version__,\n"
            "    isa='python-callable',\n"
            ")\n\n"
            "adapters = [\n"
            "    NumpyBatchedEigvalsAdapter(),\n"
            "    FerrariNumpyAdapter(),\n"
            "    custom_callable,\n"
            "]\n"
            "try:\n"
            "    import polypp  # noqa: F401\n"
            "    from adapters.python.polypp_py_adapter import PolyppBatchAdapter\n"
            "    adapters.append(PolyppBatchAdapter(precision_bits=53, omp=True))\n"
            "    print('Detected optional polypp wheel -> added to comparison')\n"
            "except ImportError:\n"
            "    pass\n\n"
            "runner = pb.Runner(evaluators=[\n"
            "    pb.ForwardAccuracyEvaluator(),\n"
            "    pb.BackwardStabilityEvaluator(),\n"
            "    pb.RealRootEvaluator(),\n"
            "    pb.PerformanceEvaluator(warmup=1, repeats=2),\n"
            "])\n"
            "report = runner.compare(\n"
            "    adapters,\n"
            "    datasets,\n"
            "    mode='sample',\n"
            "    per_dataset=64,\n"
            "    gate=pb.GatePolicy(max_bwd_err=1e-10, max_non_finite=0.0),\n"
            ")\n"
            "pb.notebook.show_troubleshooting_dashboard(report, title='Workbench Troubleshooting Dashboard')\n"
        ),
        nbf.v4.new_markdown_cell(
            "## 4. Visual Root-Plane & $y = P(x)$ Case Inspector\n\n"
            "Pick any failing `case_id` to visually compare the 256-bit oracle roots against a solver's roots "
            "on both the complex plane and the real-axis curve $y = \\operatorname{asinh}(P(x)/s)$."
        ),
        nbf.v4.new_code_cell(
            "%matplotlib inline\n"
            "import matplotlib.pyplot as plt\n\n"
            "ds_map = {d.dataset_id: d for d in datasets}\n"
            "ds_nb = ds_map['quartic_near_biquad_stress']\n"
            "sample_case = ds_nb.case_ids[0]\n"
            "req_one = pb.MultiLaneRequest(ds_nb.subset_lanes([0]))\n"
            "resp_one = pb.MultiLaneResponse(req_one)\n"
            "FerrariNumpyAdapter().solve(req_one, resp_one)\n\n"
            "fig = pb.notebook.plot_case_diagnostics(\n"
            "    ds_nb, sample_case,\n"
            "    solver_roots=resp_one.roots[0],\n"
            "    solver_name='ferrari-closed-form-numpy',\n"
            ")\n"
            "plt.show()\n"
        ),
    ]
    out = NB_DIR / "polybench_workbench.ipynb"
    out.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(_make_nb(cells), out)
    return out


def build_yuksel_repro_notebook() -> Path:
    colab_url = (
        "https://colab.research.google.com/github/cristianburrini/polybench/"
        "blob/master/notebooks/repros/yuksel_cyPolynomial_toms_audit.ipynb"
    )
    cells = [
        nbf.v4.new_markdown_cell(
            f"# Interactive Repro: Cem Yuksel `cyPolynomial.h` on ACM TOMS 1010 & Extreme-Scale Quartics\n\n"
            f"[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]({colab_url})\n\n"
            "This is a **100% solver-neutral** reproducibility notebook built on MIT-licensed [`polybench`](https://github.com/cristianburrini/polybench). "
            "It evaluates [`cemyuksel/cyCodeBase`](https://github.com/cemyuksel/cyCodeBase) (`cyPolynomial.h`) directly against "
            "256-bit dual-oracle (MPFR + MPSolve) reference roots with **raw unnormalized IEEE-754 double coefficients** and "
            "**per-case 2-second POSIX `fork()+alarm()` timeout isolation** so infinite loops are caught cleanly instead of freezing the kernel.\n\n"
            "**To test a fix:** simply change `CY_COMMIT` in Cell 1 to any branch or commit SHA on `cemyuksel/cyCodeBase` and click **Run All**."
        ),
        nbf.v4.new_code_cell(
            "# === Configuration (change CY_COMMIT to verify any fix branch/commit in 1 click) ===\n"
            "CY_COMMIT = '62da186e0b2f2d3673d1f18386c66caf5798cd9b'\n"
            "X_ERROR   = 1e-12\n"
            "TIMEOUT_S = 2.0\n"
        ),
        nbf.v4.new_code_cell(
            "# Bootstrap polybench (works both in Google Colab and locally)\n"
            "import os, sys, subprocess\n"
            "from pathlib import Path\n\n"
            "REPO_ROOT = None\n"
            "for cand in [Path.cwd(), Path.cwd().parent, Path.cwd().parent.parent]:\n"
            "    if (cand / 'python' / 'polybench').is_dir():\n"
            "        REPO_ROOT = cand\n"
            "        break\n"
            "if REPO_ROOT is None:\n"
            "    REPO_ROOT = Path('/content/polybench')\n"
            "    if not REPO_ROOT.is_dir():\n"
            "        subprocess.check_call(['git', 'clone', '--depth', '1', 'https://github.com/cristianburrini/polybench.git', str(REPO_ROOT)])\n"
            "    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'numpy', 'matplotlib'])\n\n"
            "if str(REPO_ROOT / 'python') not in sys.path:\n"
            "    sys.path.insert(0, str(REPO_ROOT / 'python'))\n\n"
            "import numpy as np\n"
            "import polybench as pb\n"
            "print(f'polybench {pb.__version__} ready | testing cyCodeBase @ {CY_COMMIT[:10]}')"
        ),
        nbf.v4.new_markdown_cell(
            "## 1. Fetch Verified 256-bit Oracle Shards & Compile `cyPolynomial.h` (Cached with 2s Hang Isolation)\n\n"
            "We evaluate two standard quartic stress suites:\n"
            "- `quartic_toms_table1_26`: 28 ACM TOMS Algorithm 1010 Table 1–26 benchmark quartics.\n"
            "- `quartic_extreme_scales`: 15 extreme-scale & unit-scale edge-case quartics (incl. `biquad_zero_d`)."
        ),
        nbf.v4.new_code_cell(
            "CACHE_DIR = REPO_ROOT / 'datasets_out' if (REPO_ROOT / 'datasets_out').is_dir() else Path('/tmp/polybench_cache')\n"
            "store = pb.DatasetStore.from_manifests([REPO_ROOT / 'manifests' / 'public_manifest.json'], cache_dir=CACHE_DIR)\n"
            "datasets = store.select(ids=['quartic_toms_table1_26', 'quartic_extreme_scales'])\n\n"
            "yuksel = pb.load_yuksel_cypoly_adapter(\n"
            "    commit=CY_COMMIT,\n"
            "    x_error=X_ERROR,\n"
            "    timeout_s=TIMEOUT_S,\n"
            ")\n\n"
            "runner = pb.Runner(evaluators=[\n"
            "    pb.RealRootEvaluator(),\n"
            "    pb.PerformanceEvaluator(warmup=0, repeats=1),\n"
            "])\n"
            "sol_report = runner.run_solver(\n"
            "    yuksel,\n"
            "    datasets,\n"
            "    mode='full',\n"
            "    eval_mode=pb.EvalMode.REAL_ONLY,\n"
            "    gate=pb.GatePolicy(min_nreal_match_rate=1.0, max_non_finite=0.0),\n"
            ")\n"
            "print('Timed-out (HANG) cases:', yuksel.timeout_cases)\n"
            "pb.notebook.show_troubleshooting_dashboard(\n"
            "    sol_report,\n"
            "    title=f'cyPolynomial.h ({CY_COMMIT[:8]}) 256-bit Oracle Audit',\n"
            "    timeout_cases={yuksel.metadata().name: yuksel.timeout_cases},\n"
            ")\n"
        ),
        nbf.v4.new_markdown_cell(
            "## 2. Minimal Standalone 4-Line C++ Repro for the `FindOpen()` Infinite Loop (`case_22`)\n\n"
            "Inside `cy::RootFinderNewton::FindOpen()`, when Newton steps fail on an extreme-scale polynomial "
            "(`case_22`, `max|c_k / c_4| = 1.1e307`), `delta *= 2` overflows `xr` to `+-inf` and `yr = PolynomialEval(...)` "
            "becomes `NaN`, so `while (yr != 0)` never terminates."
        ),
        nbf.v4.new_code_cell(
            "ds_map = {d.dataset_id: d for d in datasets}\n"
            "ds_t1 = ds_map['quartic_toms_table1_26']\n"
            "idx22 = pb.notebook.find_case_index(ds_t1, 'case_22')\n"
            "c22 = ds_t1.coeffs_f64[idx22]\n"
            "print('// Minimal standalone C++ repro (hangs forever in cy::RootFinderNewton::FindOpen):')\n"
            "print(f'const double c[5] = {{{c22[0]:.17g}, {c22[1]:.17g}, {c22[2]:.17g}, {c22[3]:.17g}, {c22[4]:.17g}}};')\n"
            "print('double roots[4];')\n"
            "print('int n = cy::PolynomialRoots<4, double>(roots, c, 1e-12); // hangs indefinitely')\n"
            "print('\\n// Suggested 1-line guard inside FindOpen():')\n"
            "print('//   if (!std::isfinite(xr) || !std::isfinite(yr)) break;')\n"
        ),
        nbf.v4.new_markdown_cell(
            "## 3. Visual Diagnostics: Complex Root Plane & Real-Axis $y = \\operatorname{asinh}(P(x)/s)$\n\n"
            "Inspecting the exact failing cases visually against the 256-bit oracle:\n"
            "1. **`quartic_toms_table1_26/case_22`** — infinite loop (`HANG > 2s`).\n"
            "2. **`quartic_extreme_scales/biquad_zero_d`** — unit-scale (`max|c_k/c_4| = 1`) biquadratic with an exact double root at $x = 0$ touching $y = 0$ tangentially (oracle `nreal=4`, `cyPolynomial` returns `2`).\n"
            "3. **`quartic_toms_table1_26/case_14`** — `max|c_k/c_4| = 1e12` (oracle `nreal=4`, `cyPolynomial` returns `0`)."
        ),
        nbf.v4.new_code_cell(
            "%matplotlib inline\n"
            "import matplotlib.pyplot as plt\n\n"
            "def _run_and_plot(ds, local_id):\n"
            "    idx = pb.notebook.find_case_index(ds, local_id)\n"
            "    sub = ds.subset_lanes([idx])\n"
            "    req = pb.MultiLaneRequest(sub, mode=pb.EvalMode.REAL_ONLY)\n"
            "    resp = pb.MultiLaneResponse(req)\n"
            "    yuksel.timeout_cases.clear()\n"
            "    yuksel.solve(req, resp)\n"
            "    cid = ds.case_ids[idx]\n"
            "    timed_out = cid in yuksel.timeout_cases\n"
            "    nr = int(resp.nreal[0]) if resp.nreal is not None else None\n"
            "    info = pb.notebook.inspect_case_summary(\n"
            "        ds, idx, solver_roots=resp.roots[0], solver_nreal=nr,\n"
            "        solver_name='cyPolynomial.h', timed_out=timed_out,\n"
            "    )\n"
            "    print(f\"=== {info['case_id']} | coeffs={info['coeffs_asc']} | oracle_nreal={info['exact_nreal']} vs got={nr} | timed_out={timed_out} ===\")\n"
            "    pb.notebook.plot_case_diagnostics(\n"
            "        ds, idx, solver_roots=resp.roots[0], solver_nreal=nr,\n"
            "        solver_name='cyPolynomial.h', timed_out=timed_out,\n"
            "    )\n"
            "    plt.show()\n\n"
            "_run_and_plot(ds_map['quartic_toms_table1_26'], 'case_22')\n"
            "_run_and_plot(ds_map['quartic_extreme_scales'], 'biquad_zero_d')\n"
            "_run_and_plot(ds_map['quartic_toms_table1_26'], 'case_14')\n"
        ),
    ]
    out = NB_DIR / "repros" / "yuksel_cyPolynomial_toms_audit.ipynb"
    out.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(_make_nb(cells), out)
    return out


if __name__ == "__main__":
    p1 = build_workbench_notebook()
    p2 = build_yuksel_repro_notebook()
    print(f"Generated:\n  - {p1}\n  - {p2}")
