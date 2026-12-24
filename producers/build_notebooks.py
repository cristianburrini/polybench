#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Generate the interactive Jupyter/Colab notebooks in polybench/notebooks/."""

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


def _colab_bootstrap_code(*, need_matplotlib: bool = False, load_store: bool = False) -> str:
    pkgs = "'numpy', 'matplotlib'" if need_matplotlib else "'numpy'"
    tail = (
        "import polybench as pb\n"
        "CACHE_DIR = REPO_ROOT / 'datasets_out' if (REPO_ROOT / 'datasets_out').is_dir() else Path('/tmp/polybench_cache')\n"
        "store = pb.DatasetStore.from_manifests([REPO_ROOT / 'manifests' / 'public_manifest.json'], cache_dir=CACHE_DIR)\n"
        "print(f'polybench {pb.__version__} ready from {REPO_ROOT}')"
        if load_store
        else "import numpy as np\nimport polybench as pb\nprint(f'polybench {pb.__version__} ready from {REPO_ROOT}')"
    )
    return (
        "# Bootstrap polybench (works locally and in Google Colab; auto-updates existing /content/polybench clones)\n"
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
        "    else:\n"
        "        subprocess.check_call(['git', '-C', str(REPO_ROOT), 'fetch', '--depth', '1', 'origin', 'master'])\n"
        "        subprocess.check_call(['git', '-C', str(REPO_ROOT), 'reset', '--hard', 'origin/master'])\n"
        f"    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', {pkgs}])\n"
        "    for _m in [k for k in list(sys.modules) if k == 'polybench' or k.startswith('polybench.')]:\n"
        "        del sys.modules[_m]\n\n"
        "for p in [str(REPO_ROOT / 'python'), str(REPO_ROOT)]:\n"
        "    if p not in sys.path:\n"
        "        sys.path.insert(0, p)\n\n"
        f"{tail}"
    )


def build_explorer_notebook() -> Path:
    colab_url = (
        "https://colab.research.google.com/github/cristianburrini/polybench/"
        "blob/master/notebooks/dataset_solver_explorer.ipynb"
    )
    cells = [
        nbf.v4.new_markdown_cell(
            f"# `polybench` Dataset & Solver Explorer\n\n"
            f"[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]({colab_url})\n\n"
            "Interactive evaluation and bug-discovery tool built on [`polybench`](https://github.com/cristianburrini/polybench) (MIT).\n\n"
            "### How to Use\n"
            "1. Click **Runtime → Run all** to open the 3-step Explorer UI below.\n"
            "2. **Step 1 (Datasets):** filter the 126 curated 256-bit dual-oracle shards by category, domain, or search term, check the shards you want, and pick Sampling & Evaluation Mode.\n"
            "3. **Step 2 (Solvers):** select one or more built-in registry solvers to compare side-by-side.\n"
            "4. **Step 3 (Results & Drilldown):** inspect the comparative performance & accuracy scorecard (error rate, aggregate median/P90/P99 latency, throughput), click any dataset to browse test cases (with exact in-process per-case latency for scalar/C++ CLI solvers), click any Test Case ID for Algebraic / Python / C++ views and plots, and click **Create Issue Bundle** to package discovered failures for [`issue_report.ipynb`](https://colab.research.google.com/github/cristianburrini/polybench/blob/master/notebooks/issue_report.ipynb)."
        ),
        nbf.v4.new_code_cell(_colab_bootstrap_code(need_matplotlib=False, load_store=True)),
        nbf.v4.new_code_cell(
            "pb.explorer.show_dataset_solver_explorer(store, repo_root=REPO_ROOT)\n"
        ),
        nbf.v4.new_markdown_cell(
            "---\n\n"
            "### Further Analysis & Documentation\n\n"
            "- **[Documentation Hub](https://github.com/cristianburrini/polybench/blob/master/docs/README.md)** · "
            "**[Dataset Catalog (126 shards)](https://github.com/cristianburrini/polybench/blob/master/docs/datasets.md)** · "
            "**[Python API](https://github.com/cristianburrini/polybench/blob/master/docs/api_python.md)** · "
            "**[C++ API](https://github.com/cristianburrini/polybench/blob/master/docs/api_cpp.md)**\n"
            "- **[Multi-Issue Bug Report Runner (Colab)](https://colab.research.google.com/github/cristianburrini/polybench/blob/master/notebooks/issue_report.ipynb)** — open exported `.json` Issue Bundles to share & verify fixes\n"
            "- **[API & Custom Case Analysis Demo (Colab)](https://colab.research.google.com/github/cristianburrini/polybench/blob/master/notebooks/01_api_and_case_analysis.ipynb)**"
        ),
    ]
    out = NB_DIR / "dataset_solver_explorer.ipynb"
    out.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(_make_nb(cells), out)
    return out


def build_issue_report_notebook() -> Path:
    colab_url = (
        "https://colab.research.google.com/github/cristianburrini/polybench/"
        "blob/master/notebooks/issue_report.ipynb"
    )
    cells = [
        nbf.v4.new_markdown_cell(
            f"# `polybench` Multi-Issue Solver Report Runner\n\n"
            f"[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]({colab_url})\n\n"
            "Generic, reusable notebook for reproducing and verifying one or more polynomial solver issues "
            "delivered off-band via a JSON bundle file or compact `pbissue1:...` token.\n\n"
            "### How to Use\n"
            "1. Click **Runtime → Run all** to open the interactive loader below.\n"
            "2. **Drag and drop** a `.json` / `.txt` report bundle file (or click **Choose File from Computer**), **or paste** a `pbissue1:...` token / raw JSON bundle into the multi-line text area.\n"
            "3. *(Optional)* Enter a fix branch or commit SHA in the override box to verify whether issues flip from **`REPRODUCED`** to **`FIXED`**.\n"
            "4. Click **Run Issue Report ▶** — and use the **Export: Markdown / HTML / PDF** buttons to save an offline copy."
        ),
        nbf.v4.new_code_cell(_colab_bootstrap_code(need_matplotlib=False, load_store=True)),
        nbf.v4.new_code_cell(
            "# Optional: assign a custom polybench.SolverAdapter instance here to override the bundle's solver spec\n"
            "CUSTOM_ADAPTER = None\n\n"
            "pb.notebook.show_issue_report_launcher(\n"
            "    store,\n"
            "    custom_adapter=CUSTOM_ADAPTER,\n"
            "    repo_root=REPO_ROOT,\n"
            ")\n"
        ),
        nbf.v4.new_markdown_cell(
            "---\n\n"
            "### Further Analysis & Documentation\n\n"
            "- **[Documentation Hub](https://github.com/cristianburrini/polybench/blob/master/docs/README.md)** — architecture, installation, and guides\n"
            "- **[Dataset Catalog (126 shards)](https://github.com/cristianburrini/polybench/blob/master/docs/datasets.md)** — ACM TOMS 1010, Jenkins–Traub, MPSolve, Aurentz, graphics/ray-tracing, warm-start, multiprecision\n"
            "- **[Python API & CLI Reference](https://github.com/cristianburrini/polybench/blob/master/docs/api_python.md)** · **[C++17 API Reference](https://github.com/cristianburrini/polybench/blob/master/docs/api_cpp.md)**\n"
            "- **[API & Custom Case Analysis Demo (Colab)](https://colab.research.google.com/github/cristianburrini/polybench/blob/master/notebooks/01_api_and_case_analysis.ipynb)** — run solvers on individual cases, subsets, or custom datasets and build custom analyses\n"
            "- **[Off-Band Issue Reporting Guide](https://github.com/cristianburrini/polybench/blob/master/docs/issue_reporting.md)** — schema, `polybench issue encode/run` CLI, and Markdown / HTML / PDF export"
        ),
    ]
    out = NB_DIR / "issue_report.ipynb"
    out.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(_make_nb(cells), out)
    return out


def build_api_demo_notebook() -> Path:
    colab_url = (
        "https://colab.research.google.com/github/cristianburrini/polybench/"
        "blob/master/notebooks/01_api_and_case_analysis.ipynb"
    )
    cells = [
        nbf.v4.new_markdown_cell(
            f"# `polybench` Python API & Custom Case Analysis Demo\n\n"
            f"[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]({colab_url})\n\n"
            "Hands-on walkthrough of the [`polybench`](https://github.com/cristianburrini/polybench) Python API:\n"
            "1. Query the 44-shard catalog without downloading binary files.\n"
            "2. Run a solver on a **single polynomial case** and inspect coefficients, 256-bit oracle roots, and residuals.\n"
            "3. Run and compare multiple solvers on a **dataset subset or full shard** using `CallableAdapter` and `Runner`.\n"
            "4. Wrap a **CLI / subprocess solver** with per-case timeout isolation.\n"
            "5. Render custom high-DPI matplotlib diagnostics with `pb.notebook.plot_case_diagnostics`.\n\n"
            "Full documentation: [`docs/README.md`](https://github.com/cristianburrini/polybench/blob/master/docs/README.md) · "
            "[`docs/datasets.md`](https://github.com/cristianburrini/polybench/blob/master/docs/datasets.md) · "
            "[`docs/api_python.md`](https://github.com/cristianburrini/polybench/blob/master/docs/api_python.md)"
        ),
        nbf.v4.new_code_cell(_colab_bootstrap_code(need_matplotlib=True, load_store=False)),
        nbf.v4.new_markdown_cell(
            "## 1. Query the Dataset Catalog (Metadata-Only)\n\n"
            "`store.query(...)` filters across all 126 shards using manifest metadata without downloading binaries."
        ),
        nbf.v4.new_code_cell(
            "CACHE_DIR = REPO_ROOT / 'datasets_out' if (REPO_ROOT / 'datasets_out').is_dir() else Path('/tmp/polybench_cache')\n"
            "store = pb.DatasetStore.from_manifests([REPO_ROOT / 'manifests' / 'public_manifest.json'], cache_dir=CACHE_DIR)\n\n"
            "quartic_entries = store.query(tags=['quartic'], domain='real', max_bits=53)\n"
            "print(f'Found {len(quartic_entries)} real FP64 quartic shards:')\n"
            "for e in quartic_entries[:8]:\n"
            "    print(f'  {e.id:30s} | count={e.cost_hint.get(\"count\", \"?\"):>6} | tags={e.tags}')"
        ),
        nbf.v4.new_markdown_cell(
            "## 2. Run a Solver on a Single Test Case\n\n"
            "Use `find_case_index` + `subset_lanes([idx])` (or `Runner.run_solver(..., case_ids=[...])`) to isolate one polynomial."
        ),
        nbf.v4.new_code_cell(
            "ds_toms = store.select(ids=['quartic_toms_table1_26'])[0]\n"
            "idx = pb.notebook.find_case_index(ds_toms, 'case_19')\n"
            "single_ds = ds_toms.subset_lanes([idx])\n\n"
            "# Wrap any Python callable with 1 line (receives ascending coefficients c[0..D])\n"
            "np_roots = pb.CallableAdapter('np-roots', lambda c_asc: np.roots(c_asc[::-1]), version=np.__version__)\n\n"
            "req = pb.MultiLaneRequest(single_ds)\n"
            "resp = pb.MultiLaneResponse(req)\n"
            "np_roots.solve(req, resp)\n\n"
            "summary = pb.notebook.inspect_case_summary(\n"
            "    ds_toms, idx, solver_roots=resp.roots[0], solver_name='np-roots'\n"
            ")\n"
            "print('case_id:     ', summary['case_id'])\n"
            "print('coeffs_asc:  ', summary['coeffs_asc'])\n"
            "print('exact_nreal: ', summary['exact_nreal'])\n"
            "print('fwd_err:     ', f\"{summary['fwd_err']:.3e}\")\n"
            "print('bwd_err:     ', f\"{summary['bwd_err']:.3e}\")\n"
            "print('oracle_roots:', summary['oracle_roots'])\n"
            "print('solver_roots:', summary['solver_roots'])"
        ),
        nbf.v4.new_markdown_cell(
            "## 3. Compare Multiple Solvers on a Dataset Set & Inspect Drilldown\n\n"
            "Pass `capture_cases=True` to `Runner.compare` so `show_troubleshooting_dashboard` exposes the full Dataset → Test Case → Case Inspector drilldown."
        ),
        nbf.v4.new_code_cell(
            "from adapters.python.numpy_adapters import NumpyBatchedEigvalsAdapter, FerrariNumpyAdapter\n\n"
            "datasets = store.select(ids=['quartic_toms_table1_26', 'poly_wilkinson_mignotte_ortho'])\n"
            "runner = pb.Runner(evaluators=[\n"
            "    pb.ForwardAccuracyEvaluator(),\n"
            "    pb.BackwardStabilityEvaluator(),\n"
            "    pb.RealRootEvaluator(),\n"
            "    pb.PerformanceEvaluator(warmup=1, repeats=2),\n"
            "])\n"
            "report = runner.compare(\n"
            "    [NumpyBatchedEigvalsAdapter(), FerrariNumpyAdapter(), np_roots],\n"
            "    datasets,\n"
            "    mode='full',\n"
            "    capture_cases=True,\n"
            "    gate=pb.GatePolicy(max_bwd_err=1e-10, max_non_finite=0.0),\n"
            ")\n"
            "pb.notebook.show_troubleshooting_dashboard(report, title='Multi-Solver Dataset Comparison')\n"
        ),
        nbf.v4.new_markdown_cell(
            "## 4. Custom High-DPI Matplotlib Diagnostic Plot\n\n"
            "For detailed inspection or publication figures, call `pb.notebook.plot_case_diagnostics(...)` on any `case_id`."
        ),
        nbf.v4.new_code_cell(
            "%matplotlib inline\n"
            "import matplotlib.pyplot as plt\n\n"
            "fig = pb.notebook.plot_case_diagnostics(\n"
            "    ds_toms, 'case_19', solver_roots=resp.roots[0], solver_name='np-roots'\n"
            ")\n"
            "plt.show()\n"
        ),
    ]
    out = NB_DIR / "01_api_and_case_analysis.ipynb"
    out.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(_make_nb(cells), out)
    return out


def build_workbench_notebook() -> Path:
    colab_url = (
        "https://colab.research.google.com/github/cristianburrini/polybench/"
        "blob/master/notebooks/polybench_workbench.ipynb"
    )
    cells = [
        nbf.v4.new_markdown_cell(
            f"# `polybench` Interactive Solver Evaluation Workbench\n\n"
            f"[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]({colab_url})\n\n"
            "Interactive notebook built on [`polybench`](https://github.com/cristianburrini/polybench) (MIT) "
            "for evaluating univariate polynomial root-finders against 256-bit / 512-bit dual-oracle `.pbench` shards.\n\n"
            "What this notebook covers:\n"
            "1. Browse the **Solver Registry** (`adapters/registry.json`).\n"
            "2. Wrap any solver via Python (`CallableAdapter`), CLI (`SubprocessCliAdapter`), or C++ (`build_cpp_cli_adapter`) with per-case hang/timeout isolation.\n"
            "3. Drill down interactively from **Dataset → Test Cases → Case Inspector** (ascending coefficients, expected 256-bit oracle vs solver roots, copyable C++ repro, and complex-plane / $P(x)$ plots)."
        ),
        nbf.v4.new_code_cell(_colab_bootstrap_code(need_matplotlib=True, load_store=False)),
        nbf.v4.new_markdown_cell(
            "## 1. Solver Registry\n\n"
            "Registered solvers listed alphabetically from `adapters/registry.json`. "
            "Pull requests adding or updating solver adapters are welcome."
        ),
        nbf.v4.new_code_cell(
            "pb.notebook.show_solver_registry(REPO_ROOT / 'adapters' / 'registry.json')\n"
        ),
        nbf.v4.new_markdown_cell(
            "## 2. Select 256-bit Oracle Datasets\n\n"
            "Shards are fetched on demand (or loaded from local `datasets_out/` / cache) and SHA-256 verified."
        ),
        nbf.v4.new_code_cell(
            "CACHE_DIR = REPO_ROOT / 'datasets_out' if (REPO_ROOT / 'datasets_out').is_dir() else Path('/tmp/polybench_cache')\n"
            "store = pb.DatasetStore.from_manifests([REPO_ROOT / 'manifests' / 'public_manifest.json'], cache_dir=CACHE_DIR)\n"
            "DATASET_IDS = ['quartic_toms_table1_26', 'quartic_sample_f', 'poly_wilkinson_mignotte_ortho']\n"
            "datasets = store.select(ids=DATASET_IDS)\n"
            "ds_map = {d.dataset_id: d for d in datasets}\n"
            "for ds in datasets:\n"
            "    print(f'{ds.dataset_id:30s} | polys={ds.num_polys:4d} | deg={ds.header.degree_min}..{ds.header.degree_max} | oracle={ds.header.oracle_bits}b')"
        ),
        nbf.v4.new_markdown_cell(
            "## 3. Run Solvers & Interactive Drilldown Dashboard\n\n"
            "Click any dataset row to browse its cases, and click any `case_id` to inspect coefficients, expected roots, and inline plots."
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
            "    adapters.append(PolyppBatchAdapter(precision_bits=53, num_threads=0))\n"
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
            "    per_dataset=32,\n"
            "    capture_cases=True,\n"
            "    gate=pb.GatePolicy(max_bwd_err=1e-10, max_non_finite=0.0),\n"
            ")\n"
            "pb.notebook.show_troubleshooting_dashboard(\n"
            "    report,\n"
            "    title='Workbench Troubleshooting Dashboard',\n"
            "    max_inline_plots_per_dataset=12,\n"
            ")\n"
        ),
        nbf.v4.new_markdown_cell(
            "---\n\n"
            "### Further Analysis & Documentation\n\n"
            "- **[Documentation Hub](https://github.com/cristianburrini/polybench/blob/master/docs/README.md)** · "
            "**[Datasets (126 shards)](https://github.com/cristianburrini/polybench/blob/master/docs/datasets.md)** · "
            "**[Python API](https://github.com/cristianburrini/polybench/blob/master/docs/api_python.md)** · "
            "**[C++ API](https://github.com/cristianburrini/polybench/blob/master/docs/api_cpp.md)**\n"
            "- **[API & Custom Case Analysis Demo (Colab)](https://colab.research.google.com/github/cristianburrini/polybench/blob/master/notebooks/01_api_and_case_analysis.ipynb)**\n"
            "- **[Generic Multi-Issue Bug Report Runner (Colab)](https://colab.research.google.com/github/cristianburrini/polybench/blob/master/notebooks/issue_report.ipynb)**"
        ),
    ]
    out = NB_DIR / "polybench_workbench.ipynb"
    out.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(_make_nb(cells), out)
    return out


if __name__ == "__main__":
    p0 = build_explorer_notebook()
    p1 = build_issue_report_notebook()
    p2 = build_api_demo_notebook()
    p3 = build_workbench_notebook()
    print(f"Generated:\n  - {p0}\n  - {p1}\n  - {p2}\n  - {p3}")
