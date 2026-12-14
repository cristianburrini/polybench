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
            "delivered off-band via a JSON bundle or compact `pbissue1:...` token.\n\n"
            "### How to Use\n"
            "1. **Paste** the JSON bundle or `pbissue1:...` token (or a file path / HTTPS URL) into `REPORT_INPUT` below — "
            "or leave `REPORT_INPUT` empty and set `UPLOAD_JSON_IN_COLAB = True` to upload an attached `.json` file.\n"
            "2. *(Optional)* Set `SOLVER_REF_OVERRIDE` to a fix branch or commit SHA to verify whether each issue flips from **`REPRODUCED`** to **`FIXED`**.\n"
            "3. Click **Runtime → Run all**.\n\n"
            "*(If both `REPORT_INPUT` and `UPLOAD_JSON_IN_COLAB` are left empty, a built-in textbook Ferrari quartic demo bundle runs automatically to illustrate the 3-level drilldown.)*"
        ),
        nbf.v4.new_code_cell(
            "#@title Load Issue Report Bundle\n"
            "REPORT_INPUT = \"\"  #@param {type:\"string\"}\n"
            "SOLVER_REF_OVERRIDE = \"\"  #@param {type:\"string\"}\n"
            "UPLOAD_JSON_IN_COLAB = False  #@param {type:\"boolean\"}\n\n"
            "# Optional: assign a custom polybench.SolverAdapter instance here to override the bundle's solver spec\n"
            "CUSTOM_ADAPTER = None\n"
        ),
        nbf.v4.new_code_cell(
            "# Bootstrap polybench (works both locally and in Google Colab)\n"
            "import json, os, sys, subprocess\n"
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
            "    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'numpy'])\n\n"
            "for p in [str(REPO_ROOT / 'python'), str(REPO_ROOT)]:\n"
            "    if p not in sys.path:\n"
            "        sys.path.insert(0, p)\n\n"
            "import polybench as pb\n"
            "print(f'polybench {pb.__version__} ready from {REPO_ROOT}')"
        ),
        nbf.v4.new_code_cell(
            "# Resolve input bundle (paste / token / URL / Colab file upload / built-in demo)\n"
            "bundle_source = REPORT_INPUT.strip()\n"
            "if not bundle_source and UPLOAD_JSON_IN_COLAB:\n"
            "    try:\n"
            "        from google.colab import files  # type: ignore\n"
            "        uploaded = files.upload()\n"
            "        if uploaded:\n"
            "            fname = next(iter(uploaded.keys()))\n"
            "            bundle_source = uploaded[fname].decode('utf-8')\n"
            "            print(f'Loaded uploaded bundle: {fname}')\n"
            "    except ImportError:\n"
            "        print('google.colab.files not available outside Colab; set REPORT_INPUT to a local .json path.')\n\n"
            "if bundle_source:\n"
            "    bundle = pb.load_issue_bundle(bundle_source)\n"
            "else:\n"
            "    # Built-in textbook demo bundle illustrating the 3-level Issue -> Dataset -> Case drilldown\n"
            "    bundle = pb.IssueBundle.from_dict({\n"
            "        'schema_version': 1,\n"
            "        'report_title': 'Demo Multi-Issue Report (Textbook Closed-Form Ferrari Quartic)',\n"
            "        'recipient': 'Demo User (paste your own REPORT_INPUT above to run a custom report)',\n"
            "        'intro_markdown': (\n"
            "            'This built-in example demonstrates how multiple related issues are grouped in one report. '\n"
            "            'Click any row in the **Reported Issues** table to open its dataset dashboard, then click any '\n"
            "            '`case_id` to inspect exact ascending coefficients, expected 256-bit oracle roots, and inline SVG plots.'\n"
            "        ),\n"
            "        'solver': {'id': 'ferrari', 'eval_mode': 'standard'},\n"
            "        'issues': [\n"
            "            {\n"
            "                'id': 'DEMO-001',\n"
            "                'title': 'Overflow / NaN roots on extreme-scale quartic coefficients',\n"
            "                'priority': 'P0-Critical',\n"
            "                'category': 'OVERFLOW / NAN',\n"
            "                'description': 'Unscaled depressed-quartic terms overflow IEEE-754 float64 on wide-scale inputs.',\n"
            "                'datasets': ['quartic_toms_table1_26'],\n"
            "                'case_ids': ['case_22', 'case_24'],\n"
            "                'gate': {'max_bwd_err': 1e-10, 'max_non_finite': 0.0},\n"
            "                'analysis_markdown': (\n"
            "                    'Computing `a^3` and `a^2` directly on unnormalized coefficients with `|c_k / c_4| > 1e150` '\n"
            "                    'overflows float64 before the resolvent cubic is formed. Prescaling `x = s * y` avoids overflow.'\n"
            "                ),\n"
            "            },\n"
            "            {\n"
            "                'id': 'DEMO-002',\n"
            "                'title': 'Catastrophic cancellation on near-biquadratic quartics',\n"
            "                'priority': 'P1-High',\n"
            "                'category': 'ACCURACY',\n"
            "                'description': 'Closed-form Ferrari loses precision when cubic and linear coefficients are tiny.',\n"
            "                'datasets': ['quartic_toms_table1_26'],\n"
            "                'case_ids': ['case_19', 'case_14'],\n"
            "                'gate': {'max_bwd_err': 1e-10, 'max_fwd_err': 1e-6, 'max_non_finite': 0.0},\n"
            "                'analysis_markdown': (\n"
            "                    'Textbook Ferrari suffers subtraction cancellation in the resolvent cubic when roots are '\n"
            "                    'tightly clustered or nearly biquadratic. Iterative polishing (Newton/Laguerre) or '\n"
            "                    'Strobach/OQS factorization restores backward stability.'\n"
            "                ),\n"
            "            },\n"
            "        ],\n"
            "        'footer_markdown': (\n"
            "            'To share your own off-band issue bundle without committing solver-specific files to `polybench`, '\n"
            "            'see [docs/issue_reporting.md](https://github.com/cristianburrini/polybench/blob/master/docs/issue_reporting.md).'\n"
            "        ),\n"
            "    })\n\n"
            "CACHE_DIR = REPO_ROOT / 'datasets_out' if (REPO_ROOT / 'datasets_out').is_dir() else Path('/tmp/polybench_cache')\n"
            "store = pb.DatasetStore.from_manifests([REPO_ROOT / 'manifests' / 'public_manifest.json'], cache_dir=CACHE_DIR)\n"
            "run_res = pb.run_issue_bundle(\n"
            "    bundle,\n"
            "    store,\n"
            "    adapter=CUSTOM_ADAPTER,\n"
            "    solver_ref_override=SOLVER_REF_OVERRIDE.strip() or None,\n"
            "    repo_root=REPO_ROOT,\n"
            ")\n"
            "pb.notebook.show_issue_report(run_res)\n"
        ),
        nbf.v4.new_markdown_cell(
            "---\n\n"
            "### Further Analysis & Documentation\n\n"
            "- **[Documentation Hub](https://github.com/cristianburrini/polybench/blob/master/docs/README.md)** — architecture, installation, and guides\n"
            "- **[Dataset Catalog (51 shards)](https://github.com/cristianburrini/polybench/blob/master/docs/datasets.md)** — ACM TOMS 1010, extreme scales, clusters, graphics/ray-tracing, warm-start, multiprecision\n"
            "- **[Python API & CLI Reference](https://github.com/cristianburrini/polybench/blob/master/docs/api_python.md)** · **[C++17 API Reference](https://github.com/cristianburrini/polybench/blob/master/docs/api_cpp.md)**\n"
            "- **[API & Custom Case Analysis Demo (Colab)](https://colab.research.google.com/github/cristianburrini/polybench/blob/master/notebooks/01_api_and_case_analysis.ipynb)** — run solvers on individual cases, subsets, or custom datasets and build custom analyses\n"
            "- **[Off-Band Issue Reporting Guide](https://github.com/cristianburrini/polybench/blob/master/docs/issue_reporting.md)** — schema, `polybench issue encode/run` CLI, and file-upload / URL options"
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
            "1. Query the 51-shard catalog without downloading binary files.\n"
            "2. Run a solver on a **single polynomial case** and inspect coefficients, 256-bit oracle roots, and residuals.\n"
            "3. Run and compare multiple solvers on a **dataset subset or full shard** using `CallableAdapter` and `Runner`.\n"
            "4. Wrap a **CLI / subprocess solver** with per-case timeout isolation.\n"
            "5. Render custom high-DPI matplotlib diagnostics with `pb.notebook.plot_case_diagnostics`.\n\n"
            "Full documentation: [`docs/README.md`](https://github.com/cristianburrini/polybench/blob/master/docs/README.md) · "
            "[`docs/datasets.md`](https://github.com/cristianburrini/polybench/blob/master/docs/datasets.md) · "
            "[`docs/api_python.md`](https://github.com/cristianburrini/polybench/blob/master/docs/api_python.md)"
        ),
        nbf.v4.new_code_cell(
            "# Bootstrap polybench\n"
            "import sys, subprocess\n"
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
            "print(f'polybench {pb.__version__} ready')"
        ),
        nbf.v4.new_markdown_cell(
            "## 1. Query the Dataset Catalog (Metadata-Only)\n\n"
            "`store.query(...)` filters across all 51 shards using manifest metadata without downloading binaries."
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
            "datasets = store.select(ids=['quartic_toms_table1_26', 'quartic_extreme_scales'])\n"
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
            "DATASET_IDS = ['quartic_toms_table1_26', 'quartic_near_biquad_stress', 'quartic_extreme_scales']\n"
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
            "**[Datasets (51 shards)](https://github.com/cristianburrini/polybench/blob/master/docs/datasets.md)** · "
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
    p1 = build_issue_report_notebook()
    p2 = build_api_demo_notebook()
    p3 = build_workbench_notebook()
    print(f"Generated:\n  - {p1}\n  - {p2}\n  - {p3}")
