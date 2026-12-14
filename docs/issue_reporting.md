# Off-Band Multi-Issue Bug Reporting Guide

`polybench` includes a generic, reusable **multi-issue bug reporting workflow** designed so that:
- No solver-specific bug reports need to be committed to `polybench` (or uploaded to a public GitHub Gist).
- Multiple related issues (e.g., an infinite loop plus missed real roots) can be bundled into **one portable JSON file** (or compact single-line `pbissue1:...` token) and shared privately over email, chat, or an issue tracker.
- The recipient opens the generic [`notebooks/issue_report.ipynb`](../notebooks/issue_report.ipynb) in Google Colab (or locally), pastes the JSON / token (or uploads the `.json` file), and clicks **Run All**.
- Changing `SOLVER_REF` to a fix branch or commit SHA re-runs every issue and flips each row's live status from **`REPRODUCED`** to **`FIXED`**.

---

## 1. Bundle JSON Schema (`schema_version: 1`)

```json
{
  "schema_version": 1,
  "report_title": "Quartic Solver Accuracy & Termination Audit",
  "recipient": "Solver Maintainer",
  "intro_markdown": "Context message shown at the top of the notebook.",
  "footer_markdown": "Optional closing message shown below the issue panels.",
  "solver": {
    "id": "yuksel",
    "ref": "62da186e0b2f2d3673d1f18386c66caf5798cd9b",
    "x_error": 1e-12,
    "timeout_s": 2.0,
    "eval_mode": "real_only"
  },
  "issues": [
    {
      "id": "ISS-001",
      "title": "Short issue summary",
      "priority": "P0-Critical",
      "category": "HANG / INFINITE LOOP",
      "description": "One-line description displayed in the Issues table.",
      "datasets": ["quartic_toms_table1_26"],
      "case_ids": ["case_22"],
      "eval_mode": "real_only",
      "gate": {"min_nreal_match_rate": 1.0, "max_non_finite": 0.0},
      "analysis_markdown": "Root cause and suggested fix rendered below this issue's dashboard."
    }
  ]
}
```

### Supported `solver.id` Values

- Registry solvers: `yuksel`, `numpy`, `numpy_roots`, `scipy`, `ferrari`, `polypp`
- Custom C++ header/snippet: `cpp_snippet` (with `solver.extra` containing `includes_cpp`, `solve_body_cpp`, optional `header_urls`, `supported_degrees`, `real_only`)
- Any external binary / language: `cli` (with `solver.extra.cmd` speaking JSON-lines over `stdin`/`stdout`)
- Runtime Python instance: pass `adapter=my_adapter` directly to `polybench.run_issue_bundle(bundle, store, adapter=my_adapter)`

---

## 2. Ways to Deliver a Bundle to the Recipient

Because Google Colab runs output cells inside cross-origin iframes (blocking access to parent URL query parameters), `notebooks/issue_report.ipynb` supports three off-band input methods:

| Method | Best For | How the Recipient Uses It |
| :--- | :--- | :--- |
| **1. Drag & drop / file picker** | Email attachment (`.json` / `.txt`) | Click **Runtime → Run all**, then drag-and-drop the attached file onto the dropzone (or click **Choose File from Computer**) and click **Run Issue Report ▶** |
| **2. Paste in multi-line text area** | Email, chat, GitHub issue | Paste a compact `pbissue1:...` token, raw JSON bundle, or HTTPS URL into the text area and click **Run Issue Report ▶** |
| **3. Offline Markdown / HTML / PDF export** | Recipients who prefer not to execute code | Click **Export: Markdown / HTML / PDF** in the dashboard (or pass `--html-out` / `--md-out` to `polybench issue run`) and send the read-only artifact directly |

---

## 3. CLI Workflow (`polybench issue`)

```bash
# 1. Validate your bundle JSON
polybench issue validate my_report.json

# 2. Encode as a single-line compact token for email / chat
polybench issue encode my_report.json
# -> pbissue1:eJyVVNtu2zAM...

# 3. Decode a token back to formatted JSON
polybench issue decode "pbissue1:eJyVVNtu2zAM..."

# 4. Run headlessly and export a standalone self-contained interactive HTML report
polybench issue run my_report.json \
  --manifest manifests/public_manifest.json \
  --cache-dir /tmp/polybench_cache \
  --html-out my_report.html

# 5. Re-verify against a fix commit/branch
polybench issue run my_report.json \
  --manifest manifests/public_manifest.json \
  --cache-dir /tmp/polybench_cache \
  --solver-ref <fix_branch_or_sha>
```

---

## 4. 3-Level Interactive Drilldown

Opening the bundle in `notebooks/issue_report.ipynb` (or opening the `--html-out` file in any browser) renders:

1. **Level 0 — Issue Summary Table:** `ID`, `Priority`, `Category`, `Title & Description`, case counts, and live **`REPRODUCED` / `FIXED`** badge.
2. **Level 1 — Issue Detail Panel:** Click any issue row to open its dataset troubleshooting dashboard plus its `analysis_markdown` notes.
3. **Level 2 — Dataset Test Cases Table:** Click any dataset row to browse and filter (`All` / `Failures & Hangs` / `Passed` + search) every polynomial in that dataset.
4. **Level 3 — Case Inspector:** Click any `case_id` for 17-digit ascending coefficients, copyable C++/Python array declarations, expected 256-bit oracle vs. solver roots, and inline complex-plane + `asinh(P(x)/scale)` SVG plots.
