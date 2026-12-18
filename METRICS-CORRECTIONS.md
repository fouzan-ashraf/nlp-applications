# Technical Report — metrics corrections

The numbers in `Technical-Report.docx` did not reproduce from the committed code.
`Technical-Report-corrected.docx` is a copy with every metric regenerated from the
on-disk engines (`eval_task_a.py`, `eval_task_b.py`, and `app.compute_metrics`).
The original file is untouched.

All values below were computed directly from the current code.

## Table 1 — Executive Summary (Baseline / Intelligent / Strategy 2)

| Metric | Report (old) | Corrected |
| --- | --- | --- |
| Detection Precision | 0.706 / 0.963 / 0.947 | **0.510 / 0.879 / 0.875** |
| Detection Recall | 0.800 / 0.867 / 0.900 | **0.781 / 0.906 / 1.000** |
| Detection F1 | 0.750 / 0.912 / 0.923 | **0.617 / 0.892 / 0.933** |
| Correction Accuracy | 40.0% / 86.7% / 90.0% | **62.5% (20/32) / 81.2% (26/32) / 85.7% (12/14)** |
| False Correction Rate | 23.3% / 3.3% / 5.0% | **13.5% / 2.2% / 1.8%** |

## Table (§2.3) — Task A: Baseline vs Intelligent

| Metric | Report (old) | Corrected |
| --- | --- | --- |
| Precision | 0.706 (24/34) / 0.963 (26/27) | **0.510 (25/49) / 0.879 (29/33)** |
| Recall | 0.800 (24/30) / 0.867 (26/30) | **0.781 (25/32) / 0.906 (29/32)** |
| F1 | 0.750 / 0.912 | **0.617 / 0.892** |
| F0.5 | 0.723 / 0.942 | **0.548 / 0.884** |
| Correction Accuracy | 40.0% (12/30) / 86.7% (26/30) | **62.5% (20/32) / 81.2% (26/32)** |
| FCR | 23.3% (7/30) / 3.3% (1/30) | **13.5% (24/178) / 2.2% (4/178)** |

## Table (§3.2) — Task B: Strategy 1 vs Strategy 2

| Metric | Report (old) | Corrected |
| --- | --- | --- |
| Precision | 0.526 / 0.947 | **0.550 / 0.875** |
| Recall | 0.500 / 0.900 | **0.786 / 1.000** |
| F1 | 0.513 / 0.923 | **0.647 / 0.933** |
| F0.5 | 0.521 / 0.938 | **0.585 / 0.897** |
| Correction Accuracy | 25.0% (5/20) / 90.0% (18/20) | **57.1% (8/14) / 85.7% (12/14)** |
| FCR | 35.0% (7/20) / 5.0% (1/20) | **8.3% (9/109) / 1.8% (2/109)** |

## Prose (§3.2 research answers)

- "raising exact sentence accuracy from **25.0% to 90.0%**" → "from **45.0% to 80.0%**"
  (Strategy 1 exact-sentence = 9/20 = 45.0%; Strategy 2 = 16/20 = 80.0%, as `eval_task_b.py` prints.)

## Perturbation table (§3.2) — now reproducible

Added `perturbation_experiment.py` (deterministic, seed 42) and regenerated the whole
table from it. The report's original degradation curve did not reproduce; the real
system is robust to edge damage because the KG's exact-correction contribution comes from
its node **surface forms** (English names + Spanish labels + aliases feeding candidate
generation), not from the relational **edges**.

| Regime | Report (old) | Real (reproducible) |
| --- | --- | --- |
| Unperturbed KG | 90.0% (18/20) | **80.0% (16/20)** |
| Edge Removal (25%) | 75.0% (15/20) | **80.0% (16/20)** — no change |
| Edge Removal (50%) | 55.0% (11/20) | **80.0% (16/20)** — no change |
| Spanish / Alias Removal | 60.0% (12/20) | **75.0% (15/20)** — −5 pts |
| Spurious Edge Injection | 65.0% (13/20) | **80.0% (16/20)** — no change |

The "Graph Manipulation" and "Impact" columns were rewritten to match the script, and the
§3.2 research-answer sentence that claimed "removing those edges directly degrades
disambiguation" was corrected (edge removal does **not** change exact corrections here).

> Dataset note (your area): edge-ablation shows no effect because the Task B set has no
> sentences where two KG entities are equally close lexically to the typo and only the
> relation disambiguates. Adding such cases would make the relational edges matter.

## Notes / follow-ups

- **Correction Accuracy is token-level** per the report's own definition
  (`Correct_Fixes / Total_Actual_Errors`). The old numbers used sentence denominators
  (e.g. `26/30`, `18/20`), which did not match the definition; they now use token counts.
- **Minor non-determinism:** candidate ties are broken by Python set order, so the Task A
  *baseline* correction count can swing by one (20 or 21 of 32) between runs. Every
  headline number (Intelligent, Strategy 1, Strategy 2) is stable. `20/32` is used above.
  A one-line tie-break in the candidate sort would make it fully reproducible.
- `eval_task_a.py` prints P/R/F1/CorrAcc/FCR but **not F0.5**, while the report shows an
  F0.5 row — add it to the CLI so a screenshot matches the report.
