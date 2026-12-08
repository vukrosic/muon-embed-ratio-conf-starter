# Baselines: published rules for the Muon step / embedding step against the width

Score on this pack's test: loss above each sweep's best (validation loss) when the Muon step / embedding step is set by the rule from the width 64 sweep. Lower is better. `python3 analysis/auto_analysis.py .` recomputes every row into `runs/rules.json`.

| # | Method or rule | Source | What it predicts | How to score it here | Score (mean loss above best) |
|---|---|---|---|---|---|
| 1 | same step at every width | Liu et al. 2025 (arXiv:2502.16982) | `A` | rule 1 in runs/spec.json | 0.022 |
| 2 | Kaplan log rule | Kaplan et al. 2020 (arXiv:2001.08361) | `A*(0.003239-0.0001395*math.log(12*layers*d*d))/(0.003239-0.0001395*math.log(12*a_layers*x0*x0))` | rule 2 in runs/spec.json | 0.015 |
| 3 | DeepSeek compute rule (width^-1/4) | DeepSeek-AI 2024 (arXiv:2401.02954) | `A*(x0/x)**0.25` | rule 3 in runs/spec.json | 0.013 |
| 4 | spectral condition (width^-1/2) | Yang et al. 2023 (arXiv:2310.17813) | `A*(x0/x)**0.5` | rule 4 in runs/spec.json | 0.006 |
| 5 | muP hidden rate (width^-1) | Yang et al. 2022 (arXiv:2203.03466) | `A*x0/x` | rule 5 in runs/spec.json | 0.002 |
| | fitted power law: best ∝ d^-0.92 (this pack, extra row) | runs/rules.json | `A * (x / x0) ** -0.918667512254996` | fitted on non-held-out sweeps | 0.002 |

In `predict`, A is the anchor sweep's best value, a_<knob> its settings, x and x0 the axis value of the sweep and of the anchor.
