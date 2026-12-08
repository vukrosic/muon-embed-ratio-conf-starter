# Closest published work

Closest paper: Qiu et al. 2025 (arXiv 2512.05620, Hyperparameter Transfer Enables Consistent Gains of Matrix-Preconditioned Optimizers Across Scales): learning-rate transfer for Muon and Shampoo across width and depth under muP-style per-layer rules. Step-size rules tested here: Liu et al. 2025 (arXiv 2502.16982, Moonlight, 0.2 sqrt(max dim), one rate for every width), Yang et al. 2023 (arXiv 2310.17813, spectral condition), Yang et al. 2022 (arXiv 2203.03466, muP, hidden rate as 1/width). Embedding-rate work: Hayou and Liu 2025 (arXiv 2506.15025), Kalra and Barkeshli 2026 (arXiv 2605.21486).

Verdict: PARTLY KNOWN.

Gap this starter takes: the measured best Muon step divided by a fixed embedding (and output-head) step, swept at widths 32-256 (0.09M-2.1M parameters) with the common 0.2 sqrt(max dim) Muon update, compared against the width-free, width^-1/2 and width^-1 rules, plus a control that moves only the Muon step (`--muon_mult`) with every Adam rate fixed.
