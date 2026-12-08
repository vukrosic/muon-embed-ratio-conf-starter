# Wider Models Want a Smaller Muon Step at the Same Embedding Step

## Abstract

When a model gets wider, the best step for Muon's hidden matrices shrinks, even with the embedding and output-head learning rates held fixed, and more than half of that drop comes from the norm gains that share Muon's learning rate. We swept the Muon step, as a ratio to the embedding step, at widths 32 to 256 and scored 5 published rules by the loss each gives up. When one rate moves both the Muon step and the norm gains, the best ratio falls about as 1/width, the muP rule for hidden layers (Yang et al. 2022), which stays within 0.002 loss of the best on average. Keeping one step for every width, as the common 0.2 sqrt(max dim) Muon scaling suggests, loses the most. A control that moves only the Muon step, with every Adam rate fixed, finds the best step shrinking as width^-0.36 (widths 16-64), so more than half of the 1/width drop comes from the norm gains sharing the Muon rate. The closest work, Qiu et al. (2025), studies Muon learning-rate transfer across width under muP-style rules; we add the measured step ratio and that control. Limits: 92k-2.1M parameters, 200-step runs, no GPU check.

![](figs/fig1_main.png)

**Figure 1.** Wider models want a smaller Muon step at the same embedding step. The x quantity is the Muon learning rate times the Muon step multiplier, divided by the embedding learning rate (0.01); the output-head rate is also 0.01. (a) Validation loss above each sweep's best against that ratio, one curve per width, QK-norm on; stars mark each sweep's best (parabola in log ratio through the lowest point and its two neighbours). (b) Best ratio against width. Blue and grey: one learning rate shared by Muon and the norm gains is swept, with and without QK-norm (0.71 to 0.14 and 0.78 to 0.10 from width 32 to 256). Pink: only the Muon step multiplier moves, every Adam rate fixed at 0.01. Lines: published rules started from the width-64 sweep. Settings: 2 layers, 200 steps, batch 8, 128-token windows, cosine schedule.

## 1 Introduction

Muon updates the hidden matrices of a transformer; Adam updates the embedding, the output head and the norm gains. Each group has its own step. Example: with the embedding learning rate at 0.01 and the Muon rate at 0.004, the Muon step / embedding step ratio is 0.4. When a small model is made wider, someone has to decide how this ratio moves. Published rules disagree. The 0.2 sqrt(max dim) Muon scaling of Liu et al. (2025) is meant to keep one Muon rate right at every width. The spectral condition (Yang et al. 2023) asks for a Muon step falling as width^-1/2 under that scaling. muP (Yang et al. 2022) cuts the hidden-layer rate as 1/width while the embedding rate stays fixed. Global rules fitted on whole models, by Kaplan et al. (2020) and DeepSeek-AI (2024), lower the rate slowly with size (here about width^-0.2 and width^-1/4).

We ask: at fixed embedding and head learning rates, how does the best Muon step multiplier change with width? We find:

1. **The best Muon step shrinks with width at a fixed embedding step.** Swept with one shared rate for Muon and the norm gains, the best ratio falls from 0.71 to 0.14 between widths 32 and 256 with QK-norm (0.78 to 0.10 without), a fitted slope of width^-0.92 over both (Section 3.1). Most of this slope comes from the norm gains (point 3).
2. **Among published rules, 1/width predicts it best; one step for every width predicts it worst.** Starting from width 64, the muP hidden rate (width^-1) loses 0.002 loss on average, the spectral condition (width^-1/2) 0.006, and the same step at every width 0.022, up to 0.041 at width 256 without QK-norm (Section 3.2).
3. **More than half of the 1/width drop comes from the norm gains.** Moving only the Muon step, with every Adam rate fixed at 0.01, the best ratio still falls but more slowly: 0.45, 0.40 and 0.27 at widths 16, 32 and 64 (width^-0.36), and the fixed norm-gain rate lowers loss by 0.018 at width 32 and 0.009 at width 64 (Section 3.3).

Who it is for: anyone who tunes Muon and Adam learning rates separately on a small model and then makes it wider.

## 2 Setup

**Model and optimizers.** A decoder-only transformer with RMSNorm, rotary position embeddings, QK-norm, a SwiGLU MLP, no biases and an untied output head. Muon (Nesterov momentum 0.95, 5 Newton-Schulz steps) updates the block matrices; Adam updates the embeddings, the output head and the norm gains. Text is FineWeb-Edu with a BPE vocabulary of 1,024 tokens. All sweeps in Figure 1 use 2 layers, 200 steps, batch 8, 128-token windows, cosine schedule.

**Runs.** 145 runs: 119 reused from earlier small-scale studies on the same model, code and data, and 26 new control runs (Section 3.3). The 119 reused runs form 8 sweeps of the Muon step / embedding step (each with at least 4 values and every other setting equal); 8 have their best value inside the swept range. Models have 92k-2.1M parameters (widths 32-256, 2 layers) and train on 0.20M tokens. **Best value.** For each sweep we take the value with the lowest validation loss and refine it with a parabola in log value through its two neighbours.

**Scoring a rule.** Each rule sets the Muon step / embedding step at every width, starting from the best value of the width 64 sweep in the same setting. Its score at a width is the validation loss at that value (linear in log value between swept points) minus the sweep's lowest loss; lower is better. A value outside the swept range is scored at the nearest swept value and marked ≥, a lower bound.

## 3 Results

| Rule for the Muon step / embedding step | 32 | 64 | 128 | 256 | Mean |
|---|---|---|---|---|---|
| 1. same step at every width (Liu et al. 2025) | 0.017 | 0.000 | 0.017 | 0.033 | 0.022 |
| 2. Kaplan log rule (Kaplan et al. 2020) | 0.013 | 0.000 | 0.013 | 0.019 | 0.015 |
| 3. DeepSeek compute rule (width^-1/4) (DeepSeek-AI 2024) | 0.012 | 0.000 | 0.012 | 0.016 | 0.013 |
| 4. spectral condition (width^-1/2) (Yang et al. 2023) | 0.007 | 0.000 | 0.007 | 0.005 | 0.006 |
| 5. muP hidden rate (width^-1) (Yang et al. 2022) | 0.001 | 0.000 | 0.001 | 0.004 | 0.002 |
| fitted power law: best ∝ d^-0.92 | 0.002 | 0.000 | 0.001 | 0.003 | 0.002 |

**Table 1.** Loss above each sweep's best when the Muon step / embedding step is set by a rule anchored at the width 64 sweep. Columns are values of the width, averaged over 2 settings; the mean leaves out the anchor sweeps. ≥ marks a rule value outside the swept range, scored at the nearest swept value, so the true loss is higher. Differences below about 0.002 are within the resolution of the swept grid.

### 3.1 How the best value moves

In the main setting the best Muon step / embedding step is 0.713, 0.348, 0.185, 0.143 at width 32, 64, 128, 256 (Figure 1b). A least-squares fit of log best value on log width, with one intercept per setting over 8 sweeps, gives slope -0.92 ± 0.11, so each doubling multiplies the best value by 0.53. The fit pools the 2 settings, QK-norm on and off; without QK-norm the drop is steeper (0.78 to 0.10).

### 3.2 Which rule predicts it

The muP hidden rate (width^-1) (Yang et al. 2022) loses 0.002 on average. The spectral condition (width^-1/2) (Yang et al. 2023) loses 0.006 on average. The DeepSeek compute rule (width^-1/4) (DeepSeek-AI 2024) loses 0.013 on average. The Kaplan log rule (Kaplan et al. 2020) loses 0.015 on average. The same step at every width rule (Liu et al. 2025) loses 0.022 on average. The fitted power law loses 0.002.

![](figs/fig2_rules.png)

**Figure 2.** The 1/width rule stays within 0.008 loss of each sweep's best; one step for every width loses up to 0.041. Loss above each sweep's best when the Muon step / embedding step is set by each rule, against the width; the dashed line is the fitted power law. Points at the floor (0.0004) are below the resolution of the swept grid.

### 3.3 Control: move only the Muon step

In Sections 3.1-3.2 one learning rate is swept, and in this code it sets both the Muon step and the Adam rate of the norm gains. To separate the two, we fix every Adam rate (embedding, output head, norm gains) at 0.01 and sweep only the Muon step multiplier (8-9 values from 0.1 to 2.24) at widths 16, 32 and 64, 26 new runs. The best ratio still falls with width, but more slowly: 0.45, 0.40 and 0.27 at widths 16, 32 and 64, a fitted slope of width^-0.36 (pink in Figure 1b). The fixed norm-gain rate also lowers the best loss, by 0.018 at width 32 and 0.009 at width 64. So the Muon step alone shrinks more slowly than 1/width; the rest of the 1/width drop in the shared-rate sweeps comes from the norm gains. Whether the Muon-only slope stays near width^-1/2 at widths 128-256 is open.

## 4 Related work

**Closest.** Qiu et al. (2025) measured learning-rate transfer for Muon and Shampoo across width and depth under muP-style per-layer rules. The gap this paper takes: the measured best Muon step divided by a fixed embedding step at each width, with the common 0.2 sqrt(max dim) Muon update, and a control that moves only the Muon step.

**Rules scored here.** Liu et al. 2025: Muon update scaled by 0.2 sqrt(max dim) to match the update size of Adam, so one learning rate is meant to fit every width. Kaplan et al. 2020: best learning rate 0.003239 - 0.0001395 ln N in the non-embedding parameter count N (here N = 12 n_layer d^2 = 24 d^2, since every model has 2 layers). DeepSeek-AI 2024: best learning rate 0.3118 C^-0.125 in compute C; at fixed tokens C grows as width^2, so the rate falls as width^-1/4. Yang et al. 2023: update spectral norm fixed across width; with the 0.2 sqrt(max dim) factor this means a step falling as width^-1/2. Yang et al. 2022: hidden-layer learning rate falls as 1/width while the embedding rate stays fixed (Adam muP).

## 5 Limits and open questions

The width spans 32-256 (16-64 for the control) and models stop at 2.1M parameters; the slope may bend outside this range, and between widths 128 and 256 the QK-norm curve already flattens (0.185 to 0.143). Width 32 uses one head of size 32, the other widths heads of size 64. Every run is 200 steps on 0.20M tokens on CPU; a GPU check at 20M parameters is open. Each best value comes from one run per grid point. Open questions are in `direction/IDEAS.md`.

## References

- Jordan, K., Jin, Y., Boza, V., You, J., Cesista, F., Newhouse, L., and Bernstein, J. Muon: An optimizer for hidden layers in neural networks. 2024. https://kellerjordan.github.io/posts/muon/
- Liu, J., Su, J., Yao, X., Jiang, Z., Lai, G., Du, Y., et al. Muon is scalable for LLM training. arXiv:2502.16982, 2025.
- Penedo, G., Kydlíček, H., Lozhkov, A., Mitchell, M., Raffel, C., Von Werra, L., and Wolf, T. The FineWeb datasets: Decanting the web for the finest text data at scale. arXiv:2406.17557, 2024.
- Zhang, B. and Sennrich, R. Root mean square layer normalization. NeurIPS 2019.
- Su, J., Lu, Y., Pan, S., Murtadha, A., Wen, B., and Liu, Y. RoFormer: Enhanced transformer with rotary position embedding. arXiv:2104.09864, 2021.
- Shazeer, N. GLU variants improve transformer. arXiv:2002.05202, 2020.
- Henry, A., Dachapally, P. R., Pawar, S., and Chen, Y. Query-key normalization for transformers. Findings of EMNLP 2020.
- Qiu et al. Hyperparameter transfer enables consistent gains of matrix-preconditioned optimizers across scales. arXiv:2512.05620, 2025.
- Kaplan, J., McCandlish, S., Henighan, T., Brown, T. B., Chess, B., Child, R., Gray, S., Radford, A., Wu, J., and Amodei, D. Scaling laws for neural language models. arXiv:2001.08361, 2020.
- DeepSeek-AI. DeepSeek LLM: Scaling open-source language models with longtermism. arXiv:2401.02954, 2024.
- Yang, G., Simon, J. B., and Bernstein, J. A spectral condition for feature learning. arXiv:2310.17813, 2023.
- Yang, G., Hu, E. J., Babuschkin, I., Sidor, S., Liu, X., Farhi, D., Ryder, N., Pachocki, J., Chen, W., and Gao, J. Tensor Programs V: Tuning large neural networks via zero-shot hyperparameter transfer. arXiv:2203.03466, 2022.
