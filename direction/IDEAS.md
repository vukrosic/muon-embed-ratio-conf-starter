# Open questions

Each line can start the same day. Width-32 and width-64 runs take 5-10 s on a laptop CPU; width-256 runs take about 70 s. `for v in 0.026 0.051 0.1 0.14 0.196 0.274; do python3 testbed/train.py --batch 8 --d 256 --decay 0.2 --emb_lr 0.01 --head_lr 0.01 --heads 4 --layers 2 --sched cos --seq 128 --steps 200 --lr $v --out runs/ideas.jsonl; done` is the base sweep (largest width of Figure 1).

1. **Past the largest width.** Rerun the base sweep with `--d 512`. If the best value leaves the muP hidden rate (width^-1) line by more than one grid step, the rule bends.
2. **Longer runs.** Double `--steps`. A slope that moves by more than its error bar means the result depends on run length.
3. **Another schedule.** Use `--sched wsd`. The same best values would make the result schedule-free.
4. **Anchor choice.** Score the rules from the smallest width instead (spec `rules.anchor`). A rule that only works near its anchor is weaker than its mean suggests.
5. **GPU check at 20M parameters.** The 5 rules at the largest size the run bank allows; the ranking is the result to check.
6. **Muon-only control at larger widths.** Fix `--lr 0.01 --emb_lr 0.01 --head_lr 0.01` and sweep `--muon_mult 0.05,0.07,0.1,0.14,0.2,0.28,0.4` at `--d 128 --heads 2` and `--d 256 --heads 4`. If the best ratio follows width^-1/2 within one grid step, the Muon step alone obeys the spectral condition.
7. **Shared rate with fixed norm gains.** Sweep `--lr` at each width with `--norm_lr 0.01`. A slope near the control's -0.36 instead of -0.92 confirms the norm gains carry the rest of the drop.
