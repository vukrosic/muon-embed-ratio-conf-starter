<!-- starter-top:start -->
# Wider Models Want a Smaller Muon Step at the Same Embedding Step

**Paper starter** · LLM training: learning rate, Muon, schedules · no GPU needed · reproduce check: 12 runs of about 10 s each on a laptop CPU

![Main result](figs/fig1_main.png)

**Question:** At fixed embedding and head learning rates, how does the best Muon step multiplier change with width?

**Result:** With the embedding and output-head learning rates fixed, the best Muon step falls as the model gets wider: from 0.71 to 0.14 times the embedding step between widths 32 and 256 (QK-norm on), close to 1/width when one rate moves both the Muon step and the norm gains; moving only the Muon step gives width^-0.36, so more than half of the drop comes from the norm gains.

[Read the paper (PDF)](PAPER.pdf) · [Next experiments](direction/IDEAS.md) · [Closest papers](direction/LITERATURE.md) · [Baselines](baselines/README.md)

## Take this starter

Click **Fork** at the top right. The copy is yours to run, change and write up. [See who else is working on it](https://github.com/vukrosic/muon-embed-ratio-conf-starter/forks).

## Start in 60 seconds

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/vukrosic/muon-embed-ratio-conf-starter?quickstart=1)

This opens the repo in your browser with everything installed. Then run `./reproduce.sh` in the terminal.

On your own computer:

```bash
git clone https://github.com/vukrosic/muon-embed-ratio-conf-starter
cd muon-embed-ratio-conf-starter
pip install -r requirements-train.txt
./reproduce.sh
```

The first run downloads one FineWeb-Edu shard (about 95 MB) once and builds the token files. If the download stops, run it again: it resumes where it stopped.

## Your first experiment

Each line can start the same day. Width-32 and width-64 runs take 5-10 s on a laptop CPU; width-256 runs take about 70 s. `for v in 0.026 0.051 0.1 0.14 0.196 0.274; do python3 testbed/train.py --batch 8 --d 256 --decay 0.2 --emb_lr 0.01 --head_lr 0.01 --heads 4 --layers 2 --sched cos --seq 128 --steps 200 --lr $v --out runs/ideas.jsonl; done` is the base sweep (largest width of Figure 1).

**Past the largest width.** Rerun the base sweep with `--d 512`. If the best value leaves the muP hidden rate (width^-1) line by more than one grid step, the rule bends.

Write down which result you expect before you run it. More questions: [direction/IDEAS.md](direction/IDEAS.md).

## Paste this into your AI

```text
I am working on the research starter in this repo: "Wider Models Want a Smaller Muon Step at the Same Embedding Step".
1. Read README.md, PAPER.md, direction/DIRECTION.md and direction/IDEAS.md.
2. Run ./reproduce.sh and check that every run matches its expected result. If one does not, stop and tell me.
3. Explain the main result to me in 3 plain sentences and show the main table.
4. Take question 1 from direction/IDEAS.md. Before running anything, write down which result would support it and which would reject it.
5. Run it on CPU, each run 10 seconds or less. Save the rows to runs/ideas.jsonl. Do not change the settings that grid.jsonl uses.
6. Show me the new numbers next to the paper's numbers in one table, and tell me in one sentence what we learned.
```

## About this starter

<!-- starter-top:end -->
At fixed embedding and output-head learning rates, the best Muon step shrinks as the model gets wider: from 0.71 to 0.14 times the embedding step between widths 32 and 256 when one rate also moves the norm gains, close to 1/width; moving only the Muon step gives width^-0.36 (widths 16-64). One Muon step for every width is the worst of 5 published rules. Paper: `PAPER.pdf` (source `PAPER.md`).

| Path | What it is |
|---|---|
| `testbed/` | Decoder-only transformer (RMSNorm, RoPE, QK-norm, SwiGLU, untied head), Muon on block matrices, Adam on embeddings, head and norms; every setting is a flag of `train.py` (`--muon_mult` scales the Muon step); each run appends one JSON row. |
| `data/` | FineWeb-Edu token files, 1,024-token BPE (`testbed/prepare_data.py`). |
| `runs/index_rows.jsonl` | 119 earlier runs of the same testbed: shared-rate sweeps at widths 32-256 with embedding and head rates fixed at 0.01, QK-norm on and off. |
| `runs/new.jsonl` | The 26 new control runs: only `--muon_mult` swept, every Adam rate fixed at 0.01, widths 16, 32, 64. |
| `runs/rules.json`, `runs/summary.json`, `runs/control.json` | Best ratio per width, rule scores, fits, control result. |
| `analysis/` | `auto_analysis.py` (sweeps, rule scores, Figure 2), `fig1_control.py` (Figure 1 and the control), `run_grid.py`, `check_repro.py`. |
| `baselines/README.md` | The 5 published step-size rules and their scores. |
| `direction/` | `DIRECTION.md`, `IDEAS.md` (open questions with commands), `LITERATURE.md` (closest papers). |
| `reproduce.sh` | Reruns 12 runs of the Figure 1 sweeps (5-10 s each on a laptop CPU) and checks each loss within 0.003. |

```bash
pip install -r requirements-train.txt
./reproduce.sh                                    # rerun and check 12 runs
python3 analysis/auto_analysis.py . && python3 analysis/fig1_control.py .
python3 paper/build_pdf.py "$PWD"                 # PAPER.md -> PAPER.pdf
```

Small scale: 92k-2.1M parameters, 200-step runs, CPU only, no GPU check.

<!-- starter-footer:start -->

## Talk to others working on it

- Free AI researcher Discord: https://discord.gg/6AbXGpKTwN
- AI Research School on Skool: https://www.skool.com/become-ai-researcher-2669

<!-- starter-footer:end -->
