"""Figure 1 and the control result.

    python3 analysis/fig1_control.py .

(a) loss above each sweep's best against Muon step / embedding step, one curve per width
    (reused sweeps of the shared rate, QK-norm on).
(b) best Muon step / embedding step against width for three sweep kinds:
    shared rate swept (norm gains follow it), QK-norm on and off (runs/rules.json from auto_analysis.py);
    only the Muon step swept (--muon_mult, every Adam rate fixed at 0.01; runs/new.jsonl).
Writes runs/control.json and figs/fig1_main.png (plus figs/fig1_main.custom so auto_analysis keeps it).
"""
import json, math, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

P = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else ".")


def best_of(curve):
    """Lowest-loss value, refined by a parabola in log value through it and its two neighbours."""
    curve = sorted(curve)
    xs = [math.log(v) for v, _ in curve]; ys = [l for _, l in curve]
    i = int(np.argmin(ys))
    if i in (0, len(ys) - 1):
        return curve[i][0], True
    a, b, c = np.polyfit(xs[i - 1:i + 2], ys[i - 1:i + 2], 2)
    x = -b / (2 * a) if a > 0 else xs[i]
    return math.exp(min(max(x, xs[i - 1]), xs[i + 1])), False


rules = json.load(open(os.path.join(P, "runs/rules.json")))
main = {}
for g in rules["groups"]:
    main[g["key"]["qk_norm"]] = [(s["x"], s["best"], s["curve"], s["loss_min"]) for s in g["sweeps"]]

ctl = {}
for l in open(os.path.join(P, "runs/new.jsonl")):
    r = json.loads(l); c = r["config"]
    if c["lr"] != 0.01 or c["emb_lr"] != 0.01:
        continue
    ctl.setdefault(c["d"], []).append((c["lr"] * c["muon_mult"] / c["emb_lr"], r["val_loss"], r.get("seconds")))
control = []
for d in sorted(ctl):
    b, edge = best_of([(v, l) for v, l, _ in ctl[d]])
    control.append(dict(d=d, best=b, edge=edge, loss_min=min(l for _, l, _ in ctl[d]), n=len(ctl[d]),
                        curve=sorted((v, l) for v, l, _ in ctl[d])))
xs = np.log([c["d"] for c in control]); ys = np.log([c["best"] for c in control])
slope, icpt = np.polyfit(xs, ys, 1)
# matched widths: control loss vs shared-rate sweep loss (QK-norm on)
m1 = {x: lm for x, _, _, lm in main[1]}
gap = {c["d"]: round(m1[c["d"]] - c["loss_min"], 4) for c in control if c["d"] in m1}
s_main = {q: float(np.polyfit(np.log([x for x, *_ in v]), np.log([b for _, b, *_ in v]), 1)[0]) for q, v in main.items()}
out = dict(control=control, control_slope=float(slope), main_slope_by_qk_norm=s_main,
           loss_gain_fixed_norm_rate=gap,
           note="control: --lr 0.01 (so norm-gain rate 0.01), --emb_lr 0.01, --head_lr 0.01, --muon_mult swept")
json.dump(out, open(os.path.join(P, "runs/control.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "control"}, indent=1))
for c in control:
    print(c["d"], round(c["best"], 3), c["edge"], c["loss_min"])

# ---- figure
plt.rcParams.update({"font.size": 8})
fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.8))
cols = plt.cm.viridis(np.linspace(0, 0.9, 4))
for (x, best, curve, lm), col in zip(sorted(main[1]), cols):
    cv = [(v, l - lm) for v, l in curve if l - lm < 0.15]
    a.plot([v for v, _ in cv], [l for _, l in cv], "o-", ms=3, color=col, label=f"width {x}")
    a.plot([best], [0], "*", ms=9, color=col, mec="k", mew=0.5)
a.set_xscale("log"); a.set_ylim(-0.005, 0.12)
a.set_xlabel("Muon step / embedding step"); a.set_ylabel("loss above the sweep's best")
a.set_title("(a) one sweep per width (QK-norm on)", fontsize=8, loc="left"); a.legend(frameon=False, fontsize=7)

W = np.array([16, 32, 64, 128, 256])
anc = dict(main[1])[64] if False else [s for s in main[1] if s[0] == 64][0][1]
b.plot(W, anc * np.ones_like(W, dtype=float), "--", color="#999999", lw=1, label="same step at every width")
b.plot(W, anc * (64 / W) ** 0.5, ":", color="#d95f02", lw=1.2, label="width$^{-1/2}$ (spectral condition)")
b.plot(W, anc * (64 / W), "-.", color="#1b9e77", lw=1.2, label="width$^{-1}$ (muP hidden rate)")
for q, mk, col, lab in ((1, "o", "#1f4e9c", "shared rate, QK-norm on"), (0, "s", "#7f7f7f", "shared rate, QK-norm off")):
    v = sorted(main[q]); b.plot([x for x, *_ in v], [bb for _, bb, *_ in v], mk + "-", color=col, ms=5, lw=1, label=lab)
b.plot([c["d"] for c in control], [c["best"] for c in control], "D-", color="#e7298a", ms=5, lw=1,
       label="only Muon step moved")
b.set_xscale("log", base=2); b.set_yscale("log"); b.set_xticks(W); b.set_xticklabels([str(w) for w in W])
b.minorticks_off(); b.set_xlabel("width"); b.set_ylabel("best Muon step / embedding step")
b.set_title("(b) best value against width", fontsize=8, loc="left")
b.legend(frameon=False, fontsize=6, loc="center left", bbox_to_anchor=(1.0, 0.5))
for ax in (a, b):
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(P, "figs/fig1_main.png"), dpi=200)
open(os.path.join(P, "figs/fig1_main.custom"), "w").write("written by analysis/fig1_control.py\n")

# ---- Figure 2: loss each rule gives up, averaged over the two settings, against width
fig, a = plt.subplots(figsize=(3.4, 2.2))
sty = ["--", "-", "-", ":", "-.", "-"]
for r, ls in zip(rules["rules"], sty):
    by = {}
    for q in r["per_sweep"]:
        by.setdefault(q["x"], []).append(max(q["regret"], 4e-4))
    xs_ = sorted(by); ys_ = [np.mean(by[x]) for x in xs_]
    a.plot(xs_, ys_, "o" + ls if not r.get("fitted") else "k--", ms=3, lw=1, label=r["name"].replace("^-1/2", "$^{-1/2}$").replace("^-1/4", "$^{-1/4}$").replace("^-1)", "$^{-1}$)"))
a.set_xscale("log", base=2); a.set_yscale("log"); a.set_xticks([32, 64, 128, 256]); a.set_xticklabels(["32", "64", "128", "256"])
a.minorticks_off(); a.set_xlabel("width"); a.set_ylabel("loss above best")
a.spines[["top", "right"]].set_visible(False)
a.legend(fontsize=5.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=2)
fig.tight_layout()
fig.savefig(os.path.join(P, "figs/fig2_rules.png"), dpi=200, bbox_inches="tight")
open(os.path.join(P, "figs/fig2_rules.custom"), "w").write("written by analysis/fig1_control.py\n")
