#!/usr/bin/env python3
"""Story figures for the revised paper (all read from outputs/; no hard-coded results except labels)."""
from pathlib import Path
import numpy as np, pandas as pd, torch, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from algostab.analysis.fourier_analysis import embedding_power_spectrum, key_frequencies
from algostab.models import build_model

BASE = Path(__file__).resolve().parents[3]
OUT = BASE / "learned-algorithm-stability" / "outputs"; FIG = BASE / "paper" / "figures"
RED, BLUE, GREY, GREEN, ORANGE = "#c0392b", "#4a6fa5", "#8c8c8c", "#2e8b57", "#e08e0b"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 220})
rng = np.random.default_rng(7)

def spec(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = build_model(ck["config"], d_vocab=int(ck["dataset_meta"]["vocab"]), n_ctx=int(ck["dataset_meta"]["n_ctx"]))
    m.load_state_dict(ck["model_state_dict"]); return embedding_power_spectrum(m, int(ck["dataset_meta"]["modulus"]))

def boot_rate(df, key="end_subspace_dist", by="parent_id"):
    pr = df.groupby(by)[key].apply(lambda v: (v > 0.1).mean()).values
    b = [rng.choice(pr, len(pr)).mean() for _ in range(2000)]
    return pr.mean(), *np.percentile(b, [2.5, 97.5])

# ---------------------------------------------------------------- Fig 1: the phenomenon in one case
def fig_hero():
    z = np.load(OUT / "scale40" / "review_spectrum_parent_013_seed313_s25_d0.npz")
    ctrl, br = z["ctrl"], z["branch"]; steps = 25 + 50 * np.arange(len(ctrl))
    focus = {11: ("freq 11 (control only)", BLUE), 19: ("freq 19 (branch only)", RED), 6: ("freq 6 (shared)", GREY), 26: ("freq 26 (shared)", "#555555")}
    A = pd.read_csv(OUT / "scale40" / "ablation.csv"); A = A[(A.parent == "parent_013_seed313") & (A.step == 25)]
    fig = plt.figure(figsize=(11, 3.6)); gs = fig.add_gridspec(1, 4, width_ratios=[1.05, 1.3, 1.3, 1.0])
    ax = fig.add_subplot(gs[0]); s0 = spec(OUT / "scale40/checkpoints/parent_013_seed313/step_000025.pt")
    ax.bar(np.arange(1, 30), s0, color=[focus[k][1] if k in focus else "#cfd8dc" for k in range(1, 30)])
    ax.set_title("A. Shared checkpoint (step 25)"); ax.set_xlabel("Fourier frequency $k$"); ax.set_ylabel("Embedding power (normalized)")
    ax.text(0.97, 0.95, "val acc = 0%\nno circuit yet", transform=ax.transAxes, ha="right", va="top", fontsize=8)
    for i, (S, ttl) in enumerate([(ctrl, "B. Control (no perturbation)"), (br, r"C. Branch ($\alpha=0.05$ weight noise)")]):
        ax = fig.add_subplot(gs[1 + i])
        for k, (lab, c) in focus.items(): ax.plot(steps, S[:, k - 1], color=c, lw=1.8 if k in (11, 19) else 1.0, label=lab)
        ax.set_xscale("log"); ax.set_xlabel("Training step"); ax.set_title(ttl); ax.set_ylim(0, max(ctrl.max(), br.max()) * 1.05)
        ax.axvspan(400, 500, color="#eeeeee", zorder=0); ax.text(450, ax.get_ylim()[1] * 0.97, "100% val\nacc", ha="center", va="top", fontsize=7, color="#666")
        if i == 0: ax.set_ylabel("Embedding power"); ax.legend(fontsize=7, loc="center left", frameon=False)
    ax = fig.add_subplot(gs[3])
    get = lambda f: A[A.freq == f].iloc[0]
    labs = ["ablate 11", "ablate 19"]; b = [get(11).branch_acc_drop, get(19).branch_acc_drop]; c = [get(11).ctrl_acc_drop, get(19).ctrl_acc_drop]
    x = np.arange(2); ax.bar(x - 0.18, c, 0.36, color=BLUE, label="control"); ax.bar(x + 0.18, b, 0.36, color=RED, label="branch")
    ax.set_xticks(x); ax.set_xticklabels(labs); ax.set_ylabel("Accuracy drop when frequency removed"); ax.legend(fontsize=7, frameon=False)
    ax.set_title("D. Removing freq 19 breaks only the branch")
    fig.text(0.5, -0.04, "Both runs end at 100% validation accuracy and give identical predictions on all $59^2$ inputs (parent seed313, $K=5{,}000$).", ha="center", fontsize=8.5)
    fig.tight_layout(); fig.savefig(FIG / "story_fig1_one_case.png", bbox_inches="tight"); plt.close(fig)

# ---------------------------------------------------------------- Fig 3: window (K=5000 persistence) + causal
def fig_window():
    d = pd.read_csv(OUT / "scale40" / "fork_timing.csv"); P = pd.read_csv(OUT / "scale40" / "persist_k5000.csv")
    A = pd.read_csv(OUT / "scale40" / "ablation.csv")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5))
    ax = axes[0]
    for i, s in enumerate([25, 50, 75, 100]):
        v = d[d.fork_step == s].end_subspace_dist.values; j = rng.uniform(-.17, .17, len(v))
        ax.scatter(i + j, v, s=10, c=np.where(v > .1, RED, BLUE), alpha=.7, lw=0)
        ax.text(i, 0.44, f"{(v>.1).sum()}/80", ha="center", color=RED, fontsize=8, fontweight="bold")
    ax.axhline(.25, ls="--", c=GREY, lw=.8); ax.text(3.45, .255, "one frequency\nswapped (2/8)", fontsize=6.5, ha="right", va="bottom", color=GREY)
    ax.axhline(.1, ls=":", c=RED, lw=.8); ax.set_xticks(range(4)); ax.set_xticklabels([25, 50, 75, 100]); ax.set_ylim(-.01, .47)
    ax.set_xlabel("Fork step $t$"); ax.set_ylabel("Embedding subspace distance to control"); ax.set_title("A. 320 branches, 40 parents ($K=2{,}000$)")
    ax = axes[1]; m = P.merge(d, on=["parent_id", "fork_step", "direction"], suffixes=("", "_2k"))
    for s in [25, 50, 75, 100]:
        r2, lo2, hi2 = boot_rate(d[d.fork_step == s]); ax.errorbar(s - 2, r2, [[r2 - lo2], [hi2 - r2]], fmt="o", c=BLUE, capsize=3, label="jump at $K=2{,}000$" if s == 25 else None)
        g = m[m.fork_step == s]; persisted = ((g.end_subspace_dist_2k > .1) & (g.end_subspace_dist > .1)).sum()
        ax.bar(s + 3, persisted / 80, 5, color=RED, alpha=.8, label="still jumped at $K=5{,}000$" if s == 25 else None)
    ax.set_xticks([25, 50, 75, 100]); ax.set_xlabel("Fork step $t$"); ax.set_ylabel("Fraction of branches"); ax.legend(fontsize=7.5, frameon=False)
    ax.set_title("B. Window closes; most jumps persist"); ax.text(62, .3, "parent-bootstrap 95% CI", fontsize=7, color=BLUE)
    ax = axes[2]; sw = A[(A.type == "swap") & (A.parent != "parent_028_seed328") & ~((A.parent == "parent_024_seed324") & (A.dir == 1))]
    for lab, x0, sub in [("ablate branch-only freq", 0, sw[sw.freq_set_only_in == "branch"]), ("ablate control-only freq", 1, sw[sw.freq_set_only_in == "ctrl"])]:
        for _, r in sub.iterrows(): ax.plot([x0 - .15, x0 + .15], [r.ctrl_acc_drop, r.branch_acc_drop], c="#999", lw=.7)
        ax.scatter(np.full(len(sub), x0 - .15), sub.ctrl_acc_drop, c=BLUE, s=22, zorder=3, label="control" if x0 == 0 else None)
        ax.scatter(np.full(len(sub), x0 + .15), sub.branch_acc_drop, c=RED, s=22, zorder=3, label="branch" if x0 == 0 else None)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["remove branch-only\nfrequency", "remove control-only\nfrequency"]); ax.set_xlim(-.5, 1.5)
    ax.set_ylabel("Accuracy drop (full $p^2$ grid)"); ax.set_title(f"C. Double dissociation ({sw.parent.nunique()} distinct swaps)"); ax.legend(fontsize=7.5, frameon=False)
    fig.tight_layout(); fig.savefig(FIG / "story_fig3_window_causal.png", bbox_inches="tight"); plt.close(fig)

# ---------------------------------------------------------------- Fig 4: competition from initialization
def fig_competition():
    parents = sorted((OUT / "scale40" / "checkpoints").glob("parent_*")); steps = [0, 25, 50, 100]
    ov = {s: [] for s in steps}; nulls = []
    for p in parents:
        fin = key_frequencies(spec(p / "step_020000.pt")); nulls.append(len(fin) / 29)
        for s in steps:
            sp = spec(p / f"step_{s:06d}.pt"); top = set(np.argsort(sp)[::-1][:len(fin)] + 1); ov[s].append(len(top & fin) / len(fin))
    Pm = pd.read_csv(OUT / "scale40" / "persist_k5000.csv"); g = Pm[Pm.end_freq_jaccard < 1]; ranks = []
    for _, r in g.iterrows():
        sp = spec(OUT / f"scale40/checkpoints/{r.parent_id}/step_{int(r.fork_step):06d}.pt"); order = list(np.argsort(sp)[::-1] + 1)
        ranks += [order.index(f) + 1 for f in set(map(int, r.end_freqs_branch.split("-"))) - set(map(int, r.end_freqs_ctrl.split("-")))]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.3))
    ax = axes[0]; mu = [np.mean(ov[s]) for s in steps]; ci = [np.percentile([rng.choice(ov[s], 40).mean() for _ in range(2000)], [2.5, 97.5]) for s in steps]
    ax.errorbar(range(4), mu, yerr=np.array([[m - c[0], c[1] - m] for m, c in zip(mu, ci)]).T, fmt="o-", c=RED, capsize=3, label="observed")
    ax.axhline(np.mean(nulls), ls="--", c=GREY, label="chance"); ax.set_xticks(range(4)); ax.set_xticklabels(["0 (init)", 25, 50, 100]); ax.set_ylim(0, 1)
    ax.set_xlabel("Training step"); ax.set_ylabel("Overlap of top-$|K|$ frequencies\nwith final key set"); ax.legend(frameon=False, fontsize=8)
    ax.set_title("A. Final circuit is favored from initialization")
    ax = axes[1]; ax.hist(ranks, bins=np.arange(.5, 30.5, 1), color=RED, alpha=.85); ax.axvspan(.5, 8.5, color="#fdecea", zorder=0)
    ax.set_xlabel("Rank of newly recruited frequency in fork-point spectrum"); ax.set_ylabel("Count")
    ax.set_title(f"B. Branches promote runner-ups ({np.mean(np.array(ranks)<=8):.0%} in top 8; chance 28%)")
    fig.tight_layout(); fig.savefig(FIG / "story_fig4_competition.png", bbox_inches="tight"); plt.close(fig)

# ---------------------------------------------------------------- Fig 6: optimizer state (matched controls)
def fig_adam():
    d = pd.read_csv(OUT / "stage2_factorial" / "review_adam_matched.csv"); d = d[d.cond != "control"]
    order = ["zero_m", "zero_both", "fresh", "transplant"]; labs = ["zero $m$\n(keep $v$)", "zero $m,v$", "fresh\noptimizer", "transplant\nother run's $m,v$"]
    cols = [GREY, ORANGE, ORANGE, RED]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4))
    for ax, s in zip(axes, [150, 500]):
        for i, c in enumerate(order):
            v = d[(d.step == s) & (d.cond == c)].end_subspace_dist.values
            ax.bar(i, v.mean(), color=cols[i], alpha=.75); ax.scatter(i + rng.uniform(-.15, .15, len(v)), v, c="k", s=12, zorder=3)
        fus = [d[(d.step == s) & (d.cond == c)].first_update_rel.median() / 0.0018 for c in order]
        ax.set_xticks(range(4)); ax.set_xticklabels([f"{l}\n[1st step {f:.1f}×]" for l, f in zip(labs, fus)], fontsize=7.5); ax.set_ylim(-0.005, .25); ax.axhline(.1, ls=":", c=RED, lw=.8)
        ax.set_title(f"{'A' if s==150 else 'B'}. Fork at step {s}, no weight noise"); ax.set_ylabel("Subspace distance to control ($K=5{,}000$)")
    fig.text(0.5, -0.02, "[1st step]: first post-fork update size relative to a normal step. Transplant has a normal-size update but the largest effect.", ha="center", fontsize=7.5)
    fig.tight_layout(); fig.savefig(FIG / "story_fig6_optimizer.png", bbox_inches="tight"); plt.close(fig)

# ---------------------------------------------------------------- Fig 5: generality (p=53, minibatch, reshuffle)
def fig_generality():
    d = pd.read_csv(OUT / "scale40" / "fork_timing.csv"); M = pd.read_csv(OUT / "mod53" / "fork_timing_k5000.csv")
    B = pd.read_csv(OUT / "minibatch" / "minibatch_fork_timing.csv"); B["parent_id"] = B.seed
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    ax = axes[0]
    series = [(d, "full-batch, $p=59$, weight noise (40 parents)", BLUE, "o-"), (M, "full-batch, $p=53$, weight noise (12)", GREEN, "s-"),
              (B[B.cond.str.startswith("weight")], "minibatch, $p=59$, weight noise (12)", ORANGE, "^-"),
              (B[B.cond == "reshuffle"], "minibatch, $p=59$, batch order only (12)", RED, "D--")]
    for k, (df, lab, c, ls) in enumerate(series):
        st = sorted(df.fork_step.unique()); r = [boot_rate(df[df.fork_step == s]) for s in st]
        ax.errorbar(np.array(st) + (k - 1.5) * 1.5, [x[0] for x in r], yerr=np.array([[x[0] - x[1], x[2] - x[0]] for x in r]).T, fmt=ls, c=c, capsize=2.5, label=lab, ms=4)
    ax.set_xlabel("Fork step $t$"); ax.set_ylabel("Fraction of branches with jump ($>0.10$)"); ax.set_ylim(0, 1); ax.legend(fontsize=7, frameon=False, loc="upper right")
    ax.set_title("A. The window replicates; data order alone also selects")
    ax = axes[1]; R = B[B.cond == "reshuffle"].pivot_table(index="seed", columns="fork_step", values="end_subspace_dist")
    im = ax.imshow(R.values, cmap="Reds", vmin=0, vmax=.45, aspect="auto"); ax.set_xticks(range(3)); ax.set_xticklabels(R.columns)
    ax.set_yticks(range(len(R))); ax.set_yticklabels(R.index, fontsize=7); ax.set_xlabel("Fork step $t$"); ax.set_ylabel("Minibatch parent seed")
    for i in range(R.shape[0]):
        for j in range(R.shape[1]): ax.text(j, i, f"{R.values[i,j]:.2f}", ha="center", va="center", fontsize=6.5, color="white" if R.values[i, j] > .25 else "black")
    plt.colorbar(im, ax=ax, label="subspace distance"); ax.set_title("B. Reshuffled future batches, no weight noise")
    fig.tight_layout(); fig.savefig(FIG / "story_fig5_generality.png", bbox_inches="tight"); plt.close(fig)

if __name__ == "__main__":
    import sys
    for name in (sys.argv[1:] or ["hero", "window", "competition", "adam", "generality"]):
        globals()[f"fig_{name}"](); print("done", name)
