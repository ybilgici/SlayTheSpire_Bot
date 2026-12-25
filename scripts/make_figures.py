"""README figürleri: report/results/ altındaki sonuçlardan report/figures/*.png üretir.
    python scripts/make_figures.py
"""
import csv
import glob
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "report" / "results", ROOT / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
# Kategorik sıra sabit (dataviz referans paleti, açık mod): 1 mavi, 2 turuncu, 3 su yeşili, 4 sarı
C1, C2, C3, C4 = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": .8, "axes.axisbelow": True,
                     "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight"})


def read_csv(p):
    with open(p) as f:
        return list(csv.DictReader(f))


def save(fig, name):
    fig.savefig(FIG / name, facecolor="white")
    plt.close(fig)
    print("wrote", name)


def fig_versions():
    s = json.loads((RES / "compare_v1_v2_v3_20261221" / "summary.json").read_text())["results"]
    vs = ["v1", "v2", "v3"]
    teach = [s[f"heuristic_{v}"] for v in vs]
    model = [s[f"model_{v}"] for v in vs]
    x, w = np.arange(3), .36
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for off, data, col, lab in [(-w / 2 - .01, teach, C2, "Teacher (rule-based heuristic)"),
                                (w / 2 + .01, model, C1, "Learned model (BC → PPO)")]:
        r = [100 * d["rate"] for d in data]
        e = [100 * d["ci95"] for d in data]
        ax.bar(x + off, r, w, color=col, label=lab, yerr=e, capsize=3, error_kw=dict(ecolor=INK2, lw=1))
        for xi, ri in zip(x + off, r):
            ax.text(xi, ri + 3.5, f"{ri:.1f}", ha="center", fontsize=9, color=INK)
    ax.axhline(100 * s["random"]["rate"], color=INK2, lw=1, ls="--")
    ax.text(-.6, 6, f"random agent: {100 * s['random']['rate']:.1f}%", ha="left", fontsize=8.5, color=INK2)
    ax.set_xticks(x, ["v1\nheuristic teacher", "v2\n+ potion rules", "v3\n+ re-measured rules, shop"])
    ax.set_ylabel("Act 1 completion (%)")
    ax.set_ylim(0, 100)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.2), ncol=2, fontsize=9)
    ax.set_title("Act 1 completion on 1,000 new paired seeds (95% CI)", fontsize=10.5, color=INK, loc="left")
    save(fig, "versions_act1.png")


def fig_bc():
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for d, col, lab in [("learning_curves", C1, "v1 teacher"), ("learning_curves_v2", C2, "v2 teacher"),
                        ("learning_curves_v3", C3, "v3 teacher")]:
        rows = read_csv(RES / d / "bc_20epochs.csv")
        ep = [int(r["epoch"]) for r in rows]
        acc = [100 * float(r["accuracy"]) for r in rows]
        ax.plot(ep, acc, color=col, lw=2, label=f"{lab}: {acc[-1]:.1f}% after {ep[-1]} epochs")
    ax.set_xlabel("BC epoch")
    ax.set_ylabel("Validation imitation accuracy (%)")
    ax.set_ylim(0, 100)
    ax.set_xlim(0, 20.5)
    ax.legend(loc="lower right", fontsize=9)
    ax.set_title("Behaviour cloning: held-out teacher-action accuracy", fontsize=10.5, color=INK, loc="left")
    save(fig, "bc_accuracy.png")


def fig_ppo():
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.3), sharey=True)
    for ax, fname, title in [(axes[0], "ppo_finetune.csv", "PPO fine-tune from BC (131k steps)"),
                             (axes[1], "ppo_continue.csv", "Continue from best checkpoint (262k steps)")]:
        for d, col, lab in [("learning_curves", C1, "v1"), ("learning_curves_v2", C2, "v2"),
                            ("learning_curves_v3", C3, "v3")]:
            rows = read_csv(RES / d / fname)
            st = [int(r["steps"]) / 1000 for r in rows]
            ax.plot(st, [int(r["completions"]) for r in rows], color=col, lw=2, marker="o", ms=3.5, label=lab)
            ax.axhline(int(rows[0]["heuristic_completions"]), color=col, lw=1, ls=":")
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_xlabel("PPO environment steps (thousands)")
    axes[0].set_ylabel("Act 1 completions / 100 dev seeds")
    fig.legend(*axes[0].get_legend_handles_labels(), title="version (dotted line = that version's teacher)",
               loc="upper center", bbox_to_anchor=(.5, -.02), ncol=3, fontsize=8.5, title_fontsize=8.5)
    axes[0].set_ylim(40, 100)
    save(fig, "ppo_finetune.png")


def fig_planner():
    rows = json.loads((RES / "v3_measurements" / "edge_check.json").read_text())["rows"]
    sel = [r for r in rows if r["shop_route"] == 0 and r["shop_buy"]]
    sel.sort(key=lambda r: r["relic_value"])
    grid = read_csv(RES / "v3_measurements" / "planner_grid.csv")
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.2))
    rv = [r["relic_value"] for r in sel]
    axes[0].plot(rv, [100 * r["rate"] for r in sel], color=C1, lw=2, marker="o", ms=5)
    for r in sel:
        axes[0].text(r["relic_value"], 100 * r["rate"] + .5, f"{100 * r['rate']:.1f}", ha="center", fontsize=8.5)
    axes[0].set_xlabel("Planner value of an elite's relic")
    axes[0].set_ylabel("Act 1 completion (%)")
    axes[0].set_title("Act 1 completion, 1,500 seeds", fontsize=10, color=INK, loc="left")
    axes[0].set_ylim(81.5, 90)
    axes[0].set_xticks(rv)
    axes[1].bar([str(r["relic_value"]) for r in sel], [r["elites_per_run"] for r in sel], color=C1, width=.55)
    axes[1].set_xlabel("Planner value of an elite's relic")
    axes[1].set_ylabel("Elite fights per run")
    axes[1].set_title("Elite fights per run", fontsize=10, color=INK, loc="left")
    save(fig, "planner_elites.png")
    _ = grid


def fig_methods():
    d = RES / "method_comparison"
    if not d.exists():
        print("skip methods (no results yet)")
        return
    ref = json.loads((d / "references.json").read_text())
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for algo, col, lab in [("ppo", C1, "PPO (MaskablePPO)"), ("dqn", C2, "DQN (masked, ε-greedy)")]:
        curves = [read_csv(p) for p in sorted(glob.glob(str(d / f"{algo}_seed*" / "curve.csv")))]
        if not curves:
            continue
        n = min(len(c) for c in curves)
        st = np.array([int(r["steps"]) for r in curves[0][:n]]) / 1000
        y = np.array([[100 * float(r["win_rate"]) for r in c[:n]] for c in curves])
        m, sd = y.mean(0), y.std(0, ddof=1)
        ax.plot(st, m, color=col, lw=2, label=f"{lab}, mean of {len(curves)} seeds")
        ax.fill_between(st, m - sd, m + sd, color=col, alpha=.18, lw=0)
    for k, col, lab in [("heuristic", INK2, "heuristic teacher"), ("random", INK2, "random")]:
        ax.axhline(100 * ref[k]["win_rate"], color=col, lw=1, ls="--")
        ax.text(ax.get_xlim()[1], 100 * ref[k]["win_rate"] + 1, lab, ha="right", fontsize=8.5, color=INK2)
    ax.set_xlabel("Environment steps (thousands)")
    ax.set_ylabel("Combat win rate on 200-start panel (%)")
    ax.set_ylim(0, 100)
    ax.legend(loc="lower right", fontsize=9)
    ax.set_title("Phase 1 from scratch: PPO vs DQN (±1 std over seeds)", fontsize=10.5, color=INK, loc="left")
    save(fig, "ppo_vs_dqn.png")


def fig_deaths():
    s = json.loads((RES / "compare_v1_v2_v3_20261221" / "summary.json").read_text())["results"]
    agents = ["model_v1", "model_v2", "model_v3"]
    kinds = [("normal", C3), ("elite", C4), ("boss", C2)]
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    left = np.zeros(3)
    for k, col in kinds:
        v = np.array([s[a]["deaths"].get(k, 0) for a in agents], float)
        ax.barh(agents, v, left=left, color=col, label=k, height=.55, edgecolor="white", linewidth=2)
        left += v
    for i, t in enumerate(left):
        ax.text(t + 5, i, f"{int(t)} losses", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(range(3), ["v1 model", "v2 model", "v3 model"])
    ax.invert_yaxis()
    ax.set_xlabel("Runs lost out of 1,000, by where the run ended")
    ax.set_xlim(0, 480)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.25), fontsize=9, ncol=3)
    ax.set_title("Where runs are lost: mostly the Act 1 boss", fontsize=10.5, color=INK, loc="left")
    save(fig, "deaths_by_type.png")


def fig_reward():
    d = RES / "reward_ablation"
    if not (d / "summary.json").exists():
        print("skip reward ablation (no results yet)")
        return
    S = json.loads((d / "summary.json").read_text())["variants"]
    names = [("sparse", "win/loss only"), ("linear", "+ remaining HP"), ("full", "+ quadratic HP loss\n(ours, Eq. 2)")]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.3))
    for ax, key, lab in [(axes[0], "act1", "Act 1 completion (%)"), (axes[1], "hp_lost_per_win", "HP lost per won combat")]:
        for i, (k, _) in enumerate(names):
            vals = np.array(S[k][key + "_per_seed"], float)
            ax.scatter(np.full(len(vals), i) + np.linspace(-.12, .12, len(vals)), vals, s=22, color=C1, alpha=.55,
                       zorder=3, linewidths=0)
            ax.errorbar(i + .28, vals.mean(), yerr=vals.std(ddof=1), fmt="o", color=INK, ms=6, capsize=4, lw=1.2,
                        zorder=4)
            ax.text(i + .38, vals.mean(), f"{vals.mean():.1f}", va="center", fontsize=8.5, color=INK)
        ax.set_xticks(range(3), [n for _, n in names], fontsize=8.5)
        ax.set_xlim(-.5, 2.8)
        ax.set_ylabel(lab)
    axes[0].set_title("Act 1 completion, 200 new runs", fontsize=10, color=INK, loc="left")
    axes[1].set_title("HP lost per won combat (lower is better)", fontsize=10, color=INK, loc="left")
    fig.text(.01, -.04, "Dots: individual training seeds (PPO, 197k steps each). Black: mean ± 1 std over 5 seeds.",
             fontsize=8.5, color=INK2)
    save(fig, "reward_ablation.png")


if __name__ == "__main__":
    for f in (fig_versions, fig_bc, fig_ppo, fig_planner, fig_deaths, fig_methods, fig_reward):
        f()
