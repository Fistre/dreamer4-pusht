"""Generate docs/expert_collection.png from results/expert_curves.csv and results/expert_ablations.csv."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
DOCS = HERE.parent / "docs"

INK = "#1c1917"
MUTED = "#57534e"
LIGHT_GRID = "#e7e5e4"
CRIMSON = "#dc2626"
BLUE = "#2563eb"
TEAL = "#0f766e"
NAVY = "#1e3a8a"
AMBER = "#b45309"
PLUM = "#7e3af2"
SLATE = "#64748b"


def load_ablations():
    with (HERE / "expert_ablations.csv").open() as f:
        return list(csv.DictReader(f))


def load_curves():
    with (HERE / "expert_curves.csv").open() as f:
        return list(csv.DictReader(f))


def main():
    abl = load_ablations()
    curves = load_curves()

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.1,
        "axes.edgecolor": "#a8a29e",
        "axes.linewidth": 0.8,
    })

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.6, 4.7), dpi=180, facecolor="white")

    # Panel (a): Controlled Near 105K Online SAC Ablations (Pretrained DINOv2 Prior + SIGReg Necessity)
    near_order = [
        ("scratch_no_pretrain", "Scratch\nViT-S", CRIMSON),
        ("frozen_dinov2", "Frozen\nDINOv2", "#ea580c"),
        ("no_sigreg", "No\nSIGReg", AMBER),
        ("full_hjepa", "DINOv2 +\nH-JEPA", TEAL),
        ("fdm_sigreg_no_idm", "DINOv2 +\nFDM+SIG", "#16a34a"),
    ]
    near_map = {r["name"]: r for r in abl if r["category"] == "near105k"}
    x = np.arange(len(near_order))
    w = 0.34
    wins_pct = [100.0 * int(near_map[k]["wins_gt_95"]) / int(near_map[k]["episodes"]) for k, _, _ in near_order]
    wins_str = [f'{near_map[k]["wins_gt_95"]}/{near_map[k]["episodes"]}' for k, _, _ in near_order]
    peaks = [float(near_map[k]["mean_peak_pct"]) for k, _, _ in near_order]
    bar_cols = [c for _, _, c in near_order]

    ax1.bar(x - w / 2, wins_pct, width=w, color=bar_cols, label="Wins > 95% (%, n/50)")
    ax1.bar(x + w / 2, peaks, width=w, color="#bfdbfe", edgecolor=BLUE, lw=0.7, label="Mean peak coverage (%)")
    for i in range(len(near_order)):
        ax1.text(x[i] - w / 2, wins_pct[i] + 1.8, f"{wins_pct[i]:.0f}%\n({wins_str[i]})",
                 ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=INK)
        ax1.text(x[i] + w / 2, peaks[i] + 1.5, f"{peaks[i]:.1f}%",
                 ha="center", va="bottom", fontsize=7.4, color=NAVY)

    # Inset note on paired pose probe (DINOv2 vs Scratch)
    probe_map = {r["name"]: r for r in abl if r["category"] == "probe"}
    p_scr = float(probe_map["scratch_step1800"]["pusher_mae_px"])
    p_din = float(probe_map["dinov2_step1800"]["pusher_mae_px"])
    ax1.text(
        0.03, 0.77,
        f"Pusher pose probe (1.8K SSL):\nScratch {p_scr:.1f} px vs DINOv2 {p_din:.1f} px",
        transform=ax1.transAxes, fontsize=7.6, color=INK,
        bbox=dict(boxstyle="round,pad=0.3", fc="#f8fafc", ec="#cbd5e1", lw=0.7),
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl, _ in near_order], fontsize=7.9, fontweight="bold", color=INK)
    ax1.set_ylim(0, 112)
    ax1.set_ylabel("Percentage (%) at 105K steps")
    ax1.set_title("(a) Visual Prior & H-JEPA Ablations (105K)", loc="left", fontsize=10.1, fontweight="bold", color=INK)
    ax1.grid(axis="y", color=LIGHT_GRID, lw=0.7)
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.legend(loc="upper left", fontsize=7.5, frameon=True)

    # Panel (b): Official Full-Random PushT Fixed-50 Win Curves (from expert_curves.csv)
    series = [
        ("sac", "Pure SAC (pass 365K, indep 39/50)", SLATE, "--", 1.5),
        ("mbpo_one", "1-Step MBPO (pass 360K, indep 45/50)", BLUE, "-.", 1.5),
        ("mbpo_four", "4-Action MBPO (pass 465K, indep 42/50)", PLUM, ":", 1.6),
        ("mbpo_one_wm4", "1-Step MBPO + 4-Step FDM (270K, 46/50)", TEAL, "-", 2.3),
    ]
    for key, label, col, ls, lw in series:
        pts = [r for r in curves if r["recipe"] == key]
        xs = np.array([int(r["physical_steps"]) / 1000.0 for r in pts])
        ys = np.array([100.0 * int(r["official_wins"]) / int(r["official_episodes"]) for r in pts])
        # Light 3-point rolling median/mean smoothing only for visual clarity? Keep exact raw curve + pass marker!
        ax2.plot(xs, ys, color=col, ls=ls, lw=lw, label=label, alpha=0.92)
        ax2.scatter([xs[-1]], [ys[-1]], color=col, s=34, zorder=5)

    ax2.axhline(70.0, color=CRIMSON, ls=":", lw=1.1, alpha=0.85)
    ax2.text(10, 64.5, "Gate: 35/50 (70%)", fontsize=7.6, color=CRIMSON, fontweight="bold")
    ax2.annotate(
        "270K: 41/50 (82%)\nvs 22/50 (1-step)",
        xy=(270, 82.0), xytext=(322, 90.5),
        fontsize=7.5, fontweight="bold", color=TEAL,
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.0),
    )
    ax2.set_xlim(0, 485)
    ax2.set_ylim(-2, 104)
    ax2.set_xlabel("Online environment steps (thousands)")
    ax2.set_ylabel("Fixed-50 strict win rate > 95% (%)")
    ax2.set_title("(b) Full-Random PushT: FDM Accuracy vs MBPO", loc="left", fontsize=10.1, fontweight="bold", color=INK)
    ax2.grid(True, color=LIGHT_GRID, lw=0.7)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.legend(loc="upper left", fontsize=7.2, frameon=True)

    # Panel (c): 200,229-Transition Offline Replay Provenance
    src_rows = [r for r in abl if r["category"] == "replay_source"]
    src_rows.sort(key=lambda r: int(r["replay_rows"]), reverse=True)
    counts = [int(r["replay_rows"]) for r in src_rows]
    total = sum(counts)
    short_names = {
        "dense": "dense.bin\n(H-JEPA + SAC FIFO)",
        "peak_sac": "peak_sac.bin\n(Pure SAC)",
        "mbpo": "mbpo.bin\n(1-Step / 4-Act MBPO)",
        "mbpo_aux": "mbpo_aux.bin\n(MBPO + 4-Step FDM)",
        "warm": "warm.npy\n(Random Warm-up)",
    }
    src_cols = [BLUE, SLATE, PLUM, TEAL, "#cbd5e1"]
    yc = np.arange(len(src_rows))[::-1]
    ax3.barh(yc, [c / 1000.0 for c in counts], height=0.54, color=src_cols, edgecolor="#475569", lw=0.6)
    for yi, c in zip(yc, counts):
        pct = 100.0 * c / total
        ax3.text(c / 1000.0 + 2.5, yi, f"{c:,} ({pct:.1f}%)",
                 va="center", ha="left", fontsize=8.0, fontweight="bold", color=INK)
    ax3.set_yticks(yc)
    ax3.set_yticklabels([short_names[r["name"]] for r in src_rows], fontsize=8.0, fontweight="bold", color=INK)
    ax3.set_xlim(0, 224)
    ax3.set_xlabel(f"Transitions in thousands ({total:,} total, 0 demos)", fontsize=8.7)
    ax3.set_title("(c) Offline Replay Assembled for Dreamer 4", loc="left", fontsize=10.1, fontweight="bold", color=INK)
    ax3.grid(axis="x", color=LIGHT_GRID, lw=0.7)
    ax3.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    out_path = DOCS / "expert_collection.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
