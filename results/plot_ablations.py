"""Plot value-bootstrapping ablations, fixed-50 horizon curves, and imagined returns."""
import csv
import math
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

STYLES = {
    "PPO H1": ("#dc2626", "v"),
    "PPO H4": ("#2563eb", "s"),
    "PPO H8": ("#0f766e", "o"),
    "PPO H16": ("#b45309", "^"),
    "PPO H32": ("#7e3af2", "D"),
    "PPO H4 (no bootstrap)": ("#93c5fd", "s"),
    "PPO H8 (no bootstrap)": ("#5eead4", "o"),
    "PPO H16 (no bootstrap)": ("#fdba74", "^"),
    "PPO H32 (no bootstrap)": ("#d8b4fe", "D"),
    "PPO H8 + value EMA (no bootstrap)": ("#087d70", "s"),
    "PPO H8 + value warmup (no bootstrap)": ("#b45512", "^"),
    "PMPO H8 (no bootstrap)": ("#855493", "D"),
}
BOOT_HORIZONS = ("PPO H1", "PPO H4", "PPO H8", "PPO H16", "PPO H32")
MC_ACTORS = (
    "PPO H8 (no bootstrap)",
    "PPO H8 + value EMA (no bootstrap)",
    "PPO H8 + value warmup (no bootstrap)",
    "PMPO H8 (no bootstrap)",
)


def read(name):
    with (HERE / name).open() as f:
        return list(csv.DictReader(f))


def plot_series(ax, rows, names, metric, interval, limit, baseline=None):
    for name in names:
        points = {
            int(row["imagined_steps"]): float(row[metric])
            for row in rows
            if row["method"] == name and row.get(metric) not in (None, "") and int(row["imagined_steps"]) <= limit * 1_000_000
        }
        if baseline is not None and points:
            points[0] = baseline
        if not points:
            continue
        steps = range(min(points), max(points) + 1, interval)
        color, marker = STYLES[name]
        short = name.replace(" (no bootstrap)", " (MC)").replace("PPO ", "")
        ax.plot([s / 1_000_000 for s in steps], [points.get(s, math.nan) for s in steps],
                color=color, marker=marker if baseline is not None else None,
                lw=1.8, ms=3.8, label=short)
    ax.set_xlim(-0.25, limit + 0.35)
    ax.set_xlabel("Effective imagined steps (millions)")
    ax.spines[["right", "top"]].set_visible(False)
    ax.grid(axis="y", alpha=0.22)
    ax.legend(loc="best", fontsize=7.8, ncol=2, frameon=True)


def plot_bootstrap_ablation(real_fixed, ind_rows):
    """Dedicated comparison: Window-Boundary Value Bootstrapping + GAE vs No-Bootstrap MC."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.2,
        "axes.edgecolor": "#a8a29e",
        "axes.linewidth": 0.8,
    })

    def ind_stat(prefix):
        peaks = [float(r[f"{prefix}_peak"]) for r in ind_rows]
        finals = [float(r[f"{prefix}_final"]) for r in ind_rows]
        w90 = sum(1 for p in peaks if p > 0.90)
        return w90, w90 / len(peaks) * 100.0, float(np.mean(peaks) * 100.0), float(np.mean(finals) * 100.0)

    bc_s = ind_stat("bc")
    horizons = [
        ("H=4",  "h4_10m",  "h4_18m"),
        ("H=8",  "h8_10m",  "h8_18m"),
        ("H=16", "h16_10m", "h16_18m"),
        ("H=32", "h32_10m", "h32_18m"),
    ]
    boot_stats = [ind_stat(b) for _, b, _ in horizons]
    mc_stats   = [ind_stat(m) for _, _, m in horizons]

    fig, (ax_w, ax_c, ax_t) = plt.subplots(1, 3, figsize=(14.2, 4.45), facecolor="white")

    # (a) Independent-250 Win > 90% by Horizon: Boot+GAE (10M) vs No-Bootstrap MC (18M)
    x = np.arange(len(horizons))
    w = 0.38
    mc_w90 = [s[1] for s in mc_stats]
    bt_w90 = [s[1] for s in boot_stats]
    ax_w.axhline(bc_s[1], color="#a8a29e", ls="--", lw=1.0, label=f"BC ({bc_s[1]:.1f}%)")
    ax_w.bar(x - w / 2, mc_w90, width=w, color="#cbd5e1", edgecolor="#64748b", lw=0.9, label="Without bootstrap · MC (18M)")
    ax_w.bar(x + w / 2, bt_w90, width=w, color="#0f766e", edgecolor="#115e59", lw=0.9, label="With bootstrap + GAE (10M)")
    for i in range(len(horizons)):
        diff = bt_w90[i] - mc_w90[i]
        mc_y = mc_w90[i] + (1.2 if i < 3 else 0.8)
        bt_y = bt_w90[i] + (1.4 if i < 3 else 5.8)
        ax_w.text(x[i] - w / 2 - (0.04 if i == 3 else 0.0), mc_y, f"{mc_w90[i]:.1f}%\n({mc_stats[i][0]}/250)",
                  ha="center", va="bottom", fontsize=7.1, color="#475569")
        ax_w.text(x[i] + w / 2 + (0.04 if i == 3 else 0.0), bt_y, f"{bt_w90[i]:.1f}%\n(+{diff:.1f} pp)",
                  ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#0f766e")
    ax_w.set_xticks(x)
    ax_w.set_xticklabels([h[0] for h in horizons], fontsize=9.5, fontweight="bold", color=INK)
    ax_w.set_ylim(0, 99)
    ax_w.set_yticks([0, 20, 40, 60, 80])
    ax_w.set_ylabel("Win rate · peak > 90% (%)", color=INK)
    ax_w.set_xlabel("Imagination horizon H", color=INK)
    ax_w.set_title("(a) 250-reset win rate (>90%)", loc="left", fontsize=10.2, fontweight="bold", color=INK, pad=8)
    ax_w.grid(axis="y", color=LIGHT_GRID, lw=0.7, zorder=0)
    ax_w.spines[["top", "right"]].set_visible(False)
    ax_w.legend(loc="upper left", fontsize=7.7, frameon=True, facecolor="white", edgecolor=LIGHT_GRID)

    # (b) Independent-250 Mean Peak & Final Coverage by Horizon
    mc_pk = [s[2] for s in mc_stats]
    bt_pk = [s[2] for s in boot_stats]
    mc_fn = [s[3] for s in mc_stats]
    bt_fn = [s[3] for s in boot_stats]
    ax_c.plot(x, bt_pk, "-o", color="#0f766e", lw=2.2, ms=5.5, label="Bootstrap+GAE peak (10M)")
    ax_c.plot(x, mc_pk, "--o", color="#64748b", lw=1.7, ms=4.8, label="No-bootstrap MC peak (18M)")
    ax_c.plot(x, bt_fn, "-s", color="#2563eb", lw=2.1, ms=5.2, label="Bootstrap+GAE final (10M)")
    ax_c.plot(x, mc_fn, "--s", color="#94a3b8", lw=1.7, ms=4.8, label="No-bootstrap MC final (18M)")
    for i in range(len(horizons)):
        ax_c.text(x[i], bt_pk[i] + 1.1, f"{bt_pk[i]:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#0f766e")
        ax_c.text(x[i], mc_fn[i] - 1.5, f"{mc_fn[i]:.1f}%", ha="center", va="top", fontsize=7.4, color="#64748b")
    ax_c.set_xticks(x)
    ax_c.set_xticklabels([h[0] for h in horizons], fontsize=9.5, fontweight="bold", color=INK)
    ax_c.set_ylim(45, 95)
    ax_c.set_ylabel("Coverage (%)", color=INK)
    ax_c.set_xlabel("Imagination horizon H", color=INK)
    ax_c.set_title("(b) 250-reset peak & final coverage", loc="left", fontsize=10.2, fontweight="bold", color=INK, pad=8)
    ax_c.grid(axis="y", color=LIGHT_GRID, lw=0.7, zorder=0)
    ax_c.spines[["top", "right"]].set_visible(False)
    ax_c.legend(loc="lower right", fontsize=7.5, frameon=True, facecolor="white", edgecolor=LIGHT_GRID)

    # (c) Fixed-50 Mean Final Coverage Learning Curves (0 -> 10M): Solid Boot+GAE vs Dashed MC
    bc_fn50 = float(next(r["mean_final_pct"] for r in real_fixed if r["method"] == "BC"))
    ax_t.axhline(bc_fn50, color="#a8a29e", ls=":", lw=1.0, label=f"BC ({bc_fn50:.1f}%)")
    curve_pairs = [
        ("PPO H4",  "PPO H4 (no bootstrap)",  "#2563eb", "H4"),
        ("PPO H8",  "PPO H8 (no bootstrap)",  "#0f766e", "H8"),
        ("PPO H16", "PPO H16 (no bootstrap)", "#b45309", "H16"),
    ]
    for boot_m, mc_m, col, tag in curve_pairs:
        for mname, ls, lw, alpha, suf in ((boot_m, "-", 2.1, 1.0, "Boot+GAE"), (mc_m, "--", 1.5, 0.65, "No-boot MC")):
            pts = [(0.0, bc_fn50)]
            for r in real_fixed:
                if r["method"] == mname:
                    s_m = int(r["imagined_steps"]) / 1e6
                    if s_m <= 10.0:
                        pts.append((s_m, float(r["mean_final_pct"])))
            pts.sort()
            xs, ys = zip(*pts)
            ax_t.plot(xs, ys, ls=ls, color=col, lw=lw, alpha=alpha,
                      marker="o" if ls == "-" else None, ms=3.5, label=f"{tag} · {suf}")
    ax_t.set_xlim(-0.3, 10.4)
    ax_t.set_ylim(18, 93)
    ax_t.set_xlabel("Imagined training steps (millions)", color=INK)
    ax_t.set_ylabel("Mean final coverage (%)", color=INK)
    ax_t.set_title("(c) 50-reset final coverage (0–10M)", loc="left", fontsize=10.2, fontweight="bold", color=INK, pad=8)
    ax_t.grid(axis="y", color=LIGHT_GRID, lw=0.7, zorder=0)
    ax_t.spines[["top", "right"]].set_visible(False)
    ax_t.legend(loc="lower right", fontsize=7.3, ncol=2, frameon=True, facecolor="white", edgecolor=LIGHT_GRID)

    fig.subplots_adjust(left=0.055, right=0.988, top=0.88, bottom=0.14, wspace=0.25)
    fig.savefig(DOCS / "bootstrap_ablation.png", dpi=200, facecolor="white")
    plt.close(fig)


def main():
    real = read("fixed50.csv")
    ind = read("independent250.csv")
    imagined = read("imagined_reward.csv")

    # 1. Dedicated Bootstrap + GAE vs No-Bootstrap MC figure
    plot_bootstrap_ablation(real, ind)

    # 2. Peak & Final fixed50 diagnostic panels
    for metric, title, filename in (("mean_peak_pct", "Mean peak coverage", "peak_fixed50.png"),
                                    ("mean_final_pct", "Mean final coverage", "final_fixed50.png")):
        fig, axes = plt.subplots(2, 1, figsize=(7.6, 6.8), layout="constrained", sharey=True)
        bc = float(next(row[metric] for row in real if row["method"] == "BC"))
        cql = next((float(row[metric]) for row in real if row["method"] == "CQL"), None)
        for ax, names, limit, caption in zip(
            axes,
            (BOOT_HORIZONS, MC_ACTORS),
            (10, 30),
            ("With value bootstrap + GAE across H ∈ {1, 4, 8, 16, 32}", "Archived no-bootstrap MC & PMPO variants at H8"),
        ):
            ax.axhline(bc, color="0.45", ls="--", lw=1, label=f"BC ({bc:.1f}%)")
            if cql is not None:
                ax.axhline(cql, color="0.5", ls=":", lw=1, label=f"CQL ({cql:.1f}%)")
            plot_series(ax, real, names, metric, 1_000_000, limit, bc)
            ax.set(title=caption, ylabel="Coverage (%)")
        fig.suptitle(f"{title} on 50 fixed simulator resets", fontsize=14)
        fig.savefig(DOCS / filename, dpi=160)
        plt.close(fig)

    # 3. 3-metric Horizon curve on fixed50 (0 -> 10M)
    fig, axes = plt.subplots(3, 1, figsize=(7.4, 8.2), sharex=True, layout="constrained")
    for ax, metric, title in zip(
        axes,
        ("win90_pct", "mean_peak_pct", "mean_final_pct"),
        ("Win > 90%", "Mean peak coverage", "Mean final coverage"),
    ):
        bc_row = next(row for row in real if row["method"] == "BC")
        bc = float(bc_row[metric]) if bc_row.get(metric) not in (None, "") else None
        if bc is not None:
            ax.axhline(bc, color="0.5", ls=":", lw=1, label="BC")
        plot_series(ax, real, BOOT_HORIZONS, metric, 1_000_000, 10, bc)
        ax.set_ylabel(title + " (%)")
    fig.suptitle("Bootstrap + GAE imagination horizons on 50 fixed resets (0–10M)", fontsize=14)
    fig.savefig(DOCS / "horizon_fixed50.png", dpi=160)
    plt.close(fig)

    # 4. H8 0 -> 25M full training curve
    fig, ax = plt.subplots(figsize=(7.4, 4.2), layout="constrained")
    h8_rows = sorted([r for r in real if r["method"] == "PPO H8"], key=lambda r: int(r["imagined_steps"]))
    bc_row = next(r for r in real if r["method"] == "BC")
    xs = [0.0] + [int(r["imagined_steps"]) / 1e6 for r in h8_rows]
    ax.plot(xs, [float(bc_row["mean_peak_pct"])] + [float(r["mean_peak_pct"]) for r in h8_rows],
            "-o", color="#2563eb", lw=1.9, ms=4, label="Mean peak (%)")
    ax.plot(xs, [float(bc_row["mean_final_pct"])] + [float(r["mean_final_pct"]) for r in h8_rows],
            "-s", color="#7e3af2", lw=1.8, ms=3.8, label="Mean final (%)")
    ax.plot(xs, [float(bc_row["win90_pct"])] + [float(r["win90_pct"]) for r in h8_rows],
            "-^", color="#0f766e", lw=2.0, ms=4.2, label="Win > 90% (%)")
    ax.set_xlim(-0.5, 25.6)
    ax.set_xlabel("Imagined training steps (millions)")
    ax.set_ylabel("Percentage (%)")
    ax.set_title("PPO H8 + Bootstrap + GAE across 0–25M steps (50 fixed resets)", fontsize=12, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower right", frameon=True)
    fig.savefig(DOCS / "training_curve.png", dpi=160)
    plt.close(fig)

    # 5. Imagined validation returns across H = 1, 4, 8, 16, 32
    fig, axes = plt.subplots(5, 1, figsize=(7.4, 11.5), layout="constrained")
    for ax, name, limit, caption in zip(
        axes,
        BOOT_HORIZONS,
        (10, 10, 25, 12, 10),
        ("H1 (1-step TD)", "H4", "H8", "H16", "H32"),
    ):
        plot_series(ax, imagined, (name,), "mean_record_gain_pp", 50_000, limit)
        ax.set(title=f"{caption} imagination window", ylabel="Record gain (pp)")
    fig.suptitle("Predicted coverage record gain on 1,024 fixed starts", fontsize=14)
    fig.savefig(DOCS / "imagined_reward.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
