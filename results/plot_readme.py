"""Generate the README hero figure and the training-route figure from archived CSVs."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
DOCS = HERE.parent / "docs"

# Editorial research palette
INK = "#1c1917"
MUTED = "#57534e"
LIGHT_GRID = "#e7e5e4"
CRIMSON = "#dc2626"   # H1
BLUE = "#2563eb"      # H4
TEAL = "#0f766e"      # H8 (10M)
NAVY = "#1e3a8a"      # H8 (25M)
AMBER = "#b45309"     # H16
PLUM = "#7e3af2"      # H32


def load_independent250():
    with (HERE / "independent250.csv").open() as f:
        rows = list(csv.DictReader(f))
    methods = [
        ("bc", "BC"),
        ("cql", "CQL (offline)"),
        ("h1_10m", "PPO H1 (10M)"),
        ("h4_10m", "PPO H4 (10M)"),
        ("h8_10m", "PPO H8 (10M)"),
        ("h16_10m", "PPO H16 (10M)"),
        ("h32_10m", "PPO H32 (10M)"),
        ("h8_25m", "PPO H8 (25M)"),
    ]
    out = []
    n = len(rows)
    for key, label in methods:
        if f"{key}_peak" not in rows[0]:
            continue
        peaks = [float(r[f"{key}_peak"]) for r in rows]
        finals = [float(r[f"{key}_final"]) for r in rows]
        peak = float(np.mean(peaks) * 100.0)
        final = float(np.mean(finals) * 100.0)
        wins90 = sum(1 for p in peaks if p > 0.90)
        out.append((key, label, peak, final, wins90, wins90 / n * 100.0, n))
    return out


def load_fixed50():
    with (HERE / "fixed50.csv").open() as f:
        return list(csv.DictReader(f))


def plot_hero():
    stats = load_independent250()
    fixed = load_fixed50()

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.2,
        "axes.edgecolor": "#a8a29e",
        "axes.linewidth": 0.8,
    })

    fig = plt.figure(figsize=(14.4, 7.8), facecolor="white")
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.08], hspace=0.36, wspace=0.26)

    # --- Top row: 50 Fixed Resets (0 -> 10M) across all 3 metrics ---
    horizon_specs = [
        ("PPO H1",  CRIMSON, "v", 1.7),
        ("PPO H4",  BLUE,    "s", 1.8),
        ("PPO H8",  TEAL,    "o", 2.2),
        ("PPO H16", AMBER,   "^", 2.0),
        ("PPO H32", PLUM,    "D", 1.8),
    ]
    top_panels = [
        (gs[0, 0], "win90_pct",      "(a) Win rate (>90%) · 50 fixed resets",      "Win > 90% (%)",          (0, 104)),
        (gs[0, 1], "mean_peak_pct",  "(b) Mean peak coverage · 50 fixed resets",   "Mean peak coverage (%)", (60, 95)),
        (gs[0, 2], "mean_final_pct", "(c) Mean final coverage · 50 fixed resets",  "Mean final coverage (%)", (46, 92)),
    ]

    for spec, metric, title, ylabel, ylim in top_panels:
        ax = fig.add_subplot(spec)
        bc_row = next(r for r in fixed if r["method"] == "BC")
        cql_row = next((r for r in fixed if r["method"] == "CQL"), None)
        bc_val = float(bc_row[metric]) if bc_row.get(metric) not in (None, "") else None
        cql_val = float(cql_row[metric]) if cql_row and cql_row.get(metric) not in (None, "") else None

        if bc_val is not None:
            ax.axhline(bc_val, color="#a8a29e", ls="--", lw=1.0, label=f"BC ({bc_val:.1f}%)")
        if cql_val is not None:
            ax.axhline(cql_val, color="#78716c", ls=":", lw=1.1, label=f"CQL ({cql_val:.1f}%)")

        for name, col, marker, lw in horizon_specs:
            pts = [(0.0, bc_val)] if bc_val is not None else []
            for r in fixed:
                if r["method"] == name and r.get(metric) not in (None, ""):
                    s_m = int(r["imagined_steps"]) / 1e6
                    if s_m <= 10.0:
                        pts.append((s_m, float(r[metric])))
            pts.sort()
            if pts:
                xs, ys = zip(*pts)
                ax.plot(xs, ys, color=col, marker=marker, lw=lw, ms=4.2, label=name.replace("PPO ", ""), zorder=3)

        ax.set_xlim(-0.35, 10.45)
        ax.set_ylim(*ylim)
        if metric == "win90_pct":
            ax.set_yticks([0, 20, 40, 60, 80])
        ax.set_xlabel("Imagined training steps (millions)", color=INK, fontsize=9.2)
        ax.set_ylabel(ylabel, color=INK, fontsize=9.2)
        ax.set_title(title, loc="left", fontsize=10.1, fontweight="bold", color=INK, pad=8)
        ax.grid(axis="y", color=LIGHT_GRID, lw=0.7, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="lower right" if metric != "win90_pct" else "upper left",
                  fontsize=7.6, ncol=2, frameon=True, facecolor="white", edgecolor=LIGHT_GRID)

    # --- Bottom (d): Independent 250 Win > 90% Bar Chart ---
    ax_win = fig.add_subplot(gs[1, 0])
    y = np.arange(len(stats))
    labels = [s[1] for s in stats]
    colors = {
        "bc": "#a8a29e",
        "cql": "#78716c",
        "h1_10m": CRIMSON,
        "h4_10m": BLUE,
        "h8_10m": TEAL,
        "h16_10m": AMBER,
        "h32_10m": PLUM,
        "h8_25m": NAVY,
    }
    bar_colors = [colors[s[0]] for s in stats]
    bc_win = stats[0][5]
    win_rates = [s[5] for s in stats]
    ax_win.axvline(bc_win, color="#a8a29e", ls="--", lw=1.0, zorder=1)
    bars = ax_win.barh(y, win_rates, height=0.58, color=bar_colors, edgecolor="none", zorder=3)
    ax_win.set_yticks(y)
    ax_win.set_yticklabels(labels, fontsize=8.9, color=INK)
    for tick, stat in zip(ax_win.get_yticklabels(), stats):
        if stat[0] in ("h8_10m", "h16_10m", "h8_25m"):
            tick.set_fontweight("bold")
            tick.set_color(colors[stat[0]])
    ax_win.set_ylim(len(stats) - 0.5, -0.5)
    ax_win.set_xlim(0, 106)
    ax_win.set_xlabel("Win rate · peak > 90% (%)", color=INK, fontsize=9.2)
    ax_win.set_title("(d) Win rate (>90%) · 250 independent resets", loc="left", fontsize=10.1, fontweight="bold", color=INK, pad=8)
    ax_win.grid(axis="x", color=LIGHT_GRID, lw=0.7, zorder=0)
    ax_win.spines[["top", "right"]].set_visible(False)
    for idx, s in enumerate(stats):
        key, _, _, _, wins, wr, n = s
        txt = f"{wr:.1f}% ({wins}/{n})"
        fw = "bold" if key in ("h8_10m", "h16_10m", "h8_25m") else "normal"
        col = colors[key] if fw == "bold" else INK
        ax_win.text(wr + 1.2, idx, txt, va="center", ha="left", fontsize=8.0, fontweight=fw, color=col)

    # --- Bottom (e): Final -> Peak Coverage Dumbbell (250 Independent Resets) ---
    ax_cov = fig.add_subplot(gs[1, 1])
    bc_final, bc_peak = stats[0][3], stats[0][2]
    ax_cov.axvline(bc_final, color="#d6d3d1", ls=":", lw=1.0, zorder=1)
    ax_cov.axvline(bc_peak, color="#a8a29e", ls="--", lw=1.0, zorder=1)
    for idx, s in enumerate(stats):
        key, _, peak, final, _, _, _ = s
        col = colors[key]
        lw = 2.4 if key in ("h8_10m", "h16_10m", "h8_25m") else 1.7
        ax_cov.plot([final, peak], [idx, idx], color=col, lw=lw, zorder=2, alpha=0.88)
        ax_cov.scatter([final], [idx], s=40, facecolor="white", edgecolor=col, lw=1.6, zorder=4)
        ax_cov.scatter([peak], [idx], s=44, facecolor=col, edgecolor=col, lw=1.0, zorder=4)
        fw = "bold" if key in ("h8_10m", "h16_10m", "h8_25m") else "normal"
        ax_cov.text(final - 1.1, idx, f"{final:.1f}", va="center", ha="right", fontsize=7.9, fontweight=fw, color=MUTED)
        ax_cov.text(peak + 1.1, idx, f"{peak:.1f}", va="center", ha="left", fontsize=7.9, fontweight=fw,
                    color=col if fw == "bold" else INK)

    ax_cov.set_yticks(y)
    ax_cov.set_yticklabels([])
    ax_cov.set_ylim(len(stats) - 0.5, -0.5)
    ax_cov.set_xlim(50, 99)
    ax_cov.set_xlabel("Coverage (%)", color=INK, fontsize=9.2)
    ax_cov.set_title("(e) Final → peak coverage (250 resets)", loc="left", fontsize=10.1, fontweight="bold", color=INK, pad=8)
    ax_cov.grid(axis="x", color=LIGHT_GRID, lw=0.7, zorder=0)
    ax_cov.spines[["top", "right"]].set_visible(False)
    ax_cov.scatter([], [], s=36, facecolor="white", edgecolor=MUTED, lw=1.5, label="Mean final")
    ax_cov.scatter([], [], s=40, facecolor=MUTED, edgecolor=MUTED, label="Mean peak")
    ax_cov.legend(loc="lower left", fontsize=7.9, frameon=True, facecolor="white", edgecolor=LIGHT_GRID)

    # --- Bottom (f): Horizon Sweet Spot at Equal 10M Budget (250 Resets across H = 1, 4, 8, 16, 32) ---
    ax_sw = fig.add_subplot(gs[1, 2])
    by_key = {s[0]: s for s in stats}
    h_keys = [("h1_10m", "H=1"), ("h4_10m", "H=4"), ("h8_10m", "H=8"), ("h16_10m", "H=16"), ("h32_10m", "H=32")]
    xh = np.arange(len(h_keys))
    sw_w90 = [by_key[k][5] for k, _ in h_keys]
    sw_pk  = [by_key[k][2] for k, _ in h_keys]
    sw_fn  = [by_key[k][3] for k, _ in h_keys]

    ax_sw.plot(xh, sw_pk,  "-o", color=BLUE,  lw=2.2, ms=5.5, label="Mean peak (%)")
    ax_sw.plot(xh, sw_fn,  "-s", color=PLUM,  lw=2.0, ms=5.0, label="Mean final (%)")
    ax_sw.plot(xh, sw_w90, "-^", color=TEAL,  lw=2.3, ms=5.8, label="Win > 90% (%)")
    ax_sw.axhline(by_key["bc"][5], color="#a8a29e", ls="--", lw=1.0, label=f"BC win>90% ({by_key['bc'][5]:.1f}%)")

    for xi, wy, py, fy in zip(xh, sw_w90, sw_pk, sw_fn):
        if xi == 0:
            ax_sw.text(xi + 0.14, wy + 2.0, f"{wy:.1f}%", ha="left", va="bottom",
                       fontsize=7.8, fontweight="bold", color=TEAL)
        else:
            ax_sw.text(xi, wy - 4.5, f"{wy:.1f}%", ha="center", va="top",
                       fontsize=7.8, fontweight="bold", color=TEAL)
        ax_sw.text(xi, py + 1.8, f"{py:.1f}%", ha="center", va="bottom", fontsize=7.6, color=BLUE)

    ax_sw.axvspan(1.75, 3.25, color="#ccfbf1", alpha=0.35, zorder=0)
    ax_sw.set_xticks(xh)
    ax_sw.set_xticklabels([lbl for _, lbl in h_keys], fontsize=9.0, fontweight="bold", color=INK)
    ax_sw.set_ylim(6, 97)
    ax_sw.set_xlabel("Imagination horizon H (at equal 10M budget)", color=INK, fontsize=9.2)
    ax_sw.set_ylabel("Percentage (%)", color=INK, fontsize=9.2)
    ax_sw.set_title("(f) Horizon trade-off at 10M (250 resets)", loc="left", fontsize=10.1, fontweight="bold", color=INK, pad=8)
    ax_sw.grid(axis="y", color=LIGHT_GRID, lw=0.7, zorder=0)
    ax_sw.spines[["top", "right"]].set_visible(False)
    ax_sw.legend(loc="lower center", fontsize=7.6, ncol=2, frameon=True, facecolor="white", edgecolor=LIGHT_GRID)

    fig.subplots_adjust(left=0.10, right=0.985, top=0.94, bottom=0.08)
    fig.savefig(DOCS / "hero_results.png", dpi=210, facecolor="white")
    plt.close(fig)


def main():
    plot_hero()
    import sys
    sys.path.insert(0, str(HERE))
    import plot_pipeline
    plot_pipeline.main()


if __name__ == "__main__":
    main()
