"""Draw docs/pipeline.png, the five-stage offline training route."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mp
from matplotlib import pyplot as plt

DOCS = Path(__file__).resolve().parent.parent / "docs"

INK, GRAY, LINE = "#222222", "#666666", "#bdbdbd"
FROZEN, FROZEN_EDGE = "#ececec", "#9a9a9a"
Z_FILL, Z_EDGE = "#d6e4f2", "#4c78a8"
A_FILL, A_EDGE = "#fde3c8", "#e07b1a"
C_FILL, C_EDGE = "#d9eed6", "#4f9a46"
CHIP = "#f4f6f8"

plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})


def rbox(ax, x, y, w, h, fc="white", ec=INK, lw=1.0, r=0.05, z=2):
    ax.add_patch(mp.FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                   fc=fc, ec=ec, lw=lw, zorder=z))


def sq(ax, x, y, s, fc, ec):
    ax.add_patch(mp.Rectangle((x, y), s, s, fc=fc, ec=ec, lw=0.7, zorder=3))


def grid(ax, x, y, n, s):
    for i in range(n):
        for j in range(n):
            sq(ax, x + j * s, y + i * s, s, Z_FILL, Z_EDGE)


def arr(ax, p, q, color=INK, lw=0.9, head=0.24, rad=0.0, ls="-"):
    ax.annotate("", xy=q, xytext=p, zorder=4, arrowprops=dict(
        arrowstyle=f"-|>,head_length={head},head_width={head * 0.55}", color=color, lw=lw, ls=ls,
        connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


def t(ax, x, y, s, size=8, color=INK, ha="center", va="center", **kw):
    ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, zorder=6, **kw)


def thumbnail(ax, x, y, s):
    try:
        from PIL import Image
        with Image.open(DOCS / "rollout.gif") as im:
            im.seek(0)
            rgb = im.convert("RGB")
            rgb = rgb.crop((0, 25, rgb.width, rgb.height))
        ax.imshow(rgb, extent=(x, x + s, y, y + s), zorder=3)
    except Exception:
        ax.add_patch(mp.Rectangle((x, y), s, s, fc="#f3f3f3", zorder=3))
    ax.add_patch(mp.Rectangle((x, y), s, s, fc="none", ec=INK, lw=0.7, zorder=4))


W, H, GAP, X0, Y0 = 2.32, 2.55, 0.30, 0.12, 0.88


def card(ax, i, title, lines, output):
    x = X0 + i * (W + GAP)
    rbox(ax, x, Y0, W, H, fc="white", ec=LINE, lw=1.0, r=0.08, z=1)
    ax.add_patch(mp.Circle((x + 0.24, Y0 + H - 0.26), 0.13, fc=INK, ec=INK, zorder=5))
    t(ax, x + 0.24, Y0 + H - 0.262, str(i + 1), 8, "white", weight="bold")
    t(ax, x + 0.46, Y0 + H - 0.26, title, 9.3, ha="left", weight="bold")
    for k, line in enumerate(lines):
        t(ax, x + W / 2, Y0 + 0.50 - k * 0.22, line, 7.6, GRAY)
    ax.plot([x + W / 2, x + W / 2], [Y0, 0.62], color=LINE, lw=0.9, zorder=1)
    rbox(ax, x + 0.18, 0.30, W - 0.36, 0.32, fc=CHIP, ec=LINE, lw=0.8, r=0.06)
    t(ax, x + W / 2, 0.46, output, 7.8)
    if i < 4:
        arr(ax, (x + W + 0.04, Y0 + H / 2 + 0.15), (x + W + GAP - 0.04, Y0 + H / 2 + 0.15), lw=1.2, head=0.3)
    return x


def frozen_tag(ax, x, y):
    rbox(ax, x, y, 0.42, 0.17, fc=FROZEN, ec=FROZEN_EDGE, lw=0.7, r=0.04, z=5)
    t(ax, x + 0.21, y + 0.085, "frozen", 6.3, GRAY)


def main():
    fig, ax = plt.subplots(figsize=(13.0, 3.55))
    ax.set_xlim(0, 13.0)
    ax.set_ylim(0, 3.55)
    ax.set_aspect("equal")
    ax.axis("off")
    vy = 2.25   # visual centre line

    # 1. Offline data
    x = card(ax, 0, "Offline latents",
             ["archived episodes, no new simulator data", "8 RGB orientations for augmentation"],
             r"latents $z \in \mathbb{R}^{16\times28\times28}$")
    thumbnail(ax, x + 0.18, vy - 0.40, 0.80)
    ax.add_patch(mp.Polygon([(x + 1.10, vy - 0.32), (x + 1.10, vy + 0.32), (x + 1.40, vy + 0.18), (x + 1.40, vy - 0.18)],
                            closed=True, fc=FROZEN, ec=FROZEN_EDGE, lw=0.9, zorder=3))
    t(ax, x + 1.25, vy - 0.47, "Wan2.1 VAE", 6.8, GRAY)
    arr(ax, (x + 1.00, vy), (x + 1.08, vy), head=0.18)
    arr(ax, (x + 1.42, vy), (x + 1.58, vy), head=0.18)
    grid(ax, x + 1.62, vy - 0.22, 4, 0.11)

    # 2. Flow-matching teacher: clean z_t gives action-free K/V; a_t only conditions the noisy target
    x = card(ax, 1, "Flow-matching teacher",
             [r"$a_t$ conditions only the noisy $z_{t+1}$", r"clean $z_t$ tokens never see $a_t$"],
             "multi-step teacher")
    s = 0.08
    ty, by = vy + 0.22, vy - 0.38          # target row, context row
    for gy, fc in ((ty - 0.12, "#eef3f8"), (by - 0.12, Z_FILL)):
        for i in range(3):
            for j in range(3):
                ax.add_patch(mp.Rectangle((x + 0.16 + j * s, gy + i * s), s, s, fc=fc, ec=Z_EDGE, lw=0.7,
                                          hatch="...." if fc == "#eef3f8" else None, zorder=3))
    t(ax, x + 0.28, ty + 0.23, r"noisy $z^{\tau}_{t+1}$", 7.2, ha="center")
    t(ax, x + 0.28, by - 0.24, r"clean $z_t$", 7.2)
    rbox(ax, x + 0.58, ty - 0.18, 0.86, 0.36, ec=INK, lw=1.0)
    t(ax, x + 1.01, ty, "DiT", 8.5)
    rbox(ax, x + 0.58, by - 0.18, 0.86, 0.36, ec=INK, lw=1.0)
    t(ax, x + 1.01, by, "DiT (shared)", 7.6)
    arr(ax, (x + 0.42, ty), (x + 0.56, ty), head=0.16)
    arr(ax, (x + 0.42, by), (x + 0.56, by), head=0.16)
    arr(ax, (x + 1.01, by + 0.19), (x + 1.01, ty - 0.20), lw=0.9, head=0.16, ls=(0, (2.5, 1.5)), color=Z_EDGE)
    t(ax, x + 1.07, (ty + by) / 2, "K/V", 6.8, Z_EDGE, ha="left")
    sq(ax, x + 1.56, ty + 0.30, 0.14, A_FILL, A_EDGE)
    t(ax, x + 1.76, ty + 0.37, r"$a_t$", 8, ha="left")
    arr(ax, (x + 1.55, ty + 0.37), (x + 1.30, ty + 0.20), head=0.15, rad=0.25, color=A_EDGE)
    arr(ax, (x + 1.46, ty), (x + 1.64, ty), head=0.16)
    t(ax, x + 1.68, ty, r"$v_\theta$", 8.5, ha="left")
    t(ax, x + 1.68, by, "no action", 6.6, GRAY, ha="left", style="italic")

    # 3. Agent CLS fine-tuning: CLS reads only the action-free z_t K/V
    x = card(ax, 2, "Agent CLS fine-tuning",
             [r"CLS reads the action-free $z_t$ K/V", "joint FM, BC and coverage losses"],
             r"BC prior $\pi_{\mathrm{BC}}$, coverage $\hat c$")
    rbox(ax, x + 0.18, vy - 0.02, 1.12, 0.40, ec=INK, lw=1.0)
    t(ax, x + 0.74, vy + 0.18, r"$z_t$ pass (no $a_t$)", 7.2)
    for k in range(4):
        sq(ax, x + 0.24 + k * 0.17, vy - 0.42, 0.13, Z_FILL, Z_EDGE)
        arr(ax, (x + 0.305 + k * 0.17, vy - 0.28), (x + 0.305 + k * 0.17, vy - 0.04), lw=0.6, head=0.14)
    t(ax, x + 0.555, vy - 0.55, r"$z_t$", 7.4)
    sq(ax, x + 1.07, vy - 0.42, 0.13, C_FILL, C_EDGE)
    arr(ax, (x + 1.135, vy - 0.28), (x + 1.135, vy - 0.04), lw=0.6, head=0.14)
    t(ax, x + 1.135, vy - 0.55, "CLS", 6.6, GRAY)
    rbox(ax, x + 1.56, vy + 0.10, 0.58, 0.30, ec=INK, lw=0.9)
    t(ax, x + 1.85, vy + 0.25, r"$\pi_{\mathrm{BC}}$", 8.5)
    rbox(ax, x + 1.56, vy - 0.34, 0.58, 0.30, ec=INK, lw=0.9)
    t(ax, x + 1.85, vy - 0.19, r"$\hat c$", 8.5)
    arr(ax, (x + 1.32, vy + 0.18), (x + 1.54, vy + 0.25), head=0.16)
    arr(ax, (x + 1.32, vy + 0.10), (x + 1.54, vy - 0.17), head=0.16)

    # 4. Two-timescale DMD2 distillation
    x = card(ax, 3, "DMD2 1-step distillation",
             ["5:1 two-timescale score matching", r"in latent $x_0$ space  ·  EMA student"],
             "1-step world model")
    xs = [x + 0.30 + k * 0.24 for k in range(8)]
    ax.plot(xs, [vy + 0.25] * 8, color=GRAY, lw=0.9, zorder=3)
    for xx in xs:
        ax.add_patch(mp.Circle((xx, vy + 0.25), 0.045, fc="white", ec=GRAY, lw=0.9, zorder=4))
    t(ax, x + 0.30, vy + 0.48, "teacher · 8 steps", 7, GRAY, ha="left")
    frozen_tag(ax, x + 1.66, vy + 0.40)
    arr(ax, (x + 0.30, vy - 0.22), (x + 1.98, vy - 0.22), lw=1.4, head=0.26)
    ax.add_patch(mp.Circle((x + 0.30, vy - 0.22), 0.045, fc=INK, ec=INK, zorder=4))
    t(ax, x + 0.30, vy - 0.42, "student · 1 step", 7, INK, ha="left")

    # 5. Imagination PPO
    x = card(ax, 4, "Imagination PPO",
             [r"$\mathrm{GAE}(\gamma,\lambda)$  ·  bootstrap $V_\phi(s_H)$", r"KL to $\pi_{\mathrm{BC}}$  ·  short horizon $H=8$"],
             r"policy $\pi_\theta$ $\rightarrow$ 250 real resets")
    s = 0.08
    gx = [x + 0.20, x + 0.92, x + 1.64]
    for k, g in enumerate(gx):
        grid(ax, g, vy - 0.34, 3, s)
        rbox(ax, g - 0.04, vy + 0.10, 0.32, 0.24, ec=INK, lw=0.9)
        t(ax, g + 0.12, vy + 0.22, r"$\pi_\theta$", 7.6)
        arr(ax, (g + 0.12, vy - 0.09), (g + 0.12, vy + 0.08), lw=0.6, head=0.13)
        if k < 2:
            wx = g + 0.32
            rbox(ax, wx, vy - 0.31, 0.24, 0.18, fc=FROZEN, ec=FROZEN_EDGE, lw=0.8, r=0.03)
            arr(ax, (g + 0.25, vy - 0.22), (wx - 0.01, vy - 0.22), lw=0.7, head=0.13)
            arr(ax, (wx + 0.25, vy - 0.22), (gx[k + 1] - 0.02, vy - 0.22), lw=0.7, head=0.13)
            arr(ax, (g + 0.30, vy + 0.22), (wx + 0.12, vy - 0.12), lw=0.6, head=0.13, rad=-0.3, color=A_EDGE)
    t(ax, x + 2.02, vy - 0.22, r"$+V_H$", 7.8, C_EDGE, weight="bold")
    t(ax, x + 1.15, vy - 0.52, "frozen model · H = 1, 4, 8, 16, 32", 6.8, GRAY)

    fig.subplots_adjust(left=0.003, right=0.997, top=0.995, bottom=0.005)
    fig.savefig(DOCS / "pipeline.png", dpi=220, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
