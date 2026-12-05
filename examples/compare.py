"""Replay matched offline policies side by side using archived evaluation actions."""
import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from standard_env import StandardEnv


def font(size):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def animate(tapes, case, output):
    seed = int(tapes["seeds"][case])
    labels = tapes["labels"].tolist()
    actions = [tapes[f"actions_{case}_{i}"] for i in range(len(labels))]
    expected = [tapes[f"coverage_{case}_{i}"] for i in range(len(labels))]
    worlds = [StandardEnv() for _ in labels]
    obs, coverage = [], []
    peaks = np.zeros(len(labels))
    frames = []
    title, detail = font(17), font(14)
    side, head = 208, 47
    height = ((len(labels) + 1) // 2) * (side + head)
    try:
        for i, env in enumerate(worlds):
            rgb, info = env.reset(seed)
            assert hashlib.sha256(rgb.tobytes()).hexdigest() == tapes["reset_hashes"][case]
            np.testing.assert_allclose(info["coverage"], expected[i][0], atol=1e-7, rtol=0)
            obs.append(rgb)
            coverage.append(info["coverage"])
        end = max(map(len, actions))
        for t in range(end + 1):
            for i, (env, tape) in enumerate(zip(worlds, actions, strict=True)):
                if 0 < t <= len(tape):
                    obs[i], _, won, timeout, info = env.step(tape[t - 1])
                    coverage[i] = info["coverage"]
                    peaks[i] = max(peaks[i], coverage[i])
                    np.testing.assert_allclose(coverage[i], expected[i][t], atol=1e-7, rtol=0)
                    if (won or timeout) != (t == len(tape)):
                        raise ValueError(f"Unexpected episode boundary for {labels[i]} at step {t}")
            if t % 3 and t != end:
                continue
            img = Image.new("RGB", (2 * side, height + 24), "#162431")
            draw = ImageDraw.Draw(img)
            for i, label in enumerate(labels):
                x, y = (i % 2) * side, (i // 2) * (side + head)
                draw.text((x+7, y+2), label, font=title, fill="white")
                if t >= len(actions[i]):
                    status = "goal" if coverage[i] > .95 else "limit"
                    draw.text((x+side-58, y+3), status, font=detail, fill="#addec5")
                peak = f"{100*peaks[i]:.1f}%" if t else "--"
                draw.text((x+7, y+24), f"now {coverage[i]:.1%}   peak {peak}", font=detail, fill="#d4e6ea")
                img.paste(Image.fromarray(obs[i]).resize((side,side), Image.Resampling.BILINEAR), (x,y+head))
            draw.text((7, height + 3), f"Seed {seed}    Step {t} / {end}",
                      font=detail, fill="#d4e6ea")
            frames.append(img)
        frames[0].save(output, save_all=True, append_images=frames[1:], duration=100, loop=0, optimize=True)
        print(f"seed {seed}, {len(frames)} frames: {output}")
    finally:
        for env in worlds:
            env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tapes", type=Path, default=Path(__file__).with_name("paired_actions.npz"))
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with np.load(args.tapes, allow_pickle=False) as tapes:
        for i, seed in enumerate(tapes["seeds"]):
            animate(tapes, i, args.out_dir / f"compare_{int(seed)}.gif")


if __name__ == "__main__":
    main()
