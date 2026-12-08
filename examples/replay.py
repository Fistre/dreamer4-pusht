"""Replay the archived actions for one official evaluation episode and check every coverage."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from standard_env import StandardEnv


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--tape", type=Path, default=Path(__file__).with_name("ppo_h8_25m_seed42600005.npz"))
    ap.add_argument("--gif", type=Path, help="Write an animation, sampling every third environment step")
    args=ap.parse_args()
    with np.load(args.tape) as archive:
        actions, expected, seed = archive["actions"], archive["coverage"], int(archive["seed"])
    if args.gif:
        from PIL import Image, ImageDraw
    frames=[]
    def capture(rgb, step, cov):
        if args.gif and (step%3==0 or step==len(actions)):
            canvas=Image.new("RGB",(rgb.shape[1],rgb.shape[0]+25),"#102a35")
            canvas.paste(Image.fromarray(rgb),(0,25))
            ImageDraw.Draw(canvas).text((8,6),f"PPO H8 (25M)  |  step {step:3d}  |  {100*cov:.1f}%",fill="white")
            frames.append(canvas)
    env=StandardEnv()
    try:
        rgb,info=env.reset(seed)
        coverage=[info["coverage"]]
        capture(rgb,0,coverage[-1])
        for i, action in enumerate(actions,1):
            rgb,_,won,timed_out,info=env.step(action)
            coverage.append(info["coverage"])
            capture(rgb,i,coverage[-1])
            if (won or timed_out) != (i==len(actions)):
                raise RuntimeError(f"Unexpected episode boundary at step {i}")
        np.testing.assert_allclose(coverage,expected,atol=1e-7,rtol=0)
        print(f"seed={seed} steps={len(actions)} final={coverage[-1]:.4%} success={won}")
        if args.gif:
            args.gif.parent.mkdir(parents=True,exist_ok=True)
            frames[0].save(args.gif,save_all=True,append_images=frames[1:],duration=100,loop=0)
    finally:
        env.close()

if __name__=="__main__":
    main()
