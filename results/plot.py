"""Plot the fixed-50 development panel. Each point is one policy checkpoint."""
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager, ticker
import numpy as np


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=here.parent/"docs/training_curve.png")
    parser.add_argument("--chinese-font", type=Path, help="Optional Chinese font for a localized figure")
    args = parser.parse_args()
    zh = args.chinese_font is not None
    if zh:
        font_manager.fontManager.addfont(str(args.chinese_font))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(args.chinese_font)).get_name()
    with (here/"training_curve.csv").open() as f:
        rows = list(csv.DictReader(f))
    x = np.array([int(r["imagined_steps"])/1e6 for r in rows])
    t = np.array([float(r["training_minutes"]) for r in rows])
    plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False})
    fig,axes = plt.subplots(2,1,figsize=(7.6,5.4),sharex=True)
    fig.subplots_adjust(left=.1,right=.95,top=.83,bottom=.12,hspace=.34)
    title = "真实评估 · 固定 50 局" if zh else "Real environment evaluation · 50 paired resets"
    fig.suptitle(title,x=.10,y=.98,ha="left",fontsize=15,fontweight="bold")
    top = axes[0].secondary_xaxis("top",functions=(lambda z:np.interp(z,x,t), lambda z:np.interp(z,t,x)))
    top.set_xticks(np.arange(0,t[-1]+1,60))
    top.set_xlabel("实测训练时间 (min)" if zh else "Training time (min)",fontsize=10)
    top.tick_params(labelsize=9,length=2)
    for ax,key,color,en,cn,marks in (
        (axes[0],"mean_peak_pct","#126657","Mean peak coverage","平均最高覆盖率",[(25,7),(31,7)]),
        (axes[1],"mean_final_pct","#395e9b","Mean final coverage","平均最终覆盖率",[(5,-15),(20,7),(25,7),(31,7)])):
        y=np.array([float(r[key]) for r in rows])
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#e1e5e6",lw=.7)
        ax.axhline(y[0],color="#68777a",lw=1,ls="--")
        ax.plot(x,y,color=color,lw=1.8,marker="o",ms=3)
        for m,offset in marks:
            if m not in x:continue
            v=y[x==m][0]
            ax.scatter(m,v,s=28,color=color,zorder=4)
            label=(f"{m}M · " if m in (25,31) else "")+f"{v:.2f}%"
            ax.annotate(label,(m,v),xytext=(0,offset),textcoords="offset points",ha="center",
                        color=color,fontsize=8.5,bbox=dict(facecolor="white",edgecolor="none",alpha=.9,pad=.3))
        ax.set_ylabel((cn if zh else en)+" (%)")
        ax.plot([],[],ls="--",lw=1,color="#68777a",label=f"BC  {y[0]:.2f}%")
        ax.legend(loc="lower right",fontsize=9,frameon=False)
        ax.set_ylim(min(y)-7,max(y)+5);ax.yaxis.set_major_locator(ticker.MaxNLocator(5,integer=True))
        ax.spines["left"].set_color("#a7b2b3");ax.spines["bottom"].set_color("#a7b2b3")
    axes[-1].set(xlabel="想象训练步数 (M)" if zh else "Imagined training steps (millions)",xlim=(-.4,x[-1]+.5))
    fig.savefig(args.out,dpi=165,facecolor="white");plt.close(fig)


if __name__=="__main__":
    main()
