"""Compare qualifying segments with maxima over each window in the per-update CNN data."""
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
mpl.rcParams.update({'pdf.fonttype':42, 'ps.fonttype':42, 'font.family':'DejaVu Sans'})
def vector(fig,name):
    fig.savefig(target/(name+".pdf"),metadata={"CreationDate":None,"ModDate":None})

import numpy as np
from metrics import OUT, rows

ink, teal, rust, grey = "#17364B", "#00716D", "#AB4525", "#526571"
mpl.rcParams.update({"font.size":9.5, "text.color":ink, "axes.labelcolor":ink,
                     "xtick.color":grey, "ytick.color":grey, "axes.spines.top":False,
                     "axes.spines.right":False, "axes.edgecolor":"#97AEB8",
                     "axes.linewidth":.7})
w = [r for r in rows(OUT/"per_update.csv") if r["plane"]=="PC12" and int(r["eligible"])]
example, = [r for r in w if r["seed"]=="171304" and r["epoch"]=="67"]
pairs = [r for r in rows(OUT/"update_pairs.csv") if r["seed"]=="171304"
         and r["epoch"]=="67" and r["plane"]=="PC12"]
assert len(w)==175 and len(pairs)==2
fig, (a,b) = plt.subplots(1,2,figsize=(7.35,3.12),gridspec_kw={"width_ratios":[1,1.06]})
fig.subplots_adjust(left=.093, right=.966, bottom=.20, top=.835, wspace=.49)
for ax in (a,b):
    ax.set_axisbelow(True)
    ax.tick_params(length=2.5, pad=3)
a.set_title("A    All 175 windows with a bar", fontsize=10, loc="left", weight="bold", pad=10)
a.set(xlim=(-1,36), ylim=(-3,67), xticks=[0,10,20,30], yticks=[0,20,40,60],
      xlabel="PC1–PC2 bound (%)", ylabel="Maximum drawdown in weight space over Q (%)")
a.yaxis.label.set_fontsize(8.4)
a.grid(axis="y", color="#dbe3e5", lw=.6)
a.fill_between([0,36], [0,36], 0, color="#f8e8e1", linewidth=0)
a.plot([0,36],[0,36],color=grey,ls="--",lw=.9)
for kind, marker, c, size in [(0,"o",teal,13),(1,"^",rust,27),(2,"s",ink,32)]:
    v = [r for r in w if int(r["all_below"])+int(r["missed_both"])==kind]
    assert len(v) == [161,11,3][kind]
    a.scatter([float(r["B_pct"]) for r in v], [float(r["full_on_best_pct"]) for r in v],
              s=size,marker=marker,color=c,alpha=.79 if not kind else 1,
              edgecolors="white",linewidths=.35,zorder=4)

b.set_title("B    Seed 171304, epoch 67", fontsize=10, loc="left", weight="bold", pad=10)
b.set(xlim=(0,74),ylim=(-.56,2.84), xticks=[0,20,40,60],
      yticks=[2,1,0], yticklabels=["Window\nmaxima",*[r["start"]+"–"+r["end"] for r in pairs]],
      xlabel="Drawdown (%)")
b.spines["left"].set_visible(False)
b.tick_params(axis="y",length=0,pad=7)
b.grid(axis="x",color="#dbe3e5",lw=.6)
cut = float(example["B_pct"])
b.axvline(cut, color=ink, linestyle=(0,(3,2)),linewidth=1.1, ymax=.87)
b.text(cut, 2.51, f"{cut:.2f}% bound", fontsize=9, color=ink, ha="center")
for j,(c,marker,label,key,other) in enumerate([(rust,"o","PC1–PC2","projected_best_pct","projected_pct"),
                                                (teal,"s","Weight space","full_best_pct","full_pct")]):
    vals=[float(example[key]),*[float(r[other]) for r in pairs]]
    for off,val in enumerate(vals):
        y=2-off+(.14,-.14)[j]
        b.hlines(y,0,val,linewidth=1.7,color=c,alpha=.68)
        b.plot(val,y,marker=marker,color=c,ms=4.7,clip_on=False,label=label if off==0 else None)
        b.text(val+2.1,y,f"{val:.2f}",va="center",ha="left",fontsize=8.9,color=c,
               bbox=dict(facecolor="white",edgecolor="none",pad=.4))
b.legend(loc="lower right",frameon=False,handlelength=.9,borderaxespad=0,handletextpad=.35,fontsize=8.8)
target=OUT/"plots"
target.mkdir(exist_ok=True,parents=True)
fig.savefig(target/"updates.png",dpi=480)
vector(fig,"updates")
plt.close(fig)
