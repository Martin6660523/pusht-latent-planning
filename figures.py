"""Render presentation figures from measured E72 summaries. No simulation or inference.

    python figures.py runs/formal
"""
from pathlib import Path
import argparse
import csv
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle


INK, BODY, MUTED = "#152D42", "#345064", "#526979"
LINE, LIGHT = "#D3DEE5", "#F3F7F9"
COLORS = dict(A="#BD542A", B="#285DA8", C="#087C70", rule="#65798B", random="#8193A2")
NAMES = dict(A="Geometry-assisted LLM", B="World model + MPC",
             C="LLM + MPC", rule="Geometry rule", random="Random choice")
CORE = ("A", "B", "C")
KEYS = ("ge80", "gt95")
LABELS = ("≥80% overlap", ">95% overlap")
WIDTH, HEIGHT = 16, 9
plt.rcParams.update({
    "font.family": "DejaVu Sans", "svg.fonttype": "none", "svg.hashsalt": "pusht_e72",
    "axes.unicode_minus": False, "savefig.facecolor": "white", "figure.facecolor": "white",
})


def read_table(folder):
    with (folder / "summary.csv").open(encoding="utf-8-sig", newline="") as file:
        data = {r["method"]: r for r in csv.DictReader(file)}
    n = int(data["A"]["n"])
    if n <= 0 or (folder.name == "formal" and n != 200):
        raise ValueError("Only a complete 200-scene formal run can be labeled formal.")
    methods = list(CORE)
    if all(m in data and int(data[m]["n"]) == n for m in ("rule","random")):
        methods.extend(("rule","random"))
    if (folder / "episodes.csv").is_file():
        ids = {m:set() for m in methods}
        with (folder / "episodes.csv").open(encoding="utf-8-sig", newline="") as file:
            for ep in csv.DictReader(file):
                if ep["method"] in ids:
                    ids[ep["method"]].add(int(ep["seed"]))
        if any(len(k) != n or k != ids["A"] for k in ids.values()):
            raise ValueError("Scene sets do not match.")
    rows = {}
    for m in methods:
        r = data[m]
        row = rows[m] = {key:float(value) for key,value in r.items() if key!="method" and value}
        if row["n"] != n or not 0 < row["p50_ms"] <= row["p95_ms"]:
            raise ValueError(f"Missing or incomplete timing data for {m}")
        if row["gt95_hits"] > row["ge80_hits"]:
            raise ValueError("Thresholds are not nested.")
        for k in KEYS:
            rate = row[k+"_rate"]
            if not (0 <= rate <= 1 and math.isclose(rate,row[k+"_hits"]/n)
                    and row[k+"_low"]-1e-9 <= rate <= row[k+"_high"]+1e-9):
                raise ValueError(f"Inconsistent hit count or interval for {m}")
    if rows["A"]["llm_calls"] != rows["A"]["decisions"]:
        raise ValueError("A did not call the LLM on every decision.")
    return rows, n


def text(f,x,y,s,size=15,ink=INK,bold=False,align="left",width=None,**kwargs):
    t=f.text(x,y,s,fontsize=size,fontweight="bold" if bold else "normal",color=ink,
             va="center",ha=align,linespacing=1.24,**kwargs)
    if width:
        w=t.get_window_extent(f.canvas.get_renderer()).width/f.bbox.width
        if w > width:
            t.set_fontsize(size*width/w*.99)
    return t


def line(f,x0,y0,x1,y1,color=LINE,lw=1,**kwargs):
    f.add_artist(Line2D([x0,x1],[y0,y1],transform=f.transFigure,lw=lw,color=color,
                        solid_capstyle="butt",**kwargs))


def rect(f,x,y,w,h,color,alpha=1,zorder=0):
    f.add_artist(Rectangle((x,y),w,h,transform=f.transFigure,facecolor=color,
                           alpha=alpha,edgecolor="none",zorder=zorder))


def base(i,heading,subtitle,n,formal):
    fig=plt.figure(figsize=(WIDTH,HEIGHT),dpi=120)
    text(fig,.043,.945,"PUSH T    /    RANDOMIZED CONTROL",12,MUTED,True)
    text(fig,.957,.945,f"{'FORMAL TEST' if formal else 'DEVELOPMENT'}     /     {i:02d}",12,MUTED,True,"right")
    text(fig,.043,.873,heading,32,INK,True,width=.909)
    text(fig,.043,.811,subtitle,16,BODY,width=.914)
    line(fig,.043,.088,.957,.088)
    footer=(f"Measured on E72   ·   RTX 6000D   ·   {n} paired scenes   ·   12 s or 300 steps per scene"
            "   ·   First hit at each overlap threshold")
    text(fig,.043,.046,footer,12,MUTED,width=.912)
    return fig


def save(fig,out,name):
    for ext in ("svg","png"):
        path=out/f"{name}.{ext}"
        fig.savefig(path,dpi=180,format=ext)
        print(path,flush=True)
    plt.close(fig)


def architecture(rows,n,formal,out):
    f=base(1,"Who chooses the next push?",
           "All three controllers receive the current state and target. Each executes one pusher movement before observing again.",
           n,formal)
    descriptions=[
        (("State as text","Position, rotation and\nrecent changes"),
         ("Frozen Qwen 7B","Choose one action from\na geometric menu"),
         ("Motion executor","Convert the choice into\none pusher coordinate")),
        (("Candidate actions","Sample 80 possible\nsequences per round"),
         ("Latent prediction","Roll out six steps with\n11,710 parameters"),
         ("MPC","Refine the best sequences\nand take the first action")),
        (("Check progress","Request a strategy at\nkey events or stalls"),
         ("Frozen Qwen 7B","Select a strategy that\nsets an MPC subgoal"),
         ("World model + MPC","Plan toward that subgoal\nand execute one action")),
    ]
    for m,y,steps in zip(CORE,(.659,.456,.253),descriptions):
        c=COLORS[m]
        rect(f,.043,y-.070,.004,.140,c)
        text(f,.060,y+.047,"PLANNER "+m,12,c,True)
        text(f,.060,y+.005,NAMES[m],17,INK,True,width=.172)
        r=rows[m]
        text(f,.060,y-.041,f"{int(r['llm_calls']):,} LLM calls",14,BODY,width=.167)
        for j,((title,note),x) in enumerate(zip(steps,(.252,.498,.744))):
            rect(f,x,y-.081,.213,.162,c,.065)
            text(f,x+.013,y+.040,title,16,c,True,width=.187)
            text(f,x+.013,y-.024,note,14,BODY,width=.187)
            if j<2:
                f.add_artist(FancyArrowPatch((x+.216,y),(x+.243,y),transform=f.transFigure,
                    arrowstyle="-|>",lw=1.6,mutation_scale=13,color=c))
    text(f,.043,.123,"Call counts cover all paired scenes. A queries the LLM on every step. C reuses a strategy across steps.",
         13,MUTED,width=.91)
    save(f,out,"01_control")


def success(rows,n,formal,out):
    f=base(2,"Success at two alignment thresholds",
           "Both scores use the same trajectories. Whiskers show 95% Wilson confidence intervals for each success rate.",n,formal)
    methods=list(rows)
    controls=len(methods)>3
    ys=(.662,.550,.438,.295,.194) if controls else (.625,.445,.265)
    text(f,.043,.743,"PLANNER",12,MUTED,True)
    for k,label,x in zip(KEYS,LABELS,(.251,.623)):
        w=.240
        text(f,x,.743,label,17,INK,True)
        text(f,x+w+.086,.743,"HITS",12,MUTED,True,"right")
        for v in (0,.25,.5,.75,1):
            xg=x+v*w
            line(f,xg,.151,xg,.710,LINE,.8,zorder=.4)
            text(f,xg,.120,f"{v:.0%}",11,MUTED,align="center")
        for m,y in zip(methods,ys):
            r,c=rows[m],COLORS[m]
            rate=r[k+"_rate"]
            h=.046 if controls else .067
            rect(f,x,y-h/2,w*rate,h,c,zorder=1)
            left=x+w*max(0,r[k+"_low"])
            right=x+w*min(1,r[k+"_high"])
            for color,thickness in (("white",3.6),(INK,1.6)):
                line(f,left,y,right,y,color,thickness,zorder=2)
                for xg in (left,right):
                    line(f,xg,y-.013,xg,y+.013,color,thickness,zorder=2)
            text(f,x+w+.086,y+.013,f"{rate:.1%}",16,INK,True,"right",width=.068)
            text(f,x+w+.086,y-.019,f"{int(r[k+'_hits'])}/{n}",11,MUTED,align="right")
    for m,y in zip(methods,ys):
        if m in CORE:
            text(f,.043,y,m,18,COLORS[m],True)
            text(f,.069,y,NAMES[m],15,INK,True,width=.158)
        else:
            text(f,.043,y,NAMES[m],15,BODY,width=.182)
    if controls:
        line(f,.043,.377,.957,.377,LINE,1.1)
        text(f,.043,.345,"SAME EXECUTOR AS A",11,MUTED,True,width=.174)
    save(f,out,"02_success")


def latency(rows,n,formal,out):
    f=base(3,"Decision latency and task success",
           "Each pair of markers shows two overlap thresholds for one planner. Faster decisions appear farther left.",n,formal)
    ax=f.add_axes([.089,.233,.474,.481])
    ax.set_xscale("log")
    pos=[rows[m]["p50_ms"] for m in CORE]
    xmin,xmax=min(pos)/1.55,max(pos)*1.55
    if xmax/xmin<4:
        xmin/=1.6
        xmax*=1.6
    ticks=[v*10.**p for p in range(math.floor(math.log10(xmin)),math.ceil(math.log10(xmax))+1)
           for v in (1,2,5) if xmin<=v*10.**p<=xmax]
    if len(ticks)<3:
        ticks=[v*10.**p for p in range(math.floor(math.log10(xmin)),math.ceil(math.log10(xmax))+1)
               for v in range(1,10) if xmin<=v*10.**p<=xmax]
    ax.set_xticks(ticks,labels=[f"{x:g}" for x in ticks])
    ax.set_xlim(xmin,xmax)
    ax.set_yticks([0,.2,.4,.6,.8,1],labels=[f"{v}%" for v in range(0,101,20)])
    ax.set_ylim(-.045,1.075)
    ax.set_axisbelow(True)
    ax.grid(which="major",color=LINE,lw=.9)
    ax.tick_params(axis="both",which="both",length=0,pad=7,labelsize=12,colors=BODY)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlabel("Median decision time (ms, log scale)",fontsize=14,color=BODY,labelpad=9)
    text(f,.042,.752,"Success rate",14,INK,True)
    for x,marker,filled,label in ((.260,"o",True,LABELS[0]),(.415,"D",False,LABELS[1])):
        line(f,x,.752,x,.752,INK,0,marker=marker,markersize=9,markeredgewidth=2,
             markerfacecolor=INK if filled else "white",markeredgecolor=INK)
        text(f,x+.014,.752,label,13,BODY)
    for m in CORE:
        r,c=rows[m],COLORS[m]
        x,lo,hi=r["p50_ms"],r["gt95_rate"],r["ge80_rate"]
        ax.plot([x,x],[lo,hi],lw=2,color=c,zorder=3)
        ax.plot(x,hi,"o",ms=13,mec="white",mew=1.4,mfc=c,zorder=4)
        ax.plot(x,lo,"D",ms=8,mec=c,mew=2.4,mfc="white",zorder=5)
    line(f,.600,.18,.600,.75,LINE)
    text(f,.624,.751,"DECISION TIME",12,MUTED,True)
    for m,y in zip(CORE,(.636,.461,.286)):
        r=rows[m]
        text(f,.624,y+.045,f"{m}    {NAMES[m]}",16,COLORS[m],True,width=.324)
        text(f,.624,y-.003,f"P50   {r['p50_ms']:.2f} ms",15,INK,True,width=.146)
        text(f,.800,y-.003,f"P95   {r['p95_ms']:.2f} ms",15,BODY,width=.157)
        text(f,.624,y-.045,f"≥80%    {r['ge80_rate']:.1%}          >95%    {r['gt95_rate']:.1%}",13,BODY,width=.327)
        if m!="C":
            line(f,.624,y-.086,.957,y-.086)
    c=rows["C"]
    text(f,.043,.120,
         f"Latencies cover all decisions. C called the LLM on {int(c['llm_calls']):,} of {int(c['decisions']):,} decisions ({c['llm_calls']/c['decisions']:.1%}).",
         13,MUTED,width=.91)
    save(f,out,"03_latency")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    folder=parser.parse_args().folder
    rows,n=read_table(folder)
    out=folder/"figures"
    out.mkdir(exist_ok=True)
    for plot in (architecture,success,latency):
        plot(rows,n,folder.name=="formal",out)


if __name__=="__main__":
    main()
