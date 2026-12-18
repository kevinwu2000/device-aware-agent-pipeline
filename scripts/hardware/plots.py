"""Static paper figures from the verified CSVs and aligned hardware windows."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INK, GRAY, PALE = "#152c40", "#50677a", "#d9e2e8"
BLUE, TEAL, ORANGE, VIOLET = "#1c67ab", "#007c70", "#bc4a20", "#734b98"
mpl.rcParams.update({"font.size":9, "axes.spines.top":False, "axes.spines.right":False,
                     "axes.edgecolor":PALE, "axes.labelcolor":INK, "text.color":INK,
                     "xtick.color":GRAY,"ytick.color":GRAY, "axes.titleweight":"bold",
                     "axes.titlepad":11, "axes.titlesize":11, "pdf.fonttype":42, "font.family":"DejaVu Sans",
                     "xtick.major.size":0, "ytick.major.size":0, "axes.axisbelow":True})


def read(folder, name):
    with (folder/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


def save(fig, folder, name):
    for fmt in ["pdf","png"]:
        fig.savefig(folder/(name+"."+fmt), dpi=185, bbox_inches="tight", pad_inches=.08,
                    metadata={"CreationDate":None} if fmt == "pdf" else {})
    plt.close(fig)


def contention(root, out):
    data = {r["mode"]: r for r in read(root, "contention")}
    keys = ["idle","tokenize","cache","npu_half","stream","npu"]
    labels = ["GPU alone", "CPU tokenization", "CPU small copy", "NPU with pauses",
              "CPU streaming copy", "Continuous NPU"]
    colors = [BLUE,GRAY,GRAY,TEAL,TEAL,ORANGE]
    fig, axes = plt.subplots(1,2,figsize=(9.3,3.0),gridspec_kw=dict(wspace=.13))
    for j,(metric,title,cap) in enumerate([("p50_ms","Decode time (ms/token)",29),
                                          ("imc_gbs","Total DRAM traffic (GB/s)",87)]):
        ax = axes[j]
        y = np.arange(len(keys))
        vals = [float(data[k][metric]) for k in keys]
        ax.barh(y, vals, height=.55, color=colors)
        ax.set_yticks(y,labels if j==0 else [""]*len(keys))
        ax.set_xlim(0,cap)
        ax.set_ylim(len(keys)-.4,-.6)
        ax.grid(axis="x",color=PALE,lw=.7)
        for i,v in enumerate(vals):
            ax.text(v+cap*.015,i,f"{v:.2f}" if j==0 else f"{v:.1f}",va="center",size=8.5)
        ax.set_title(title,loc="left")
        ax.spines["left"].set_visible(False)
    save(fig,out,"contention")


def roofline(root, out):
    refs = read(root,"reference")
    stream = float(refs[1]["p50_rate"])
    gemm = float(refs[-1]["p50_rate"])
    data = [r for r in read(root,"roofline") if r["model"]=="deployed"]
    fig, (ax, bx) = plt.subplots(1,2,figsize=(10.3,3.7),gridspec_kw=dict(width_ratios=[1.28,1],wspace=.3))
    x = np.geomspace(1,1500,512)
    ax.set_xscale("log")
    ax.set_yscale("log")
    for limit, color, style in [(40.1408,GRAY,"-"),(20.0704,GRAY,"--"),(gemm,BLUE,":")]:
        ax.plot(x,np.minimum(x*stream/1000,limit),style,color=color,linewidth=1.5)
    ax.text(1400,47,"INT8 peak",color=GRAY,ha="right",size=8)
    ax.text(1400,22.7,"FP16 peak",color=GRAY,ha="right",size=8)
    ax.text(1400,4.05,"FP16 GEMM",color=BLUE,ha="right",size=8)
    ax.text(2,.28,f"{stream:.1f} GB/s copy",color=GRAY,rotation=35,ha="left",size=8)
    for kind,c,m in [("decode",BLUE,"o"),("prefill",ORANGE,"D")]:
        group = [r for r in data if r["phase"]==kind and (r["batch"]=="1" if kind=="prefill" else r["length"]=="512")]
        for row in group:
            px,py = float(row["ops_byte"]),float(row["useful_tops"])
            ax.scatter(px,py,s=34,c=c,marker=m,zorder=5,edgecolor="white",linewidth=.6)
            if kind=="decode":
                ax.annotate("B"+row["batch"],(px,py),xytext=(2,-13),textcoords="offset points",color=c,size=8)
    ax.annotate("Prefill, B1", (400,15),xytext=(78,24),ha="center",color=ORANGE,
                arrowprops=dict(arrowstyle="-",color=ORANGE,lw=.9))
    ax.set(xlim=(1,1600),ylim=(.06,80),xlabel="Estimated dense operations / IMC byte",
           ylabel="Useful TOP/s")
    ax.set_xticks([1,10,100,1000],["1","10","100","1,000"])
    ax.set_yticks([.1,1,10,40],["0.1","1","10","40"])
    ax.minorticks_off()
    ax.grid(color=PALE,lw=.6)
    ax.set_title("A   Measured traffic and modeled work",loc="left")
    g=[r for r in data if r["phase"]=="decode" and r["length"]=="512"]
    y = np.arange(4)
    vals=[float(r["tokens_s"]) for r in g]
    bx.bar(y,vals,width=.6,color=BLUE)
    for i,v in enumerate(vals):
        bx.text(i,v+9,f"{v:.0f}",ha="center",color=BLUE,weight="bold")
        bx.text(i,18,f"{float(g[i]['p50_ms']):.1f}",color="white",ha="center",weight="bold")
    bx.set_xticks(y,[r["batch"] for r in g])
    bx.set(xlabel="Sequences per decode step",ylabel="Aggregate tokens/s",ylim=(0,490))
    bx.set_title("B   Batching at 512 prompt tokens",loc="left")
    bx.text(.03,.95,"White labels show ms/step",transform=bx.transAxes,va="top",size=8.2,color=GRAY)
    bx.grid(axis="y",color=PALE,lw=.6)
    save(fig,out,"roofline")


def precision(root, out):
    rows = read(root,"gpu")
    if (root/"head.csv").exists():
        rows += [r for r in read(root,"head") if r["model"].startswith("i4full")]
    by = {(r["model"],r["mode"]):r for r in rows if r["target"]=="1024"}
    labels = {"fp16":"FP16","int8":"INT8","i4scw":"INT4 sym · channel","i4acw":"INT4 asym · channel",
              "i4s128":"INT4 sym · 128","i4a128":"INT4 asym · 128","i4s64":"INT4 sym · 64",
              "i4a64":"INT4 asym · 64","i4full":"Full sym · channel","i4full128":"Full sym · 128"}
    keys = [k for k in labels if (k,"idle") in by]
    y = np.arange(len(keys))
    fig,(ax,bx) = plt.subplots(1,2,figsize=(9.3,4.25),gridspec_kw=dict(width_ratios=[1.4,1],wspace=.12))
    for plot in (ax,bx):
        plot.set_ylim(len(keys)-.4,-.75)
        plot.grid(axis="x",color=PALE,lw=.6)
        plot.spines["left"].set_visible(False)
        plot.set_yticks(y,[labels[k] for k in keys] if plot==ax else [""]*len(keys))
        plot.axhspan(1.5,3.5,color="#f0f5f8",zorder=-1)
        plot.axhspan(7.5,len(keys)-.4,color="#f0f5f8",zorder=-1)
    base = [float(by[k,"idle"]["tpot_ms"]) for k in keys]
    busy = [float(by[k,"npu"]["tpot_ms"]) for k in keys]
    ax.hlines(y,base,busy,lw=2,color="#bed0dc")
    for label,values,c in [("Alone",base,BLUE),("With NPU",busy,ORANGE)]:
        ax.scatter(values,y,label=label,c=c,s=26,zorder=4)
    for i,(a,b) in enumerate(zip(base,busy)):
        ax.text(a-1.7,i,f"{a:.1f}",ha="right",va="center",size=8,color=BLUE)
        ax.text(b+1.7,i,f"{b:.1f}",va="center",size=8,color=ORANGE)
    ax.set_xlim(0,max(busy)+11)
    ax.set_title("A   GPU decode time (ms/token)",loc="left")
    ax.legend(frameon=False,loc="lower right",fontsize=8)
    vals = [float(by[k,"idle"]["f1"]) for k in keys]
    bx.barh(y,vals,height=.52,color=TEAL)
    for i,v in enumerate(vals):
        bx.text(v+.012,i,f"{v:.3f}",va="center",size=8)
    bx.set_xlim(0,max(vals)+.14)
    bx.set_title("B   Answer F1 on 48 questions",loc="left")
    save(fig,out,"precision")


def timeline(raw,out):
    pairs=[json.loads(l) for l in (raw/"enc-split.ndjson").read_text().splitlines() if json.loads(l)["rep"]>=0]
    pairs.sort(key=lambda r:r["elapsed_ms"])
    fig,axes=plt.subplots(2,1,figsize=(9.6,2.9),sharex=True,gridspec_kw=dict(hspace=.65))
    for ax,r in zip(axes,[pairs[0],pairs[-1]]):
        t0 = r["start_ns"]
        ax.set_title(f"GPU 15 × {r['gpu'][3]}    /    NPU 5 × {r['npu'][3]}     ·     {r['elapsed_ms']:.1f} ms total",loc="left",fontsize=9)
        for y,k,c in [(1,"gpu",BLUE),(0,"npu",TEAL)]:
            s,e = [(v-t0)/1e6 for v in r[k][:2]]
            ax.barh(y,e-s,left=s,height=.66,color=c)
            ax.text(e-1.5,y,f"{e-s:.1f} ms",color="white",va="center",ha="right",size=8)
        ax.axvline(r["elapsed_ms"],color=INK,lw=1,ls="--")
        ax.set_yticks([1,0],["GPU","NPU"])
        ax.set_xlim(0,105)
        ax.grid(axis="x",color=PALE)
    axes[1].set_xlabel("Host call interval from request start (ms)")
    save(fig,out,"split-timeline")


def stopping(root, out):
    """Compare the same 32 questions under natural and fixed-length generation."""
    methods = ["gpu","group","head"]
    labels = ["Deployed INT4","Group 128","Group 128, full"]
    colors = [GRAY, BLUE, TEAL]
    fig, axes = plt.subplots(1,2,figsize=(9.6,2.12),gridspec_kw=dict(wspace=.10))
    for j,(file,title) in enumerate([("e2e-summary","A   Natural answer length"),
                                     ("fixed-output-summary","B   Exactly 32 output tokens")]):
        data = {r["method"]:r for r in read(root,file) if r["scenario"]=="two-client"}
        ax = axes[j]
        y = np.arange(3)
        vals = [float(data[m]["p95_ms"]) for m in methods]
        ax.barh(y,vals,color=colors,height=.54)
        for i,m in enumerate(methods):
            v = vals[i]
            ax.text(v+30,i,f"{v:,.0f}",va="center",fontsize=9)
        ax.set_title(title, loc="left")
        ax.set_yticks(y, labels if j==0 else [""]*3)
        ax.set_xticks([0,400,800,1200],["0","400","800","1,200"])
        ax.set(xlim=(0,1500),ylim=(2.55,-.55),xlabel="Two-client p95 (ms)")
        ax.grid(axis="x",color=PALE,lw=.7)
        ax.spines["left"].set_visible(False)
    save(fig,out,"stopping")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    a=p.parse_args()
    tables, out = a.root/"tables", a.root/"figures"
    out.mkdir(exist_ok=True)
    contention(tables,out)
    roofline(tables,out)
    timeline(a.root/"raw",out)
    if (tables/"gpu.csv").exists():
        precision(tables,out)
    if (tables/"fixed-output-summary.csv").exists():
        stopping(tables,out)


if __name__ == "__main__":
    main()
