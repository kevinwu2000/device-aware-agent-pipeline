"""Static report figures from the reviewed, aggregated serving evidence."""
import csv
import json
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]/'results/integrated'
INK, BLUE, TEAL, ORANGE, GREY = '#152C40','#1C67AB','#007C70','#BD551A','#526B7E'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':INK,
                     'axes.labelcolor':INK,'axes.edgecolor':'#B5C8D2','xtick.color':GREY,
                     'ytick.color':GREY,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.titleweight':'bold','axes.titlesize':11,'axes.titlelocation':'left',
                     'pdf.fonttype':42,'axes.axisbelow':True})


def save(fig,name):
    folder = ROOT/'figures'
    folder.mkdir(exist_ok=True)
    for ext in ('png','pdf'):
        fig.savefig(folder/(name+'.'+ext),dpi=190,bbox_inches='tight',pad_inches=.05)
    plt.close(fig)


def architecture():
    fig, ax = plt.subplots(figsize=(11,4.1))
    ax.set(xlim=(0,11),ylim=(0,4.1))
    ax.axis('off')
    def label(x,y,title,col=INK,size=10,strong=False,align='center'):
        ax.text(x,y,title,va='center',ha=align,color=col,fontsize=size,
                fontweight='bold' if strong else 'normal')
    def box(x,y,w,h,title,detail,col,fill):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.015,rounding_size=.08',
                                    facecolor=fill,edgecolor=col,lw=1))
        label(x+w/2,y+h*.66,title,col,10,True)
        label(x+w/2,y+h*.30,detail,INK,8.5)
    def arrow(x,y,z,t):
        ax.annotate('',(z,t),(x,y),arrowprops=dict(arrowstyle='-|>',color=GREY,lw=1.35,shrinkA=2,shrinkB=2))
    label(.06,3.88,'01    ARRIVALS',GREY,9,True,'left')
    label(2.04,3.88,'02    RETRIEVAL AND RANKING',TEAL,9,True,'left')
    label(7.03,3.88,'03    GENERATION',BLUE,9,True,'left')
    a,b,c = '#F0F4F6','#E6F5F0','#E8F2FC'
    box(.06,2.19,1.55,1.08,'Input FIFO','Closed or Poisson',GREY,a)
    box(2.05,2.19,1.9,1.08,'BGE + search','GPU → CPU top 20',TEAL,b)
    box(4.39,2.19,2.19,1.08,'Rerank 20 pairs','GPU or GPU + NPU',TEAL,b)
    box(7.03,2.19,1.37,1.08,'Ready FIFO','Top 3 + query',GREY,a)
    box(8.84,2.19,2.10,1.08,'Qwen 1.5B','GPU · up to 32 tokens',BLUE,c)
    for x,z in [(1.61,2.05),(3.95,4.39),(6.58,7.03),(8.40,8.84)]:
        arrow(x,2.73,z,2.73)
    label(.08,1.54,'Closed clients resubmit on completion.',INK,9,False,'left')
    label(.08,1.19,'Poisson arrivals follow a fixed clock.',INK,9,False,'left')
    label(5.48,1.54,'Split by length, run in parallel,',TEAL,9,True)
    label(5.48,1.19,'restore candidate order, then rank.',INK,9)
    label(9.02,1.54,'Single call or bounded admission',BLUE,9,True)
    label(9.02,1.19,'Per-request state and token timing',INK,9)
    ax.add_patch(FancyBboxPatch((.06,.05),10.88,.72,boxstyle='round,pad=.01,rounding_size=.08',
                                facecolor=INK,edgecolor=INK))
    label(5.5,.41,'SHARED DRAM     /     CPU, integrated GPU and NPU compete for the same memory bandwidth',
          'white',9.6,True)
    save(fig,'architecture')


def serving():
    with (ROOT/'tables/summary.csv').open() as f:
        data = {(r['model'],r['placement'],int(r['cap']),r['workload']):r
                for r in csv.DictReader(f) if r['campaign'] not in ('matrix','screen')}
    rates = json.loads((ROOT/'raw/batch.json').read_text())['rates']
    for opened in (False,True):
        fig, axes = plt.subplots(1,3,figsize=(11,3.6))
        fig.subplots_adjust(wspace=.38,bottom=.25,top=.82)
        xs = rates if opened else [1,2,4,8,16]
        methods = [('gpu',0,'',BLUE,'o','GPU'),('15',0,'',TEAL,'s','15/5'),
                   ('10',0,'',GREY,'^','10/10'),('15',4,'@20',ORANGE,'D','15/5 paged, cap 4 + 20 ms')]
        stats = [('qps','Completed requests/s',1),('latency_p95','p95 response (s)',.001),
                 ('backlog','Backlog at last arrival',1) if opened else ('wait_ms','Mean queue time (s)',.001)]
        for ax,(k,title,scale) in zip(axes,stats):
            for p,b,suffix,color,marker,name in methods:
                keys = [('i4s128',p,b,(f'p{x}*2' if opened else f'c{x}')+suffix) for x in xs]
                points = [(xs[i] if opened else i,float(data[key][k])*scale) for i,key in enumerate(keys) if key in data]
                ax.plot([a for a,_ in points],[z for _,z in points],marker=marker,label=name,
                        ms=5,lw=1.8,color=color,clip_on=False)
            ax.set_xticks(xs if opened else range(len(xs)),xs)
            ax.grid(axis='y',color='#DBE4EA',lw=.8)
            ax.set_title(title,pad=9,fontsize=10.5)
            ax.set_xlabel('Offered requests/s' if opened else 'Closed clients',fontsize=9)
            ax.set_ylim(bottom=0)
            ax.margins(x=.07,y=.13)
        fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,-.04),
                   ncol=4,frameon=False,fontsize=9)
        save(fig,'arrivals' if opened else 'scaling')
    fig, axes = plt.subplots(1,2,figsize=(10.8,3.5))
    fig.subplots_adjust(left=.14,wspace=.47)
    names = ['Original GPU','Original 10/10','Group 128 GPU','Group 128 + 15/5','Full group GPU']
    keys = [('deployed','gpu'),('deployed','10'),('i4s128','gpu'),('i4s128','15'),('i4full128','gpu')]
    for ax,w,title in zip(axes,['c2','f2'],['Natural answers','Exactly 32 output tokens']):
        for i,((m,p),name) in enumerate(zip(keys,names)):
            entry = data.get((m,p,0,w))
            if not entry:
                ax.text(10,i,'Not timed',va='center',fontsize=9,color=GREY)
                continue
            v = float(entry['latency_p95'])
            lo,hi = [float(entry['latency_p95_'+z]) for z in ('min','max')]
            ax.barh(i,v,height=.54,color=[GREY,GREY,BLUE,TEAL,BLUE][i])
            ax.plot([lo,hi],[i,i],color=INK,lw=1.2,marker='|',ms=6)
            ax.text(hi+23,i,f'{v:,.0f}',va='center',fontsize=9)
        ax.set_yticks(range(len(names)),names,fontsize=9)
        ax.invert_yaxis()
        ax.grid(axis='x',color='#DFE7EB',lw=.7)
        ax.set_title(title)
        ax.set_xlabel('Two-client p95 response (ms)',fontsize=9)
    lim=max(ax.get_xlim()[1] for ax in axes)*1.14
    for ax in axes:
        ax.set_xlim(0,lim)
    save(fig,'ablation')


if __name__=='__main__':
    architecture()
    if (ROOT/'tables/summary.csv').exists():
        serving()
