"""Generate the next stage from development trials only. Persist choices before test."""
import argparse
import json
from pathlib import Path
from random import Random
from statistics import mean
from serving.analysis import records,require
from serving.policy import freeze
from serving.trial import EXPORTS


def screening(frozen):
    model, placement = frozen['selected'].split('/')
    split = placement if placement in ('10','15') else '15'
    blocks = []
    for seed in (111,112):
        cells = []
        for p in ('gpu',split):
            for cap in (0,1,2,4):
                loads = ['c8','f8']+(['c8@20'] if cap==4 else [])
                if seed==112:
                    loads.reverse()
                cells.append([seed,model,p,cap,loads])
        Random(seed).shuffle(cells)
        blocks.extend(cells)
    return dict(split='dev',blocks=blocks)


def select_batch(frozen, rows):
    model, place = frozen['selected'].split('/')
    if place=='policy':
        place = 'gpu'
    split = '10' if place=='10' else '15'
    records_by_key = {(r['placement'],r['cap'],r['workload'],r['seed']):r for r in rows}
    require(len(rows)==len(records_by_key)==36 and all(r['split']=='dev' and r['model']==model for r in rows),
            "Incomplete batch screen")
    def paired(p,b,w):
        return [records_by_key[p,b,w,seed] for seed in (111,112)]
    ref = paired('gpu',0,'c8')
    for (p,cap,w,s), row in records_by_key.items():
        base = records_by_key[p,0,w.split('@')[0],s]
        require(all(row[k]==base[k] for k in ('order','prompts','lengths')),
                'Batching changed prompt formatting or input length')
    choices = []
    for p in ('gpu',split):
        for cap in (2,4):
            for w in (['c8','c8@20'] if cap==4 else ['c8']):
                current = paired(p,cap,w)
                require(all(a['order']==b['order'] for a,b in zip(current,ref)),'Different batch traces')
                ok = (mean(a['f1']-b['f1'] for a,b in zip(current,ref))>=-.02
                      and mean(a['recall']-b['recall'] for a,b in zip(current,ref))>=-.01
                      and max(x['rss_gib'] for x in current)<=5)
                choices.append(dict(placement=p,cap=cap,wait=20 if '@' in w else 0,eligible=ok,
                                    qps=mean(x['qps'] for x in current),
                                    p95=mean(x['latency_p95'] for x in current)))
    valid = [x for x in choices if x['eligible']]
    # Advance one diagnostic control even if none pass. It cannot be deployed.
    selected = min(valid or choices,key=lambda x:(-x['qps'],x['p95']))
    anchor = mean(x['qps'] for x in paired(place,0,'c8'))
    return dict(choices=choices,selected=selected,unbatched_8client_qps=anchor,
                rates=[round(anchor*f,1) for f in (.65,.95,1.2)])


def testing(frozen,batch):
    model, place = frozen['selected'].split('/')
    other = '10' if place=='10' else '15'
    place = 'gpu' if place=='policy' else place
    b = batch['selected']
    blocks = []
    for seed in (201,202,203):
        cells = {}
        def add(m,p,cap,loads):
            trials = cells.setdefault((m,p,cap),[])
            trials.extend(w for w in loads if w not in trials)
        for m in EXPORTS:
            add(m,'gpu',0,['c1','c2','f2'])
        for m in ('deployed',model,frozen['fixed'].split('/')[0]):
            for p in ('15','10'):
                add(m,p,0,['c1','c2'])
        for p in {place,'gpu'}:
            add(model,p,0,['f2'])
        traffic = [f'p{r}*2' for r in batch['rates']]
        scale = ['c4','c8','c16','f8']
        add(model,place,0,scale+traffic)
        add(model,b['placement'],0,scale+traffic)
        add(model,b['placement'],1,['c8','f8']+traffic)
        suffix = '@20' if b['wait'] else ''
        add(model,b['placement'],b['cap'],[w+suffix for w in ['c2',*scale,*traffic]])
        # Same cap on both placements to expose the placement interaction.
        add(model,other if b['placement']=='gpu' else 'gpu',b['cap'],['c8'+suffix,'f8'+suffix])
        start = len(blocks)
        for m in sorted({'deployed', model}):
            for w in ('c1','c2'):
                blocks.append([seed,m,'policy',0,[w]])
        rng = Random(seed)
        order = sorted(cells)
        rng.shuffle(order)
        for m,p,cap in order:
            workloads = cells[m,p,cap]
            rng.shuffle(workloads)
            blocks.append([seed,m,p,cap,workloads])
        segment = blocks[start:]
        rng.shuffle(segment)
        blocks[start:] = segment
    return dict(split='test',blocks=blocks)


def save(path,obj):
    with path.open('x') as f:
        print(json.dumps(obj,indent=2,allow_nan=False),file=f)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root',type=Path)
    ap.add_argument('stage',choices=['matrix','screen'])
    a = ap.parse_args()
    d = a.root
    ids = json.loads((d/'ids.json').read_text())
    rows = [r for r,_ in records(d/a.stage,ids)]
    if a.stage=='matrix':
        frozen = freeze(rows)
        save(d/'frozen.json',frozen)
        save(d/'screen.json',screening(frozen))
        print('Fixed and selected',frozen['fixed'],frozen['selected'])
    else:
        frozen = json.loads((d/'frozen.json').read_text())
        batch = select_batch(frozen,rows)
        save(d/'batch.json',batch)
        save(d/'test.json',testing(frozen,batch))
        save(d/'cpu.json',dict(split='test',blocks=[[201,'deployed','cpu',0,['c1']]]))
        print('Screen',batch)


if __name__=='__main__':
    main()
