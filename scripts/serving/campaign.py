"""Randomize independent process blocks and retain failed attempts under a deadline."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import random
import sys
import time

from serving.trial import EXPORTS


def development():
    for seed in (101,102):
        cells = [(m,p) for m in EXPORTS for p in ('gpu','15','10')]
        random.Random(seed).shuffle(cells)
        for model, place in cells:
            yield seed, model, place, 0, ['c1','c2'] if seed==101 else ['c2','c1']


def resume_at(root, name, split, blocks):
    from serving.analysis import records,require
    out = root/name
    status = [json.loads(line) for line in (out/'status.ndjson').read_text().splitlines()]
    require(0<len(status)<=len(blocks),'Expected a completed prefix')
    for r,(seed,m,p,b,ws) in zip(status,blocks):
        args = r['args']
        require(r['code']==0 and args[args.index('--workloads')+1:]==ws,'Incomplete earlier block')
        for k,v in dict(seed=seed,model=m,placement=p,cap=b,split=split).items():
            require(args[args.index('--'+k)+1]==str(v),'Wrong earlier plan')
    ids = json.loads((root/'ids.json').read_text())
    actual = [(r['seed'],r['model'],r['placement'],r['cap'],r['workload']) for r,_ in records(out,ids)]
    expected = [(s,m,p,b,w) for s,m,p,b,ws in blocks[:len(status)] for w in ws]
    require(actual==expected,'Existing evidence differs from plan')
    return len(status)


def launch(root, name, split, blocks, until, resume=False):
    from hardware.sweep import execute
    out = root/name
    if resume:
        blocks = blocks[resume_at(root,name,split,blocks):]
    else:
        out.mkdir(exist_ok=False)
    with (out/'status.ndjson').open('a' if resume else 'x') as log:
        for seed, model, place, cap, workloads in blocks:
            key = f'{seed}-{model}-{place}-b{cap}'
            if place == 'policy':
                key += '-'+workloads[0]
            cmd = [sys.executable,'-B','-m','serving.trial',str(out/(key+'.ndjson')),
                   '--cohort',str(root/'cohort'),'--split',split,'--model',model,
                   '--placement',place,'--cap',str(cap),'--seed',str(seed),'--workloads',*workloads]
            t = time.time()
            budget = until.timestamp()-t-30
            if budget < 60:
                raise TimeoutError('End of reservation')
            print(datetime.now().isoformat(timespec='seconds'),key,workloads,flush=True)
            rc = execute(cmd, out/(key+'.log'), min(1500,budget))
            print(json.dumps(dict(key=key,code=rc,start=t,seconds=time.time()-t,args=cmd[1:])),file=log,flush=True)
            if rc:
                raise RuntimeError('Check '+key+'.log')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('name')
    p.add_argument('--until',type=datetime.fromisoformat,required=True)
    p.add_argument('--plan',type=Path,help='JSON with split and ordered blocks. Default is the development matrix.')
    p.add_argument('--resume',action='store_true',help='Validate earlier completed process blocks and append the remainder')
    a = p.parse_args()
    if a.resume and not a.plan:
        p.error('Resuming requires an explicit frozen plan')
    if a.until.tzinfo is None:
        p.error("Explicit time zone required")
    plan = json.loads(a.plan.read_text()) if a.plan else dict(split='dev',blocks=development())
    if plan['split'] not in ('dev','test'):
        p.error("Expected dev or test")
    launch(a.root,a.name,plan['split'],plan['blocks'],a.until,a.resume)


if __name__=='__main__':
    main()
