"""Predefined equal-cap, zero-wait and fixed-length throughput controls."""
import argparse
import json
from pathlib import Path
from random import Random
from serving.design import save


def controls(frozen,batch,plan):
    model = frozen['selected'].split('/')[0]
    chosen = batch['selected']
    anchor = chosen['placement']
    traffic = [f'p{r}*2' for r in batch['rates']]
    blocks = []
    for seed in (201,202,203):
        rnd = Random(777+seed)
        extra = []
        for p in ('gpu','15'):
            for b in (2,4):
                measured = {w for s,m,place,cap,ws in plan['blocks']
                            if (s,m,place,cap)==(seed,model,p,b) for w in ws}
                targets = ['c8','f8']
                if b==4:
                    targets += ['c8@20','f8@20']
                if (p,b)==(anchor,chosen['cap']) and chosen['wait']:
                    targets += traffic
                missing = [w for w in targets if w not in measured]
                if missing:
                    rnd.shuffle(missing)
                    extra.append([seed,model,p,b,missing])
        rnd.shuffle(extra)
        blocks.extend(extra)
    return dict(split='test',blocks=blocks)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    root = p.parse_args().root
    read = lambda name: json.loads((root/(name+'.json')).read_text())
    save(root/'controls.json',controls(read('frozen'),read('batch'),read('test')))
