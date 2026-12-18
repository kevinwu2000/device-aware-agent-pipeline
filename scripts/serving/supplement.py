"""Complete the held-out placement contrast at high load, without reselection."""
import argparse
import json
from pathlib import Path
from random import Random
from serving.design import save


def complement(frozen,batch,plan):
    model = frozen['selected'].split('/')[0]
    traffic = [f'p{r}*2' for r in batch['rates']]
    blocks = []
    for seed in (201,202,203):
        cells = {}
        for s,m,p,cap,ws in plan['blocks']:
            if (s,m,cap)==(seed,model,0):
                cells.setdefault(p,set()).update(ws)
        rnd = Random(291+seed)
        extra = []
        for p in ('gpu','15','10'):
            loads = ['f2','c4','c8','c16','f8',*traffic]
            missing = [w for w in loads if w not in cells.get(p,set())]
            if missing:
                rnd.shuffle(missing)
                extra.append([seed,model,p,0,missing])
        rnd.shuffle(extra)
        blocks.extend(extra)
    return dict(split='test',blocks=blocks)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    root = p.parse_args().root
    read = lambda name: json.loads((root/(name+'.json')).read_text())
    save(root/'load.json',complement(read('frozen'),read('batch'),read('test')))


if __name__=='__main__':
    main()
