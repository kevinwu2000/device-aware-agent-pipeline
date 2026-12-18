"""Descriptive follow-up to narrow the saturation bracket. Never used for selection."""
import argparse
import json
from pathlib import Path
from random import Random
from serving.design import save


def longer(frozen):
    model, placement = frozen['selected'].split('/')
    blocks = []
    for seed in (301,302,303):
        loads = ['p3.8*6','p4.3*6','p4.7*6','p5.2*6']
        Random(seed).shuffle(loads)
        blocks.append([seed,model,placement,0,loads])
    return dict(split='test',blocks=blocks)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    d = p.parse_args().root
    save(d/'capacity.json',longer(json.loads((d/'frozen.json').read_text())))
