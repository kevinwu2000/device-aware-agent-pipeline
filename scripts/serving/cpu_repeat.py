"""Replicate the historical CPU comparator on the other two held-out orders."""
import argparse
from pathlib import Path
from serving.design import save


def plan():
    return dict(split='test',blocks=[[s,'deployed','cpu',0,['c1']] for s in (202,203)])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    save(p.parse_args().root/'cpu-repeat.json',plan())
