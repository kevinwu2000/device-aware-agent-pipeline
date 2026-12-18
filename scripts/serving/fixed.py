"""Complete the two-client fixed-length placement contrasts for the original model."""
import argparse
from pathlib import Path
from serving.design import save


def design():
    blocks = [[s,'deployed',p,0,['f2']] for s in (201,202,203)
              for p in (['15','10'] if s!=202 else ['10','15'])]
    return dict(split='test',blocks=blocks)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    save(p.parse_args().root/'fixed.json',design())
