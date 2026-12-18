"""Replay the frozen service path on the measured index and compare all 96 answers."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from serving.analysis import require


def check(rows, reference):
    require(len(rows)==len(reference)==96 and len(set(r['id'] for r in rows))==96,'Bad response IDs')
    report = dict(n=len(rows),rankings=0,answers=0,lengths=0)
    for row in rows:
        base = reference[row['id']]
        report['rankings'] += row['passage_ids']==base['top3_ids']
        report['answers'] += row['answer']==base['text'].strip()
        report['lengths'] += row['out_tokens']==base['out_tokens']
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    a = p.parse_args()
    questions = [json.loads(l) for l in (a.root/'cohort/questions.jsonl').read_text().splitlines()][48:]
    reference = {r['qid']:r for r in map(json.loads,(a.root/'test/201-i4s128-15-b0.ndjson').read_text().splitlines())
                 if r['kind']=='request' and r['workload']=='c2'}
    service = a.root/'answer'
    service.mkdir()
    cmd = [sys.executable,'-B','-m','serving.answer','--cohort',str(a.root/'cohort')]
    source = ''.join(json.dumps(dict(id=q['qid'],question=q['question']))+'\n' for q in questions)
    with (service/'responses.ndjson').open('x') as out:
        subprocess.run(cmd,check=True,stdout=out,input=source,text=True)
    rows = list(map(json.loads,(service/'responses.ndjson').read_text().splitlines()))
    report = check(rows,reference)
    (service/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report)
    require(all(x==96 for x in report.values()),'Service differs from the benchmark')


if __name__=='__main__':
    main()
