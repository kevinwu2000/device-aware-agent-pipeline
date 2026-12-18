"""Run one resident model configuration over a block of matched traces."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter as now

from serving.queueing import run, trace

STRATEGIES = {'gpu':'gpu','15':'5-short-adaptive-raw','10':'10-short-fixed-raw','cpu':'cpu','policy':'policy'}
EXPORTS = ('deployed','i4s128','i4full128')


class Single:
    limit = 1

    def __init__(self, device, model):
        from rag_common import LLM
        self.llm = LLM(device)

    def add(self, i, prompt):
        self.job = i, prompt

    def step(self):
        i, prompt = self.job
        r = self.llm.generate(prompt, max_new_tokens=32, ignore_eos=self.fixed)
        return [(i, dict(end=now(), text=r['text'], in_tokens=r['in_tokens'], out_tokens=r['out_tokens'],
                         ttft_ms=r['ttft_ms'], tpot_ms=r['tpot_ms'] if r['out_tokens']>1 else None))]


def serve(a, out, stack):
    import numpy as np
    import openvino_genai as genai
    import rag_common as rc
    from hardware.export import weights, digest
    from hardware.meter import Meter, dump
    from placement import SplitReranker, PROFILE
    from placement_cohort import cohort_index, read_rows

    items = read_rows(a.cohort/'questions.jsonl')
    if len(items)!=144 or len({q['qid'] for q in items})!=144:
        raise ValueError("Expected a disjoint 48 + 96 cohort")
    dev = a.split=='dev'
    qs = items[:48] if dev else items[48:]
    if a.n:
        if not 1 <= a.n <= len(qs):
            raise ValueError("Invalid subset")
        qs = qs[:a.n]
    device = 'CPU' if a.placement=='cpu' else 'GPU'
    variant = weights(a.model)
    sha = digest(variant/'openvino_model.bin')
    if a.model!='deployed' and json.loads((variant/'export.json').read_text())['weights_sha256']!=sha:
        raise ValueError("Export hash mismatch")
    rc.CFG['models']['llm'] = str(variant.relative_to(rc.MODELS))
    mon = rc.ResourceMonitor()
    stack.callback(mon.stop)
    meter = Meter()
    stack.callback(meter.close)
    start = now()
    idx = cohort_index(a.cohort)
    emb = rc.Embedder(device)
    strategy = STRATEGIES[a.placement]
    if a.placement=='policy':
        frozen = PROFILE.parent/'results/phase2/corrected-placement/frozen.json'
        labels = {'c1':'sequential', 'c2':'two-client'}
        choices = {json.loads(frozen.read_text())['frozen_policy'][labels[w]] for w in a.workloads}
        if len(choices)!=1:
            raise ValueError('Each startup policy process needs exactly one placement')
        strategy = choices.pop()
    if a.placement in ('gpu','cpu'):
        rr = rc.Reranker(device)
    else:
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=1))
        rr = SplitReranker(strategy, json.loads(PROFILE.read_text()), pool, rc.Reranker)
    for model in (emb, rr):
        if not any(str(d).split('.')[0]==device for d in model.exec_devices):
            raise RuntimeError(f"Unexpected device {model.exec_devices}")
    if a.cap:
        from serving.paged import Paged
        engine = Paged(variant, a.cap)
    else:
        engine = Single(device, variant)
    load = now()-start
    dump(out, kind='setup', strategy=strategy, model=a.model, sha256=sha, placement=a.placement, cap=a.cap, seed=a.seed,
         split=a.split, devices=[emb.exec_devices,rr.exec_devices,device], load_s=load, index=len(idx.pids),
         ov=rc.ov.__version__, genai=getattr(genai,'__version__',None), pmu_errors=meter.errors,
         model_bytes=(variant/'openvino_model.bin').stat().st_size, **mon.take('load_peak_'))

    def front(q):
        t0 = now()
        v = emb.embed([rc.QUERY_PREFIX+q['question']])[0]
        t1 = now()
        cand = idx.search(v,20)
        t2 = now()
        scores = rr.score(q['question'],[idx.text[p] for p in cand])
        t3 = now()
        if len(scores)!=20 or not np.isfinite(scores).all():
            raise ValueError('Bad ranking scores')
        top = [cand[j] for j in np.argsort(-scores)[:3]]
        prompt = rc.qa_prompt(q['question'], [idx.text[p] for p in top])
        gold = set(q['gold_pids'])
        return dict(qid=q['qid'], candidate_ids=cand, top3_ids=top, recall=len(gold.intersection(top))/len(gold),
                    embed_ms=(t1-t0)*1000, search_ms=(t2-t1)*1000, rerank_ms=(t3-t2)*1000,
                    prompt=prompt, prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest())

    def finish(q, row):
        if engine.fixed:
            if row['out_tokens']!=32:
                raise ValueError("Invalid fixed output length")
            row.pop('text')
        else:
            row['em'],row['f1'] = rc.em_f1(row['text'].strip(),q['answers'])
        if row['out_tokens']<0 or row['out_tokens']>32:
            raise ValueError("Invalid generation")
        for key in ('ttft_ms','tpot_ms'):
            if row[key] is not None and (not math.isfinite(row[key]) or row[key]<0):
                row[key] = None
        dump(out, kind='request', workload=label, **row)

    # Untimed end-to-end warmup. Exercise concurrent slots before timed admission.
    engine.fixed = True
    warm = trace(items[:max(4, a.cap)], 0)
    run(warm, len(warm), front, engine, lambda q,r:None)
    if a.cap > 1:
        for i, q in enumerate(items[:a.cap]):
            engine.add(i, front(q)['prompt'])
        n = 0
        while n < a.cap:
            n += len(engine.step())
    for label in a.workloads:
        # c2, f2 (fixed 32), p3.5 (Poisson), optional *N passes and @MS coalescing delay.
        token, _, delay = label.partition('@')
        token, _, cycles = token.partition('*')
        engine.fixed = token.startswith('f')
        if token[0] not in 'cfp':
            raise ValueError("Unknown workload")
        rate = float(token[1:]) if token.startswith('p') else None
        clients = 1 if rate is not None else int(token[1:])
        jobs = trace(qs, a.seed, int(cycles or 1), rate)
        mon.take()
        before = meter.snapshot()
        elapsed = run(jobs, clients, front, engine, finish, float(delay or 0))
        hw = meter.end(before)
        dump(out, kind='summary', workload=label, n=len(jobs), seconds=elapsed, qps=len(jobs)/elapsed,
             hardware=hw, **mon.take())
        print(label,len(jobs),round(len(jobs)/elapsed,3),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--cohort',required=True,type=Path)
    p.add_argument('--split',choices=['dev','test'],required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--model',choices=EXPORTS,required=True)
    p.add_argument('--placement',choices=list(STRATEGIES),required=True)
    p.add_argument('--cap',type=int,choices=[0,1,2,4,8],default=0)
    p.add_argument('--n',type=int)
    p.add_argument('--workloads',nargs='+',required=True)
    a = p.parse_args()
    if a.placement=='cpu' and (a.cap or a.model!='deployed'):
        p.error('CPU is the original unbatched reference only')
    with a.out.open('x') as out, ExitStack() as stack:
        serve(a,out,stack)


if __name__=='__main__':
    main()
