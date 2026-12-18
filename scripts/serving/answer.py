"""Resident, opt-in local QA over newline-delimited input. No network listener."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
from pathlib import Path
import sys
from time import perf_counter as now

PROFILE = Path(__file__).resolve().parents[2]/'results/integrated/selected.json'


def read_config(path=PROFILE):
    cfg = json.loads(path.read_text())
    expected = ('i4s128','5-short-adaptive-raw','GPU',32,20,3)
    if tuple(cfg[k] for k in ('model','placement','generation_device','max_new_tokens',
                              'candidate_count','context_count')) != expected:
        raise ValueError('Profile differs from the validated system')
    return cfg


def requests(stream):
    for i,line in enumerate(stream):
        t = now()
        try:
            item = json.loads(line)
            if not isinstance(item,dict) or not isinstance(item.get('question'),str) or not item['question'].strip():
                raise ValueError('Expected an object containing a nonempty question string')
            if type(item.get('id',i)) not in (int,str):
                raise ValueError('ID must be an integer or string')
            yield t,item.get('id',i),item['question'],None
        except ValueError as e:
            yield t,i,None,str(e)


def pipeline(stream, front, generate):
    """Allow at most one prepared prompt ahead. Emit the earliest answer immediately.

    A separate input thread can block on the next line without stalling an answer.
    The network-free command uses backpressure, unlike the open-loop benchmark.
    """
    from queue import Queue
    from threading import Thread
    ready = Queue(maxsize=1)

    def prepare():
        try:
            for t,i,q,error in requests(stream):
                if error:
                    ready.put((t,i,None,error))
                else:
                    ready.put((t,i,front(q),None))
        except Exception as exc:
            ready.put(exc)
        finally:
            ready.put(None)

    worker = Thread(target=prepare,daemon=True)
    worker.start()
    while (row:=ready.get()) is not None:
        if isinstance(row,Exception):
            raise row
        t,i,prepared,error = row
        if error:
            yield dict(id=i,error=error)
            continue
        prompt, top = prepared
        result = generate(prompt)
        yield dict(id=i,answer=result['text'].strip(),passage_ids=top,out_tokens=result['out_tokens'],
                   generation_ttft_ms=result['ttft_ms'],response_ms=(now()-t)*1000)
    worker.join()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--show',action='store_true',help='Inspect the opt-in profile without loading models')
    p.add_argument('--cohort',type=Path,help='Optional index supplement matching the measured run')
    a = p.parse_args()
    cfg = read_config()
    if a.show:
        print(json.dumps(cfg,indent=2))
        return

    import numpy as np
    import rag_common as rc
    from hardware.export import digest, weights
    from placement import PROFILE as deployment, SplitReranker
    from placement_cohort import cohort_index

    model = weights(cfg['model'])
    if digest(model/'openvino_model.bin')!=cfg['weights_sha256']:
        raise ValueError('Selected generator weights changed')
    rc.CFG['models']['llm'] = str(model.relative_to(rc.MODELS))
    with ExitStack() as resources:
        idx = cohort_index(a.cohort) if a.cohort else rc.Index()
        emb = rc.Embedder('GPU')
        pool = resources.enter_context(ThreadPoolExecutor(max_workers=1))
        rr = SplitReranker(cfg['placement'],json.loads(deployment.read_text()),pool,rc.Reranker)
        llm = rc.LLM(cfg['generation_device'])

        def front(q):
            v = emb.embed([rc.QUERY_PREFIX+q])[0]
            ids = idx.search(v,cfg['candidate_count'])
            scores = rr.score(q,[idx.text[k] for k in ids])
            top = [ids[j] for j in np.argsort(-scores)[:cfg['context_count']]]
            return rc.qa_prompt(q,[idx.text[k] for k in top]),top

        def generate(prompt):
            return llm.generate(prompt,max_new_tokens=cfg['max_new_tokens'])

        prompt,_ = front("What is a river?")
        llm.generate(prompt,max_new_tokens=4)
        print(f'Ready with {len(idx.pids)} passages',file=sys.stderr,flush=True)
        for result in pipeline(sys.stdin,front,generate):
            print(json.dumps(result,allow_nan=False),flush=True)


if __name__=='__main__':
    main()
