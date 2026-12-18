"""Validate raw traces before emitting trial-level latency, occupancy and quality."""
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
from serving.queueing import trace


def require(ok, message):
    if not ok:
        raise ValueError(message)


def percentile(values, p):
    v = sorted(x for x in values if x is not None)
    if not v:
        return None
    index = (len(v)-1)*p/100
    i = int(index)
    return v[i]+(index-i)*(v[min(i+1,len(v)-1)]-v[i])


def peaks(rows):
    # Interval end precedes start on ties. Front wait includes late submission.
    events = []
    for r in rows:
        for j,(a,b) in enumerate([('arrival_s','end_s'),('arrival_s','front_start_s'),
                                  ('ready_s','admit_s'),('admit_s','end_s')]):
            if r[b]>r[a]:
                events.extend([(r[a],1,j),(r[b],-1,j)])
    counts = [0]*4
    high = [0]*5
    for _,d,j in sorted(events):
        counts[j] += d
        high[j] = max(high[j],counts[j])
        high[4] = max(high[4],counts[1]+counts[2])
    return dict(zip(('outstanding','front_depth','back_depth','generating','queue_depth'), high))


def signature(seq):
    return hashlib.sha256(json.dumps(seq,separators=(',',':')).encode()).hexdigest()


def summarize(info, end, rows):
    w = end['workload']
    part = w.split('@')[0]
    token, _, reps = part.partition('*')
    repeats = int(reps or 1)
    fixed = token.startswith('f')
    rate = float(token[1:]) if token.startswith('p') else None
    n, duration = end['n'],end['seconds']
    rows = sorted(rows,key=lambda r:r['i'])
    require([r['i'] for r in rows]==list(range(n)), "Lost or duplicate request")
    require(abs(n/duration-end['qps'])<1e-7 and abs(max(r['end_s'] for r in rows)-duration)<1e-5,
            "Wrong throughput or partial drain")
    require(len(set(r['qid'] for r in rows))==n//repeats, "Wrong distinct question count")
    occupancy = peaks(rows)
    require(occupancy['generating']<=max(1,info['cap']),"Oversubscribed generator")
    if not rate:
        require(occupancy['outstanding']<=int(token[1:]),"Closed clients exceeded")
    for r in rows:
        stamps = [r[k] for k in ('arrival_s','front_start_s','ready_s','admit_s','end_s')]
        require(stamps==sorted(stamps) and all(math.isfinite(x) for x in stamps),"Noncausal timestamps")
        service = r['front_ms']+r['gen_ms']
        wait = r['wait_front_ms']+r['wait_back_ms']
        require(abs(r['latency_ms']-wait-service)<1e-5,"Wrong latency accounting")
        require(len(set(r['candidate_ids']))==20 and len(set(r['top3_ids']))==3 and
                set(r['top3_ids'])<=set(r['candidate_ids']),"Bad ranking")
        require(0<=r['recall']<=1 and 0<=r['out_tokens']<=32,"Invalid score or length")
        if fixed:
            require(r['out_tokens']==32 and all(k not in r for k in ('em','f1','text')),"Bad timing control")
        else:
            require(0<=r['f1']<=1 and r['em'] in (0,1),"Bad quality")
        if info['cap']:
            require(len(r['token_ids'])==len(r['token_ms'])==r['out_tokens'] and
                    r['token_ms']==sorted(r['token_ms']),"Bad token stream")
        r.update(wait_ms=wait,service_ms=service,
                 arrival_ttft_ms=None if r['ttft_ms'] is None else wait+r['front_ms']+r['ttft_ms'])
    hw = end['hardware']
    require(not info['pmu_errors'] and hw.get('dram_gbs',0)>0 and hw.get('npu_busy_us') is not None
            and hw.get('ccs_busy_pct') is not None, "Missing PMU measurements")
    stats = {k:info[k] for k in ('split','seed','model','placement','cap','load_s','model_bytes')}
    stats.update(workload=w, n=n, qps=n/duration, seconds=duration, **occupancy,
                 concurrent_fraction=mean(r['max_active']>1 for r in rows),
                 dram_gbs=hw['dram_gbs'], dram_gb_request=(hw['read_bytes']+hw['write_bytes'])/1e9/n,
                 gpu_pct=hw['ccs_busy_pct'], npu_pct=hw['npu_busy_us']/10/hw['window_ms'],
                 rss_gib=end['peak_rss_gb'],gpu_mib=end['peak_gpu_gtt_mb'],npu_mib=end['peak_npu_mem_mb'],
                 cpu_cores=hw['cpu_cores'], order=signature([(r['qid'],r['scheduled_s']) for r in rows]),
                 candidates=signature([r['candidate_ids'] for r in rows]),
                 prompts=signature([r['prompt_sha256'] for r in rows]),
                 lengths=signature([r['in_tokens'] for r in rows]),
                 answers=None if fixed else signature([r['text'] for r in rows]))
    for k in ('latency_ms','wait_ms','service_ms','arrival_ttft_ms','ttft_ms','tpot_ms','gen_ms'):
        for p in (50,95,99):
            stats[k[:-3]+'_p'+str(p)] = percentile([r[k] for r in rows],p)
    for k in ('embed_ms','search_ms','rerank_ms','front_ms','wait_front_ms','wait_back_ms','wait_ms',
              'gen_ms','service_ms','latency_ms','in_tokens','out_tokens','recall','em','f1'):
        stats[k] = mean(r[k] for r in rows) if k in rows[0] else None
    last = rows[-1]['arrival_s']
    backlog = sum(r['end_s']>last for r in rows)
    stats.update(realized_qps=n/last if rate else None, at_last_qps=(n-backlog)/last if rate else None,
                 backlog=backlog if rate else None, drain_s=duration-last if rate else None,
                 sustained=int(last/duration>=.95 and backlog/n<=.05) if rate else None)
    return stats


def records(folder, ids=None):
    blocks = [json.loads(s) for s in (folder/'status.ndjson').read_text().splitlines()]
    require(blocks and len({b['key'] for b in blocks})==len(blocks),'Empty or duplicate blocks')
    for block in blocks:
        require(block['code']==0,'Failed process')
        path = folder/(block['key']+'.ndjson')
        lines = [json.loads(line) for line in path.read_text().splitlines()]
        info = lines.pop(0)
        require(info['kind']=='setup' and info['index']==27286,'Wrong setup')
        keys = block['args'][block['args'].index('--workloads')+1:]
        require([x['workload'] for x in lines if x['kind']=='summary']==keys,"Incomplete block")
        rows = []
        for row in lines:
            if row['kind']=='request':
                rows.append(row)
                continue
            w = row['workload']
            require(row['kind']=='summary' and all(r['workload']==w for r in rows),'Wrong boundary')
            stats = summarize(info,row,rows)
            if ids is not None:
                subset = ids[:48] if info['split']=='dev' else ids[48:]
                base,_,rep = w.split('@')[0].partition('*')
                rate = float(base[1:]) if base[0]=='p' else None
                expected = trace(subset,info['seed'],int(rep or 1),rate)
                require(stats['order']==signature(expected), 'Question order or arrivals changed')
            yield dict(campaign=folder.name,**stats),sorted(rows,key=lambda r:r['i'])
            rows = []
        require(not rows, 'Incomplete trial')


def write_csv(path, rows):
    rows = list(rows)
    with path.open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def aggregate(trials):
    groups = defaultdict(list)
    for r in trials:
        groups[tuple(r[k] for k in ('campaign','model','placement','cap','workload'))].append(r)
    for key, rows in sorted(groups.items()):
        out = dict(zip(('campaign','model','placement','cap','workload'),key))
        out.update(trials=len(rows),requests=sum(x['n'] for x in rows))
        for k,v in rows[0].items():
            if k in out or k in ('n','seed','split','order','candidates','prompts','lengths','answers'):
                continue
            vals = [r[k] for r in rows if r[k] is not None]
            op = mean
            if k in ('rss_gib','gpu_mib','npu_mib','outstanding','queue_depth','front_depth','back_depth','generating'):
                op = max
            if k=='sustained':
                op = min
            out[k] = op(vals) if vals else None
        for k in ('latency_p95','qps','backlog'):
            vals = [r[k] for r in rows if r[k] is not None]
            out[k+'_min'] = min(vals) if vals else None
            out[k+'_max'] = max(vals) if vals else None
        yield out
