"""Recompute all reported results from completed, timestamped serving windows."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from random import Random
from statistics import mean

from serving.check_answer import check
from serving.analysis import aggregate, percentile, records, require, write_csv
from serving.campaign import development
from serving.design import screening,select_batch,testing
from serving.policy import freeze, validate, compare, index
from serving.supplement import complement
from serving.controls import controls
from serving.capacity import longer
from serving.cpu_repeat import plan as repeat_plan
from serving.fixed import design as fixed_design


def paired_quality(base,other):
    require(sorted(base)==sorted(other),'Question IDs differ')
    diffs = [mean(other[q])-mean(base[q]) for q in sorted(base)]
    gen = Random(291)
    draws = sorted(sum(gen.choices(diffs,k=len(diffs)))/len(diffs) for _ in range(10000))
    return dict(questions=len(diffs),delta=mean(diffs),lo=percentile(draws,2.5),hi=percentile(draws,97.5),
                better=sum(d>0 for d in diffs),equal=sum(d==0 for d in diffs),worse=sum(d<0 for d in diffs))


def verify_plan(root,name,plan):
    status = [json.loads(x) for x in (root/name/'status.ndjson').read_text().splitlines()]
    require(len(status)==len(plan['blocks']), 'Partial campaign '+name)
    for blk, (s,m,p,b,ws) in zip(status,plan['blocks']):
        args = blk['args']
        require(args[args.index('--workloads')+1:]==ws, 'Plan/workload mismatch')
        for key,value in dict(seed=s,model=m,placement=p,cap=b,split=plan['split']).items():
            require(args[args.index('--'+key)+1]==str(value),'Plan mismatch '+key)
        with (root/name/(blk['key']+'.ndjson')).open() as f:
            info = json.loads(f.readline())
        require([info[k] for k in ('seed','model','placement','cap','split')]==[s,m,p,b,plan['split']],
                'File mismatch')
        if p=='policy':
            require(info['strategy']=={'c1':'5-short-adaptive-raw','c2':'10-short-fixed-raw'}[ws[0]],
                    'Policy differs from frozen profile')


def reduce(root,out):
    def read(name):
        return json.loads((root/(name+'.json')).read_text())
    ids = read('ids')
    require(len(ids)==len(set(ids))==144,'Cohort overlap')
    frozen,batch = read('frozen'),read('batch')
    plans = dict(matrix=dict(split='dev',blocks=list(development())),
                 screen=screening(frozen),test=testing(frozen,batch),
                 cpu=dict(split='test',blocks=[[201,'deployed','cpu',0,['c1']]]))
    plans['load'] = complement(frozen,batch,plans['test'])
    plans['controls'] = controls(frozen,batch,plans['test'])
    plans['capacity'] = longer(frozen)
    plans['cpu-repeat'] = repeat_plan()
    plans['fixed'] = fixed_design()
    stats, checks, answer, match = [],{},defaultdict(lambda:defaultdict(list)),[]
    hashes, model_hashes, reference = {}, {}, {}
    for name,plan in plans.items():
        if name!='matrix':
            require(plan==read(name),'Frozen plan changed '+name)
        verify_plan(root,name,plan)
        for line in (root/name/'status.ndjson').read_text().splitlines():
            block = json.loads(line)
            with (root/name/(block['key']+'.ndjson')).open() as f:
                metadata = json.loads(f.readline())
            require(model_hashes.setdefault(metadata['model'],metadata['sha256'])==metadata['sha256'],
                    'Model changed within campaign')
        group = []
        # Compare by exact replay index, never by order of completion.
        for r, rows in records(root/name,ids):
            if (name,r['seed'],r['model'],r['placement'],r['cap'],r['workload'])==(
                    'test',201,'i4s128','15',0,'c2'):
                reference = {z['qid']:z for z in rows}
            stats.append(r)
            group.append(r)
            base_key = (r['split'],r['seed'],r['order'])
            if r['placement']!='cpu':
                require(hashes.setdefault(base_key,r['candidates'])==r['candidates'],'Candidate IDs differ')
            key = (r['split'],r['seed'],r['model'],r['placement'],r['cap'],r['workload'])
            require(key not in checks,'Duplicate measurement')
            checks[key] = [(z['qid'],z['top3_ids'],z['prompt_sha256'],z.get('text'),z['in_tokens']) for z in rows]
            if name=='test' and r['workload']=='c1' and r['placement']=='gpu' and r['cap']==0:
                for z in rows:
                    answer[r['model']][z['qid']].append(z['f1'])
        if name=='matrix':
            require(freeze(group)==frozen,'Selection changed')
        if name=='screen':
            require(select_batch(frozen,group)==batch,'Batch selection changed')
    for key,seq in checks.items():
        split,seed,m,p,cap,w = key
        # c1 and c2 have the same permutation as c8, but not the same conditions.
        ref = (split,seed,m,p,0,w.split('@')[0]) if cap else (split,seed,m,'gpu',0,w)
        if ref not in checks or ref==key:
            continue
        pairs = list(zip(seq,checks[ref]))
        require(len(seq)==len(checks[ref]) and all(a[0]==b[0] for a,b in pairs),'Unpaired responses')
        if cap:
            require(all(a[2]==b[2] and a[4]==b[4] for a,b in pairs),'Batch inputs differ')
        match.append(dict(split=split,seed=seed,model=m,placement=p,cap=cap,workload=w,
                          reference='/'.join(map(str,ref[2:])),n=len(seq),
                          rankings=sum(a[1]==b[1] for a,b in pairs),
                          prompts=sum(a[2]==b[2] for a,b in pairs),lengths=sum(a[4]==b[4] for a,b in pairs),
                          texts=None if w[0]=='f' else sum(a[3]==b[3] for a,b in pairs)))
    primary = [r for r in stats if r['campaign']=='test']
    decision = validate(primary,frozen)
    seeds = (201,202,203)
    cells = index(primary,'test',seeds)
    contrasts = {}
    model = frozen['selected'].split('/')[0]
    for m in ('deployed',model):
        for a,b in [('15','gpu'),('10','gpu'),('policy','gpu'),('policy','15')]:
            ratios = compare(cells,m+'/'+a,m+'/'+b,seeds)
            contrasts[m+' '+a+' vs '+b] = dict(by_seed=ratios,mean_pct=100*(mean(ratios)-1))
    quality = {a+' vs '+b:paired_quality(answer[b],answer[a]) for a,b in
               [('i4s128','deployed'),('i4full128','deployed'),('i4full128','i4s128')]}
    parity = check([json.loads(x) for x in (root/'answer/responses.ndjson').read_text().splitlines()],reference)
    require(parity==read('answer/verification') and all(v==96 for v in parity.values()),'Service mismatch')
    batched = [r for r in aggregate(primary) if r['cap']==batch['selected']['cap']
               and r['placement']==batch['selected']['placement'] and r['workload'].startswith('c8')]
    require(len(batched)==1,'Missing independent batching check')
    ref = next(r for r in aggregate(stats) if r['model']==model and r['placement']=='gpu'
               and r['cap']==0 and r['workload']=='c8' and r['campaign'] in ('load','test'))
    delta = batched[0]['f1']-ref['f1']
    quality_gate = dict(f1_delta_vs_group_gpu=delta,recall_delta=batched[0]['recall']-ref['recall'],
                        reference='matched questions, standard grouped GPU, eight clients',
                        eligible=delta>=-.02 and batched[0]['recall']>=ref['recall']-.01 and batched[0]['rss_gib']<=5)
    summary = dict(qa_replay=parity,model_hashes=model_hashes,batch_check=quality_gate,development=48,held_out=96,selected=frozen['selected'],decision=decision,
                   paired_p95=contrasts,paired_f1=quality,windows=len(stats),requests=sum(r['n'] for r in stats),
                   campaigns={name:dict(blocks=len(plan['blocks']),
                                        windows=sum(r['campaign']==name for r in stats),
                                        requests=sum(r['n'] for r in stats if r['campaign']==name))
                              for name,plan in plans.items()})
    out.mkdir(exist_ok=True,parents=True)
    write_csv(out/'trials.csv',stats)
    combined = [dict(x,campaign='cpu') if x['campaign']=='cpu-repeat' else x for x in stats]
    write_csv(out/'summary.csv',aggregate(combined))
    write_csv(out/'agreement.csv',match)
    (out/'verification.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    return summary


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw',type=Path)
    parser.add_argument('tables',type=Path)
    args = parser.parse_args()
    print(json.dumps(reduce(args.raw,args.tables),indent=2))
