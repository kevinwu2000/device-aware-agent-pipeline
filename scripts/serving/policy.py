"""Select once on development and test only the frozen decision on held-out data."""
from statistics import mean
from serving.analysis import require
from serving.trial import EXPORTS

BASE = 'deployed/gpu'
REF = 'i4s128/gpu'
PRIMARY = ('c1','c2')
PLACEMENTS = ('gpu','15','10','policy')


def index(rows, split, seeds):
    cells = {}
    for r in rows:
        if r['workload'] not in PRIMARY or r['cap'] or r['placement']=='cpu':
            continue
        require(r['split']==split and r['seed'] in seeds, 'Wrong split or seed')
        key = (r['model']+'/'+r['placement'],r['workload'],r['seed'])
        require(key not in cells,'Duplicate cell')
        cells[key] = r
    for (name,w,s), row in cells.items():
        for k in ('order','candidates'):
            require(row[k]==cells[BASE,w,s][k], 'Mismatched '+k)
    return cells


def resolve(name, w):
    # The December 14 startup profile, restricted to its closed-loop support.
    if name.endswith('/policy'):
        return name.split('/')[0]+'/'+{'c1':'15','c2':'10'}[w]
    return name


def evaluate(cells, name, seeds):
    model, place = name.split('/')
    def row(c,w,s):
        return cells[(c,w,s) if (c,w,s) in cells else (resolve(c,w),w,s)]
    def avg(c,w,k):
        return mean(row(c,w,s)[k] for s in seeds)
    def paired(control,metric='latency_p95'):
        return [mean(row(name,w,s)[metric]/row(control,w,s)[metric] for w in PRIMARY) for s in seeds]
    reasons = []
    gpu = model+'/gpu'
    for w in PRIMARY:
        if avg(name,w,'recall') < avg(BASE,w,'recall')-.01:
            reasons.append('recall '+w)
        if avg(name,w,'f1') < max(avg(BASE,w,'f1'), avg(REF,w,'f1'))-.02:
            reasons.append('F1 '+w)
        if max(row(name,w,s)['rss_gib'] for s in seeds)>5:
            reasons.append('RSS '+w)
        for control in sorted({BASE,gpu}):
            if avg(name,w,'qps')<.98*avg(control,w,'qps'):
                reasons.append('throughput vs '+control+' '+w)
    if place!='gpu' and max(paired(gpu))>.98:
        reasons.append('split margin')
    return dict(name=name,p95_ratio=mean(paired(BASE)),vs_base=paired(BASE),vs_gpu=paired(gpu),
                qps_ratio=mean(paired(BASE,'qps')),reasons=reasons)


def compare(cells, a, b, seeds):
    return [mean(cells[(a,w,s) if (a,w,s) in cells else (resolve(a,w),w,s)]['latency_p95']/cells[(b,w,s) if (b,w,s) in cells else (resolve(b,w),w,s)]['latency_p95']
                 for w in PRIMARY) for s in seeds]


def freeze(rows):
    seeds = (101,102)
    cells = index(rows,'dev',seeds)
    require(len(cells)==36,'Need all nine development configurations, two workloads and seeds')
    scores = [evaluate(cells,m+'/'+p,seeds) for m in EXPORTS for p in PLACEMENTS]
    eligible = [x for x in scores if not x['reasons'] and not x['name'].endswith('policy')]
    require(eligible,'No eligible fixed comparator. Keep existing profile.')
    fixed = min(eligible,key=lambda x:x['p95_ratio'])['name']
    for x in scores:
        if x['name'].endswith('policy'):
            x['vs_fixed'] = compare(cells,x['name'],fixed,seeds)
            if max(x['vs_fixed'])>.98:
                x['reasons'].append('conditional margin')
    selected = min((x for x in scores if not x['reasons']),key=lambda x:x['p95_ratio'])['name']
    return dict(selected=selected,fixed=fixed,seeds=list(seeds),scores=scores)


def validate(rows, frozen):
    seeds = (201,202,203)
    cells = index(rows,'test',seeds)
    name = frozen['selected']
    result = evaluate(cells,name,seeds)
    if name.endswith('policy'):
        result['vs_fixed'] = compare(cells,name,frozen['fixed'],seeds)
        if max(result['vs_fixed'])>.98:
            result['reasons'].append('conditional margin')
    if name!=BASE and max(result['vs_base'])>.98:
        result['reasons'].append('baseline margin')
    result.update(seeds=list(seeds),accepted=not result['reasons'],
                  recommendation=BASE if result['reasons'] else name)
    return result
