"""CPU-only tests for the integration. No OpenVINO or network required."""
import copy
import csv
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
import unittest
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from serving.analysis import peaks,percentile,records,signature
from serving.campaign import development, resume_at
from serving.design import screening, select_batch, testing as design_test
from serving.paged import Paged
from serving.policy import freeze,validate,resolve
from serving.queueing import run,trace


class FakeEngine:
    def __init__(self,limit):
        self.limit = limit
        self.active = {}
        self.peak = 0

    def add(self,i,prompt):
        if i in self.active or len(self.active)>=self.limit:
            raise AssertionError("Slot overlap")
        self.active[i] = prompt
        self.peak = max(self.peak,len(self.active))

    def step(self):
        time.sleep(.0005)
        i = max(self.active)
        return [(i,dict(end=time.perf_counter(),answer=self.active.pop(i)))]


class AnswerTests(unittest.TestCase):
    def test_no_dropped_lines_or_stale_answers(self):
        from serving.answer import pipeline,read_config
        self.assertEqual(read_config()['selection'],'i4s128/15')
        def front(q):
            return q+'!', [q]
        def respond(prompt):
            return dict(text=prompt,out_tokens=2,ttft_ms=8.)
        lines = ['{"question":"one","id":"A"}','oops','{"question":"two"}']
        rows = list(pipeline(lines,front,respond))
        self.assertEqual([r['id'] for r in rows],['A',1,2])
        self.assertIn('error',rows[1])
        self.assertEqual((rows[0]['answer'],rows[2]['answer']),('one!','two!'))

    def test_answer_before_end_of_stream(self):
        from threading import Event
        from serving.answer import pipeline
        signal = Event()
        def inputs():
            yield '{"question":"when"}'
            if not signal.wait(2):
                raise TimeoutError('Blocked on the next prompt')
        responses = pipeline(inputs(),lambda q:(q,[]),lambda p:dict(text=p,out_tokens=1,ttft_ms=2))
        self.assertEqual(next(responses)['answer'],'when')
        signal.set()
        self.assertEqual(list(responses),[])


class QueueTests(unittest.TestCase):
    def test_reproducible_arrivals(self):
        a = trace(range(6),22,3,3.0)
        self.assertEqual(a,trace(range(6),22,3,3.0))
        self.assertEqual([k for k,_ in a],[k for k,_ in trace(range(6),22,3)])
        self.assertEqual(sorted(k for k,_ in a),list(sorted(list(range(6))*3)))
        self.assertNotEqual(a,trace(range(6),23,3,3.0))
        for bad in (-1,0,float('nan'),float('inf')):
            with self.assertRaises(ValueError):
                trace([1],4,rate=bad)

    def test_closed_and_poisson_ownership(self):
        for rate in (None,50000):
            for limit in (1,4):
                jobs = trace(range(20),7,rate=rate)
                results = {}
                def finish(q,r):
                    self.assertEqual(r['answer'],q*3)
                    self.assertNotIn(r['i'],results)
                    self.assertAlmostEqual(r['latency_ms'],sum(r[k] for k in
                        ('wait_front_ms','wait_back_ms','front_ms','gen_ms')))
                    results[r['i']] = r
                engine = FakeEngine(limit)
                dt = run(jobs,8,lambda q:dict(prompt=q*3),engine,finish,2)
                self.assertEqual(len(results),20)
                self.assertLessEqual(engine.peak,limit)
                self.assertAlmostEqual(dt,max(r['end_s'] for r in results.values()))
                if rate is None:
                    self.assertLessEqual(peaks(results.values())['outstanding'],8)
                else:
                    for i,r in results.items():
                        self.assertAlmostEqual(r['arrival_s'],jobs[i][1],6)

    def test_failure_propagates(self):
        def fail(q):
            raise RuntimeError("Offline")
        with self.assertRaisesRegex(RuntimeError,'Offline'):
            run(trace([1,2],3),1,fail,FakeEngine(1),None)
        class Bad(FakeEngine):
            def step(self):
                raise RuntimeError("Back")
        with self.assertRaisesRegex(RuntimeError,'Back'):
            run(trace([1,2],3),2,lambda q:dict(prompt=q),Bad(1),None)

    def test_depth_and_interpolation(self):
        rows = [dict(arrival_s=a,front_start_s=b,ready_s=c,admit_s=d,end_s=e)
                for a,b,c,d,e in [(0,0,1,1,3),(0,1,2,3,4),(2,2,3,4,5)]]
        self.assertEqual(peaks(rows),dict(outstanding=3,front_depth=1,back_depth=1,generating=1,queue_depth=1))
        self.assertAlmostEqual(percentile([0,10,20],95),19)
        self.assertIsNone(percentile([None],50))


class PagedTests(unittest.TestCase):
    def test_prompt_wrapper(self):
        e = Paged.__new__(Paged)
        e.active, e.serial, e.fixed, e.limit = {},0,True,2
        e.tok = SimpleNamespace(
            apply_chat_template=lambda history,add_generation_prompt:
                'wrapped:'+history[0]['content'] if add_generation_prompt else '',
            encode=lambda text,add_special_tokens:SimpleNamespace(input_ids=(text,add_special_tokens)))
        e.g = SimpleNamespace(GenerationConfig=lambda **kw:kw)
        e.pipe = SimpleNamespace(add_request=lambda serial,tokens,config:(serial,tokens))
        e.add(5,'my prompt')
        self.assertEqual(e.active[5]['tokens'],('wrapped:my prompt',False))
        with self.assertRaises(ValueError):
            e.add(5,'duplicate')

    def test_reject_changed_inputs(self):
        f = dict(selected='i4s128/15')
        rows = [dict(placement=p,cap=b,workload=w,seed=s,split='dev',model=m,order='trace',
                     prompts='hash',lengths='tokens',qps=3.5,latency_p95=500,recall=.85,
                     rss_gib=3,f1=.4) for s,m,p,b,ws in screening(f)['blocks'] for w in ws]
        self.assertEqual(len(select_batch(f,rows)['choices']),6)
        next(r for r in rows if r['cap']==4)['lengths'] = 'missing-template'
        with self.assertRaisesRegex(ValueError,'formatting'):
            select_batch(f,rows)

    def test_read_each_handle_own_stream(self):
        class Handle:
            def __init__(self,tokens):
                self.tokens = tokens
            def can_read(self):
                return bool(self.tokens)
            def read(self):
                return {0:SimpleNamespace(generated_ids=self.tokens.pop(0))}
            def get_status(self):
                return 'done'
        e = Paged.__new__(Paged)
        e.pipe = SimpleNamespace(step=lambda:None,has_non_finished_requests=lambda:False)
        e.tok = SimpleNamespace(decode=lambda ids,**kw:' '.join(map(str,ids)))
        e.g = SimpleNamespace(GenerationStatus=SimpleNamespace(FINISHED='done',RUNNING='running'))
        e.active = {i:dict(start=time.perf_counter(),handle=Handle(t),ids=[],times=[],
                           tokens=SimpleNamespace(shape=(1,8))) for i,t in [(6,[[7],[8]]),(8,[[10]])]}
        r = dict(e.step())
        self.assertEqual(r[6]['text'],'7 8')
        self.assertEqual(r[8]['out_tokens'],1)
        self.assertIsNone(r[8]['tpot_ms'])
        self.assertFalse(e.active)
        with self.assertRaises(RuntimeError):
            e.step()


def example():
    return [dict(model=m,placement=p,seed=s,workload=w,cap=b,split='dev',order='trace',candidates='cand',
                 qps=3.5 if m=='deployed' else 4,latency_p95={'deployed':500,'i4s128':400,'i4full128':340}[m] *
                 {'gpu':1,'15':.965,'10':1.02}[p],f1={'deployed':.25,'i4s128':.51,'i4full128':.47}[m],
                 recall=.85,rss_gib=4) for s,m,p,b,ws in development() for w in ws]


class SelectionTests(unittest.TestCase):
    def test_fixed_beats_fast_low_quality(self):
        rows = example()
        f = freeze(rows)
        self.assertEqual(f['selected'],'i4s128/15')
        self.assertEqual(len(screening(f)['blocks']),16)
        for r in rows:
            if r['placement']=='15' and r['seed']==102:
                r['latency_p95'] /= .965
        self.assertEqual(freeze(rows)['selected'],'i4s128/gpu')
        for r in rows:
            if r['model']=='i4s128':
                r['rss_gib'] = 5.2
        with self.assertRaises(ValueError):
            freeze(rows)

    def test_gates_and_trace_pairing(self):
        rows = example()
        frozen = freeze(rows)
        for key, bad in [('order','no'),('candidates','no'),('split','test')]:
            copyrows = copy.deepcopy(rows)
            copyrows[0][key] = bad
            with self.assertRaises(ValueError):
                freeze(copyrows)
        with self.assertRaises(ValueError):
            freeze(rows[:-1])
        held = [dict(x,seed=seed,split='test') for seed in (201,202,203) for x in rows if x['seed']==101]
        self.assertTrue(validate(held,frozen)['accepted'])
        for r in held:
            if r['placement']=='15':
                r['recall'] = .7
        self.assertFalse(validate(held,frozen)['accepted'])
        self.assertEqual(frozen['selected'],'i4s128/15')

    def test_policy_and_primary_cells(self):
        profile = json.loads((ROOT/'results/phase2/corrected-placement/frozen.json').read_text())
        self.assertEqual(resolve('x/policy','c1'),'x/15')
        self.assertEqual(resolve('x/policy','c2'),'x/10')
        self.assertEqual(profile['frozen_policy'],{'sequential':'5-short-adaptive-raw','two-client':'10-short-fixed-raw'})
        f = freeze(example())
        b = dict(selected=dict(placement='15',cap=4,wait=0),rates=[3,4,5])
        plan = design_test(f,b)
        self.assertEqual(plan,design_test(f,b))
        for seed in (201,202,203):
            blocks = [x for x in plan['blocks'] if x[0]==seed]
            self.assertIn([seed,'deployed','policy',0,['c2']],blocks)
            for cap in (0,1,4):
                self.assertTrue(any(m=='i4s128' and p=='15' and c==cap and
                                    {'p3*2','p4*2','p5*2','f8','c8'}<=set(w)
                                    for _,m,p,c,w in blocks))


class EvidenceTests(unittest.TestCase):
    archive = ROOT / 'results/integrated'

    def test_raw_archive_integrity(self):
        paths = set()
        for line in (self.archive / 'SHA256SUMS').read_text().splitlines():
            digest, rel = line.split('  ', 1)
            path = ROOT / rel
            self.assertTrue(path.is_relative_to(self.archive / 'raw'))
            self.assertNotIn(path, paths)
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest, rel)
            paths.add(path)
        self.assertEqual(len(paths), 248)
        self.assertEqual(paths, {p for p in (self.archive / 'raw').rglob('*')
                                 if p.is_file() and p.name != '.DS_Store'})

    def test_resume_requires_complete_matching_prefix(self):
        raw = self.archive / 'raw'
        plan = json.loads((raw / 'capacity.json').read_text())
        first = (raw / 'capacity/status.ndjson').read_text().splitlines()[0]
        key = json.loads(first)['key']
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'ids.json').write_bytes((raw / 'ids.json').read_bytes())
            out = root / 'capacity'
            out.mkdir()
            status = out / 'status.ndjson'
            status.write_text(first + '\n')
            trial = out / (key + '.ndjson')
            trial.write_bytes((raw / 'capacity' / trial.name).read_bytes())
            def checkpoint():
                return resume_at(root, 'capacity', plan['split'], plan['blocks'])
            self.assertEqual(checkpoint(), 1)
            changed = copy.deepcopy(plan['blocks'])
            changed[0][0] += 1
            with self.assertRaisesRegex(ValueError, 'Wrong earlier plan'):
                resume_at(root, 'capacity', 'test', changed)
            trial.write_text('\n'.join(trial.read_text().splitlines()[:-1]))
            with self.assertRaisesRegex(ValueError, 'Incomplete block'):
                checkpoint()
            status.write_text(json.dumps(dict(json.loads(first), code=1)) + '\n')
            with self.assertRaisesRegex(ValueError, 'Incomplete earlier block'):
                checkpoint()

    def test_rebuild_decision_and_load_limits(self):
        from serving.report import reduce
        with TemporaryDirectory() as folder:
            out = Path(folder)
            report = reduce(self.archive / 'raw', out)
            self.assertEqual((report['requests'], report['windows']), (36576, 303))
            self.assertEqual(sum(x['blocks'] for x in report['campaigns'].values()), 106)
            self.assertEqual(report['qa_replay'], dict(n=96, rankings=96, answers=96, lengths=96))
            self.assertEqual(report['decision']['recommendation'], 'i4s128/15')
            self.assertTrue(report['decision']['accepted'])
            self.assertLessEqual(max(report['decision']['vs_gpu']), .98)
            self.assertFalse(report['batch_check']['eligible'])
            self.assertLess(report['batch_check']['f1_delta_vs_group_gpu'], -.02)
            self.assertEqual((out / 'agreement.csv').read_text(),
                             (self.archive / 'tables/agreement.csv').read_text())
            with (out / 'trials.csv').open() as f:
                capacity = [r for r in csv.DictReader(f) if r['campaign'] == 'capacity']
            self.assertEqual(len(capacity), 12)
            for load, passes in [('p3.8*6', 3), ('p4.3*6', 3), ('p4.7*6', 1), ('p5.2*6', 0)]:
                rows = [r for r in capacity if r['workload'] == load]
                self.assertEqual(len(rows), 3)
                self.assertEqual(sum(int(r['sustained']) for r in rows), passes)


if __name__=='__main__':
    unittest.main()
