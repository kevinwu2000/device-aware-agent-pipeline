"""Offline tests, including regression checks against the immutable NUC measurements."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"scripts"))
from hardware.bounds import Decoder, estimate
from hardware.compact import partition
from hardware.comparisons import (ablation, end_to_end, paired_f1, quantization, speculative, summarize_trials,
                                  validate_pairs)
from hardware.verify import verify
from hardware.summary import contention, read, reference

RAW = ROOT/"results/hardware/raw"


class RoutingTests(unittest.TestCase):
    def test_buckets_cover_all_rows_without_truncation(self):
        rng = np.random.default_rng(291)
        for b in (5, 10):
            for _ in range(100):
                lengths = rng.integers(1, 257, 20)
                groups = list(partition(lengths, b))
                order = np.concatenate([ids for ids, _ in groups])
                np.testing.assert_array_equal(order, np.argsort(lengths, kind="stable"))
                for ids, width in groups:
                    self.assertIn(width, (128, 192, 256))
                    self.assertGreaterEqual(width, lengths[ids].max())
                    self.assertEqual(len(ids), b)

    def test_boundaries_and_ablation(self):
        sizes = [128]*5 + [129]*5 + [192]*5 + [193]*5
        self.assertEqual([w for _,w in partition(sizes)], [128,192,192,256])
        self.assertEqual([w for _,w in partition(sizes, 5, False)], [256]*4)
        for invalid in ([0]*20, [257]*20, [128]*21):
            with self.assertRaises(ValueError):
                list(partition(invalid))

    def test_restore_order_and_reject_invalid_scores(self):
        from hardware.compact import CompactReranker
        class Tokenizer:
            padding_side = "right"
            def __call__(self, queries, texts, **kwargs):
                ids = np.repeat(np.arange(20)[:,None], 256, axis=1)
                return {"attention_mask": np.arange(256) < np.array(texts)[:,None], "input_ids":ids}
        class Model:
            names = ["input_ids","attention_mask"]
            tok = Tokenizer()
            bad = False
            def __init__(self, device, batch, seq):
                self.exec_devices, self.size = "GPU.0", (batch,seq)
            def score(self,*args):
                pass
            def infer(self,data):
                assert data["input_ids"].shape == self.size
                score = data["input_ids"][:, :1].astype("f")
                if self.bad:
                    score[0] = np.nan
                return score
        model = CompactReranker(5, factory=Model)
        passages = list(reversed([70]*5+[130]*5+[160]*5+[220]*5))
        np.testing.assert_array_equal(model.score("Q", passages), np.arange(20))
        guarded = CompactReranker(5, factory=Model, guarded=True)
        for sizes, expected in [([256]*20,[256]), ([128]*5+[256]*15,[128,256,256,256]),
                                ([192]*5+[256]*15,[256])]:
            np.testing.assert_array_equal(guarded.score("Q", sizes),np.arange(20))
            self.assertEqual(guarded.widths, expected)
        Model.bad = True
        with self.assertRaises(ValueError):
            model.score("Q", passages)
        with self.assertRaises(ValueError):
            model.score("Q", passages[:5])

    def test_original_default_and_frozen_policy(self):
        def chosen(*args):
            cmd = [sys.executable,str(ROOT/"scripts/placement.py"),"--scenario","two-client","--show",*args]
            return json.loads(subprocess.check_output(cmd))["chosen_strategy"]
        self.assertEqual(chosen(),"gpu")
        self.assertEqual(chosen("--profile",str(ROOT/"results/phase2/corrected-placement/frozen.json")),
                         "10-short-fixed-raw")
        self.assertEqual(chosen("--strategy","compact5"),"compact5")
        self.assertEqual(chosen("--strategy","guarded"),"guarded")


class ModelTests(unittest.TestCase):
    def test_kv_and_useful_operations(self):
        d = Decoder()
        self.assertEqual(d.kv, 256)
        self.assertEqual(d.linear, 1310195712)
        self.assertEqual(d.work("decode",1,1024,1)["logical_kv_bytes"], 28672*1025)
        self.assertEqual(d.work("prefill",1,1024,1)["logical_kv_bytes"], 28672*1024)
        self.assertEqual(d.work("decode",4,1024,3)["ops"],4*d.work("decode",1,1024,3)["ops"])

    def test_measured_bytes_never_inferred_from_model_size(self):
        r = dict(steps=32,batch=1,length=512,dec=dict(read_bytes=3e9,write_bytes=1e9,window_ms=50))
        result = estimate(r,"decode",80,40,20)
        self.assertEqual(result["stream_ms"],50)
        self.assertEqual(result["effective_gbs"],80)
        self.assertEqual(result["storage_pass_bytes"],640)
        r["mode"]="npu"
        with self.assertRaises(ValueError):
            estimate(r,"decode",80,40,20)

    def test_reject_scrambled_or_duplicate_prompts(self):
        a = [{"sha":str(i)} for i in range(3)]
        for b in [a[::-1], a[:-1], a + a[:1]]:
            with self.assertRaises(ValueError):
                validate_pairs({"first":a,"second":b}, ["sha"])

    def test_paired_bootstrap_uses_question_differences(self):
        scores = [{"f1":v} for v in (0., .1, .6, .9)]
        np.testing.assert_allclose(paired_f1(scores, scores), [0.,0.])
        np.testing.assert_allclose(paired_f1([{"f1":x["f1"]+.1} for x in scores], scores), [.1,.1])

    def test_missing_order_seed_rejected(self):
        with self.assertRaises(ValueError):
            summarize_trials([dict(scenario="sequential",method="gpu",seed=71)])

    def test_string_and_list_execution_device(self):
        from hardware.device import verify_device
        for value in ["NPU", ["NPU.0"], ("NPU",)]:
            verify_device(value,"NPU")
        for value in ["CPU", ["NPU","CPU"], []]:
            with self.assertRaises(RuntimeError):
                verify_device(value,"NPU")


@unittest.skipUnless((RAW/"reference.ndjson").exists(),"optional lab results")
class EvidenceTests(unittest.TestCase):
    def test_controller_calibration(self):
        with tempfile.TemporaryDirectory() as t:
            bw = reference(RAW,Path(t))
            self.assertTrue(0 < bw < 89.6)
        for r in read(RAW/"reference.ndjson"):
            if r["test"] == "copy":
                self.assertLess(abs((r["read_bytes"]+r["write_bytes"])/r["payload_bytes"]-1),.05)

    def test_decode_is_paired_and_deterministic(self):
        with tempfile.TemporaryDirectory() as t:
            contention(RAW,Path(t))

    def test_scale_coverage(self):
        rows = [r for r in read(RAW/"scale.ndjson") if "steps" in r]
        self.assertEqual(len(rows),49)
        for r in rows:
            self.assertEqual(len(r["tokens"]), r["batch"])
            self.assertTrue(all(len(t)==33 for t in r["tokens"]))
            self.assertGreater(r["dec"]["read_bytes"],0)

    def test_measurement_checksums(self):
        files = set()
        for line in (RAW.parent/"SHA256SUMS").read_text().splitlines():
            digest, name = line.split("  ",1)
            path = ROOT/name
            self.assertTrue(path.is_relative_to(RAW))
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest, name)
            files.add(path)
        self.assertEqual(files,{p for p in RAW.rglob("*") if p.is_file() and not p.name.startswith(".")})

    @unittest.skipUnless((RAW/"spec").is_dir(), "optional speculative extension")
    def test_speculative_coverage_and_draft_metrics(self):
        study = speculative(RAW/"spec")
        self.assertEqual(sum(r["n"] for r in study),120)
        for r in study:
            if r["method"]=="ar":
                self.assertEqual(r["matched"], r["n"])
            if r["method"] in ("ar","lookup"):
                self.assertIsNone(r["acceptance"])
            else:
                self.assertTrue(0 <= r["acceptance"] <= 1)
                self.assertGreater(r["draft_ms"],0)

    def test_full_campaign_and_saved_totals(self):
        actual = verify(RAW)
        expected = json.loads((RAW.parent/"tables/verification.json").read_text())
        self.assertEqual(actual, expected)
        self.assertEqual(actual["e2e_requests"],1344)
        self.assertEqual(actual["fixed_length_requests"],288)
        self.assertEqual(actual["reranker_calls"],1344)

    def test_same_export_and_answers_in_independent_trials(self):
        def subset(prefix):
            return {r["model"]: r for r in quantization(RAW, prefix)
                    if r["mode"]=="idle" and r["target"]==1024}
        first, repeat = subset("gpu"), subset("head")
        for name in ("i4scw","i4s128"):
            for key in ("storage","inputs","em","f1"):
                self.assertEqual(first[name][key], repeat[name][key])

    def test_fixed_length_excludes_artificial_answers(self):
        rows = end_to_end(RAW/"fixed-output", fixed=True)
        self.assertEqual(len(rows),9)
        for row in rows:
            self.assertEqual(row["output_tokens"],32)
            self.assertIsNone(row["f1"])
        with self.assertRaises(ValueError):
            end_to_end(RAW/"fixed-output")

    def test_counterbalanced_guard_replays(self):
        for order in ("", "-shared", "-reversed"):
            group = ablation(RAW/f"confirm{order}.ndjson")
            self.assertEqual({r["strategy"] for r in group},{"compact5","guarded","gpu"})
            self.assertTrue(all(r["matched"]==96 and r["max_abs"]==0 for r in group))
            self.assertEqual(next(r["fallbacks"] for r in group if r["strategy"]=="guarded"),3)


if __name__ == "__main__":
    unittest.main()
