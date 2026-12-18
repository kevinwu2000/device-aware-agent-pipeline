"""Pinned source, explicit weight-only exports, no changes to the deployed model."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import yaml

SOURCE = "Qwen/Qwen2.5-1.5B-Instruct"
REV = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
DRAFT_SOURCE = "Qwen/Qwen2.5-0.5B-Instruct"
DRAFT_REV = "7ae557604adf67be50417f59c2c2f167def9a775"
FORMATS = {"fp16": ["fp16"], "int8": ["int8"]}
for group in (-1, 128, 64):
    for symmetric in (True, False):
        name = f"i4{'s' if symmetric else 'a'}{group if group > 0 else 'cw'}"
        FORMATS[name] = ["int4", "--ratio", "1.0", "--group-size", str(group)]
        if symmetric:
            FORMATS[name].append("--sym")

BASES = tuple(FORMATS)
FORMATS["i4full"] = [*FORMATS["i4scw"], "--all-layers"]
FORMATS["i4full128"] = [*FORMATS["i4s128"], "--all-layers"]
ROOT = Path(__file__).resolve().parents[2]
CFG = yaml.safe_load((ROOT / "config.yaml").read_text())


def weights(name):
    base = Path(CFG["paths"]["models"])
    if name == "deployed":
        return base / CFG["models"]["llm"]
    if name not in FORMATS:
        raise ValueError(name)
    return base / ("qwen25_15b_" + REV[:8]) / name


def draft_weights():
    return Path(CFG["paths"]["models"]) / ("qwen25_05b_" + DRAFT_REV[:8]) / "i4full128"


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--draft", action="store_true", help="export the 0.5B draft using i4full128")
    p.add_argument("names", nargs="+", choices=list(FORMATS))
    a = p.parse_args()
    os.environ["HF_HOME"] = CFG["paths"]["hf_home"]
    from huggingface_hub import snapshot_download
    if a.draft and a.names != ["i4full128"]:
        p.error("use --draft i4full128")
    source, rev = (DRAFT_SOURCE,DRAFT_REV) if a.draft else (SOURCE,REV)
    src = Path(snapshot_download(source, revision=rev, ignore_patterns=["*.md", ".gitattributes"]))
    src_hash = digest(src / "model.safetensors")
    for name in a.names:
        out = draft_weights() if a.draft else weights(name)
        done = out / "export.json"
        if done.exists():
            prev = json.loads(done.read_text())
            if (prev["source_sha256"] != src_hash or prev["args"] != FORMATS[name]
                    or prev["weights_sha256"] != digest(out / "openvino_model.bin")):
                raise ValueError(f"Conflicting export in {out}")
            print("verified", name, flush=True)
            continue
        if shutil.disk_usage(out.parents[1]).free < 10 * 2**30:
            raise RuntimeError("Insufficient disk headroom")
        out.mkdir(exist_ok=False, parents=True)
        cmd = [sys.executable, str(Path(sys.executable).with_name("optimum-cli")), "export",
               "openvino", "-m", str(src), "--task", "text-generation-with-past",
               "--weight-format", *FORMATS[name], str(out)]
        print("export", name, flush=True)
        t = time.monotonic()
        subprocess.run(cmd, check=True, env=dict(os.environ, HF_HUB_OFFLINE="1"))
        for suffix in ("model", "tokenizer", "detokenizer"):
            for extension in ("xml", "bin"):
                if not (out / f"openvino_{suffix}.{extension}").stat().st_size:
                    raise ValueError("Empty export")
        meta = dict(source=source, revision=rev, source_sha256=src_hash, args=FORMATS[name],
                    weights_sha256=digest(out / "openvino_model.bin"), seconds=time.monotonic() - t)
        done.write_text(json.dumps(meta, indent=2) + "\n")
        print("done", name, meta, flush=True)


if __name__ == "__main__":
    main()
