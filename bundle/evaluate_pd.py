"""Verify an inter-process filesystem KV handoff on a single MetaX C500."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from datetime import datetime, timezone

from run_trial import MANIFEST, digest, gpu_processes, preflight, require, verify_model


BLOCK_SIZE = 16
PREFIX_TOKENS = 129
DECODE_TOKENS = 8
PASSAGE = (
    "The observatory tracks weather across the valley. Each day the team records "
    "wind speed, temperature, and cloud cover. The observations help predict rain. "
)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run_engine(args):
    from vllm import LLM, SamplingParams
    from vllm.config import KVTransferConfig

    packet = json.loads(args.out.read_text(encoding="utf-8"))
    transfer = None
    if args.cache:
        transfer = KVTransferConfig(
            kv_connector="SharedStorageConnector",
            kv_role="kv_both",
            kv_connector_extra_config={"shared_storage_path": str(args.cache)},
        )
    engine = LLM(
        model=str(args.model_dir), tensor_parallel_size=1, dtype="half", enforce_eager=True,
        max_model_len=512, max_num_seqs=1, gpu_memory_utilization=0.15, block_size=BLOCK_SIZE,
        enable_prefix_caching=False, generation_config="vllm", kv_transfer_config=transfer,
    )
    if args.phase == "cold":
        prefix = engine.get_tokenizer().encode(PASSAGE * 8, add_special_tokens=False)[:PREFIX_TOKENS]
    else:
        prefix = packet["prefix"]
    require(len(prefix) == PREFIX_TOKENS, "Unexpected fixture length")
    prompt = prefix + packet.get("first_token", [])
    n = {"cold": DECODE_TOKENS + 1, "prefill": 1, "decode": DECODE_TOKENS}[args.phase]
    params = SamplingParams(temperature=0, max_tokens=n, ignore_eos=True, detokenize=False)
    tokens = list(engine.generate([{"prompt_token_ids": prompt}], params, use_tqdm=False)[0].outputs[0].token_ids)
    require(len(tokens) == n, f"Expected {n} generated tokens in {args.phase}")
    write_json(args.out, {"pid": os.getpid(), "prefix": prefix, "prompt_tokens": len(prompt),
                          "generated_tokens": tokens, "gpu_processes": gpu_processes(os.getpid())})


def run_phase(args, phase, packet, cache=None):
    result = args.out / (phase + ".json")
    write_json(result, packet)
    command = [sys.executable, __file__, "--model-dir", str(args.model_dir), "--out", str(result), "--phase", phase]
    if cache:
        command.extend(["--cache", str(cache)])
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "USE_PRECOMPILED_KERNEL": "1",
           "VLLM_WORKER_MULTIPROC_METHOD": "spawn", "NO_COLOR": "1", "VLLM_LOGGING_LEVEL": "INFO",
           "VLLM_PLUGINS": "metax,metax_A_patch,metax_enhanced_model,metax_enhanced_ops,metax_enhanced_quant_conf"}
    log_file = args.out / (phase + ".log")
    print(f"P/D evaluation: {phase}", flush=True)
    with log_file.open("wb") as log:
        subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=240)
    return json.loads(result.read_text(encoding="utf-8")), log_file.read_text(encoding="utf-8", errors="replace")


def cache_inventory(cache):
    return [{"path": item.relative_to(cache).as_posix(), "bytes": item.stat().st_size, "sha256": digest(item)}
            for item in sorted(cache.rglob("*.safetensors"))]


def validate(args, report, manifest, cache):
    checks = report["checks"]
    model = json.loads((args.model_dir / "config.json").read_text(encoding="utf-8"))
    cold, cold_log = run_phase(args, "cold", {})
    prefill, prefill_log = run_phase(args, "prefill", {"prefix": cold["prefix"]}, cache)
    saved = cache_inventory(cache)
    write_json(args.out / "kv-inventory.json", saved)
    checks["prefill_artifacts"] = {"passed": len(saved) == model["num_hidden_layers"] and
                                  len({Path(item["path"]).parent for item in saved}) == 1 and
                                  all(item["bytes"] > 0 for item in saved),
                                  "layers": len(saved), "bytes": sum(item["bytes"] for item in saved)}
    require(checks["prefill_artifacts"]["passed"], "Producer did not materialize one complete KV cache")
    decode, decode_log = run_phase(args, "decode", {"prefix": cold["prefix"],
                                                   "first_token": prefill["generated_tokens"]}, cache)
    markers = [line for line in decode_log.splitlines() if "External Cache Hit!" in line or "Inject KV cache of" in line]
    hits = re.findall(r"Inject KV cache of (\d+) tokens to the paged memory", decode_log)
    imported = (PREFIX_TOKENS - 1) // BLOCK_SIZE * BLOCK_SIZE
    checks["decode_import"] = {"passed": "External Cache Hit!" in decode_log and hits == [str(imported)] and
                              "External Cache Hit!" not in prefill_log and "External Cache Hit!" not in cold_log and
                              cache_inventory(cache) == saved, "imported_tokens": [int(count) for count in hits],
                              "decode_prompt_tokens": decode["prompt_tokens"], "connector_log": markers}
    split = prefill["generated_tokens"] + decode["generated_tokens"]
    checks["token_parity"] = {"passed": cold["generated_tokens"] == split, "cold": cold["generated_tokens"],
                               "split": split}
    phases = ((cold, cold_log), (prefill, prefill_log), (decode, decode_log))
    checks["gpu_execution"] = {"passed": len({result["pid"] for result, _ in phases}) == len(phases) and
                               all(result["gpu_processes"] and "Platform plugin metax is activated" in log
                                   for result, log in phases),
                               "processes": {name: result["gpu_processes"] for name, (result, _) in
                                             zip(("cold", "prefill", "decode"), phases)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--phase", choices=("cold", "prefill", "decode"), help=argparse.SUPPRESS)
    parser.add_argument("--cache", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.model_dir = args.model_dir.resolve()
    if args.phase:
        run_engine(args)
        return 0

    args.out.mkdir(parents=True, exist_ok=False)
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    report = {"passed": False, "recorded_at": datetime.now(timezone.utc).isoformat(), "checks": {},
              "execution": "single_gpu_sequential_processes", "transport": "local_filesystem",
              "model": manifest["model"], "model_revision": manifest["revision"],
              "sources": {name: digest(MANIFEST.parent / name) for name in
                          ("evaluate_pd.py", "run_trial.py", "evaluate.py", MANIFEST.name)}}
    try:
        report["environment"] = preflight()
        verify_model(args.model_dir, manifest)
        report["checks"]["model_snapshot"] = {"passed": True, "files_verified": len(manifest["files"])}
        with tempfile.TemporaryDirectory(prefix="kv-", dir=args.out) as directory:
            validate(args, report, manifest, Path(directory).resolve())
        report["passed"] = all(check["passed"] for check in report["checks"].values())
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        report["error"] = str(error)
    finally:
        write_json(args.out / "evaluation.json", report)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
