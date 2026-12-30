# vLLM · MetaX C500

[English](README.md) · [简体中文](README.zh-CN.md) · [Evaluation and replay](bundle/EVALUATION.md) · [MXPilot](https://github.com/MXPilot-coder/mxpilot)

**Serving and KV reuse over shared storage**

Two sequential processes share one GPU. Decode reused 128 of 130 prompt tokens. Cross-device transport is untested.

> Historical experiment. This release is outside the audited E2/E3 count.

## Check your copy

Install Git and Python 3.10 or later. Verification after cloning works offline without a model or GPU.

```bash
git clone https://github.com/MXPilot-coder/vllm-maca.git
cd vllm-maca
python3 -IB verify.py
```

An `OK` line confirms the file checksums. This command does not run inference.

## Follow the experiment

|Task|Files|
|---|---|
|Implementation and replay inputs|[migration.patch](bundle/migration.patch) · [run_trial.py](bundle/run_trial.py) · [pd-kv-inventory.json](bundle/pd-kv-inventory.json) · [model-manifest.json](bundle/model-manifest.json)|
|Inputs and criteria|[test-suite.json](bundle/test-suite.json) · [EVALUATION.md](bundle/EVALUATION.md)|
|Evaluator|[evaluate.py](bundle/evaluate.py)|
|Saved result|[pd-evaluation.json](bundle/pd-evaluation.json)|
|Experiment notes|[README.md](bundle/README.md) · [release.json](release.json)|

## Replay on MetaX hardware

From the project directory, copy the bundle before replay so the saved evidence stays intact. Use Bash and an unused destination.

```bash
work=$(mktemp -d)
cp -R bundle "$work/run" && cd "$work/run"
```

In this copy, follow [the evaluation guide](bundle/EVALUATION.md) to prepare the toolchain, dependencies and pinned inputs, then run the documented commands. Treat the copy as the delivery root. Obtain required external weights and vendor SDKs separately.

Upstream · [vllm-project/vllm @ 4fd9d6a85c00](https://github.com/vllm-project/vllm/tree/4fd9d6a85c00ac0186aa9abbeff73fc2ac6c721e) · [Apache-2.0](bundle/LICENSE)
