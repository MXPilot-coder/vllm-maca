# vLLM 0.12.0 with Qwen/Qwen3-0.6B on one MetaX C500

[简体中文](README.zh-CN.md)

Pinned vLLM core source is [4fd9d6a85c00ac0186aa9abbeff73fc2ac6c721e](https://github.com/vllm-project/vllm/tree/4fd9d6a85c00ac0186aa9abbeff73fc2ac6c721e). The evaluation model is `Qwen/Qwen3-0.6B` at `c1899de289a04d12100db370d81485cdf75e47ca`.  The service ran in FP16 with vLLM-MetaX 0.12.0 using MACA 3.3.0.15. All 14 checks passed. The engine process allocated 13,140 MiB, including its KV cache reservation.

On one C500, sequential Prefill and Decode processes use vLLM's SharedStorageConnector. Decode imported 128 of 130 prompt tokens and matched the cold greedy output. The transport uses a local filesystem. Cross-device transport and throughput require separate evaluation. [P/D evaluator](evaluate_pd.py) · [P/D evidence](pd-evaluation.json) · [KV file inventory](pd-kv-inventory.json)

[Deployment code](run_trial.py) · [Installer](install.sh.txt) · [Model profile](model-manifest.json) · [Evaluator](evaluate.py) · [Evaluation](EVALUATION.md) · [Raw results](evaluation.json)
