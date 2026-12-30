# vLLM 0.12.0 with Qwen/Qwen3-0.6B · real SSH acceptance

The recipe generated a model deployment profile pinned by SHA-256. The review checked the profile and executable source files against the frozen recipe. The independent HTTP evaluator drove a loopback vLLM-MetaX service on one C500, with tensor parallelism 1, FP16, eager mode and a 2,048-token context configuration. The passing result records 13,140 MiB in the service process tree. All model weights stay in the node cache. `migration.patch` adds the reproducible deployment manifest.

On one C500, sequential Prefill and Decode processes use vLLM's SharedStorageConnector. Decode imported 128 of 130 prompt tokens and matched the cold greedy output. The transport uses a local filesystem. Cross-device transport and throughput require separate evaluation. [P/D evaluator](evaluate_pd.py) · [P/D evidence](pd-evaluation.json) · [KV file inventory](pd-kv-inventory.json)

License source: [https://github.com/vllm-project/vllm/blob/4fd9d6a85c00ac0186aa9abbeff73fc2ac6c721e/LICENSE](https://github.com/vllm-project/vllm/blob/4fd9d6a85c00ac0186aa9abbeff73fc2ac6c721e/LICENSE).
