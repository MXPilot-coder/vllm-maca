# vLLM 0.12.0 with Qwen/Qwen3-0.6B · Evaluation

Run on Linux x86-64 with one C500, MACA 3.3.0.15, Python 3.10 and mcPyTorch 2.8.0. The two fixed prompts use greedy decoding and a 32-token output cap. The checks cover API behavior, serving consistency and GPU execution. Model quality, sustained throughput, minimum VRAM and long context require separate tests.

On one C500, sequential Prefill and Decode processes use vLLM's SharedStorageConnector. Decode imported 128 of 130 prompt tokens and matched the cold greedy output. The transport uses a local filesystem. Cross-device transport and throughput require separate evaluation. [P/D evaluator](evaluate_pd.py) · [P/D evidence](pd-evaluation.json) · [KV file inventory](pd-kv-inventory.json)

```sh
bash install.sh.txt ./runtime
./runtime/venv/bin/python download_model.py ./model
MACA_HOME=/opt/maca MACA_PATH=/opt/maca ./runtime/venv/bin/python run_trial.py --model-dir ./model --out ./trial
MACA_HOME=/opt/maca MACA_PATH=/opt/maca ./runtime/venv/bin/python evaluate_pd.py --model-dir ./model --out ./pd-trial
```

- `model_snapshot` · All pinned model and tokenizer file sizes and SHA-256 hashes match.
- `models` · The OpenAI-compatible model list returns the exact model ID.
- `completion_first` · The arithmetic prompt returns valid chat text and coherent token accounting.
- `completion_second` · The fruit prompt returns valid chat text and coherent token accounting.
- `stream_consistency` · SSE matches serial text and finish reason, with a [DONE] event.
- `parallel_consistency` · Two simultaneous requests match their respective serial replies.
- `unknown_model` · An unknown model returns a structured HTTP 404.
- `engine_metrics` · The vLLM engine reports generated tokens.
- `gpu_execution` · The MetaX platform plugin initializes and mx-smi attributes VRAM to this vLLM process tree.
- `pd_model_snapshot` · The same pinned model is verified before the KV trial.
- `pd_prefill_artifacts` · Prefill writes one complete set of per-layer KV tensors.
- `pd_decode_import` · Decode imports the saved prefix into paged GPU cache exactly once.
- `pd_token_parity` · The split path produces the exact cold greedy token sequence.
- `pd_gpu_execution` · Cold, Prefill and Decode use independent MetaX GPU process trees.

[Test suite](test-suite.json) · [Raw results](evaluation.json)
