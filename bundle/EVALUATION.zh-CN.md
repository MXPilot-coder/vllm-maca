# vLLM 0.12.0 with Qwen/Qwen3-0.6B · 评测方法

在 Linux x86-64 单张 C500 上使用 MACA 3.3.0.15、已安装的 Python 3.10 和 mcPyTorch 2.8.0。两条固定提示词均使用贪心解码，输出上限 32 token。这里验证接口、服务一致性和 GPU 执行。模型质量、持续吞吐、最小显存和长上下文需额外测试。

在单张 C500 上，先后启动的 Prefill 和 Decode 进程使用 vLLM 的 SharedStorageConnector。Decode 导入了 130 个提示 token 中的 128 个，并与冷运行的贪心输出一致。传输通过本机文件系统，跨卡传输和吞吐量需要独立评测。[P/D 评测脚本](evaluate_pd.py) · [P/D 实测记录](pd-evaluation.json) · [KV 文件清单](pd-kv-inventory.json)

```sh
bash install.sh.txt ./runtime
./runtime/venv/bin/python download_model.py ./model
MACA_HOME=/opt/maca MACA_PATH=/opt/maca ./runtime/venv/bin/python run_trial.py --model-dir ./model --out ./trial
MACA_HOME=/opt/maca MACA_PATH=/opt/maca ./runtime/venv/bin/python evaluate_pd.py --model-dir ./model --out ./pd-trial
```

- `model_snapshot` · 模型和分词器文件的长度及 SHA-256 均与固定清单一致。
- `models` · OpenAI 兼容模型列表返回准确的模型 ID。
- `completion_first` · 算术提示词返回有效文本，且 token 统计自洽。
- `completion_second` · 水果提示词返回有效文本，且 token 统计自洽。
- `stream_consistency` · SSE 与串行请求的文本和结束原因一致，且包含 [DONE]。
- `parallel_consistency` · 两条并发请求分别匹配各自的串行回复。
- `unknown_model` · 未知模型返回结构化 HTTP 404。
- `engine_metrics` · vLLM 引擎报告已生成的 token 数。
- `gpu_execution` · MetaX 平台插件激活，mx-smi 证实本轮 vLLM 进程树实际占用显存。
- `pd_model_snapshot` · KV 交接使用同一份已核验的模型快照。
- `pd_prefill_artifacts` · Prefill 为每一层落盘一份完整的 KV 张量。
- `pd_decode_import` · Decode 向 GPU 分页缓存导入一次已保存的前缀。
- `pd_token_parity` · 拆分路径的贪心 token 序列与冷运行完全相同。
- `pd_gpu_execution` · 冷运行、Prefill 和 Decode 使用各自独立的沐曦 GPU 进程树。

[Test suite](test-suite.json) · [Raw results](evaluation.json)
