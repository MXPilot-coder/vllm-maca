# 单张沐曦 C500 部署 vLLM 0.12.0 with Qwen/Qwen3-0.6B

[English](README.md)

vLLM 主体源码固定为 [4fd9d6a85c00ac0186aa9abbeff73fc2ac6c721e](https://github.com/vllm-project/vllm/tree/4fd9d6a85c00ac0186aa9abbeff73fc2ac6c721e)。评测模型为 `Qwen/Qwen3-0.6B`，版本 `c1899de289a04d12100db370d81485cdf75e47ca`。服务在 MACA 3.3.0.15 和 vLLM-MetaX 0.12.0 上以 FP16 运行。14 项验收全部通过，引擎进程占用 13,140 MiB，含 KV 缓存预留。

在单张 C500 上，先后启动的 Prefill 和 Decode 进程使用 vLLM 的 SharedStorageConnector。Decode 导入了 130 个提示 token 中的 128 个，并与冷运行的贪心输出一致。传输通过本机文件系统，跨卡传输和吞吐量需要独立评测。[P/D 评测脚本](evaluate_pd.py) · [P/D 实测记录](pd-evaluation.json) · [KV 文件清单](pd-kv-inventory.json)

[部署代码](run_trial.py) · [安装脚本](install.sh.txt) · [模型清单](model-manifest.json) · [评测脚本](evaluate.py) · [评测说明](EVALUATION.zh-CN.md) · [原始结果](evaluation.json)
