"""Exercise a pinned model over the single-GPU vLLM HTTP interface."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


MODEL = json.loads(Path(__file__).with_name("model-manifest.json").read_text(encoding="utf-8"))["model"]
CHAT = "/v1/chat/completions"
PROMPTS = ("What is 2 + 2? Give a short answer.", "Name one fruit. Give a short answer.")
MAX_TOKENS = 32


def require(condition, message):
    if not condition:
        raise ValueError(message)


def request(origin, route, body=None):
    data = None if body is None else json.dumps(body, ensure_ascii=False).encode()
    headers = {} if data is None else {"Content-Type": "application/json"}
    return urlopen(Request(origin + route, data=data, headers=headers), timeout=60)


def body_for(prompt):
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
            "temperature": 0, "max_tokens": MAX_TOKENS}
    if MODEL.startswith("Qwen/Qwen3-"):
        body["chat_template_kwargs"] = {"enable_thinking": False}
    return body


def models(origin):
    with request(origin, "/v1/models") as response:
        ids = [row["id"] for row in json.load(response)["data"]]
    require(ids == [MODEL], f"Unexpected advertised model IDs: {ids}")
    return {"model_ids": ids}


def completion(origin, prompt):
    start = time.monotonic()
    with request(origin, CHAT, body_for(prompt)) as response:
        payload = json.load(response)
    choice, = payload["choices"]
    message = choice["message"]
    output = message["content"]
    reason = choice["finish_reason"]
    usage = payload["usage"]
    provided, generated, total = (usage[key] for key in ("prompt_tokens", "completion_tokens", "total_tokens"))
    require(payload["model"] == MODEL and message["role"] == "assistant", "Unexpected model or role")
    require(isinstance(output, str) and output.strip(), "Empty completion")
    require(reason in ("stop", "length"), "Invalid finish reason")
    require(provided > 0 and 0 < generated <= MAX_TOKENS and provided + generated == total, "Invalid token counts")
    return {"output": output, "finish_reason": reason, "usage": usage,
            "latency_ms": round((time.monotonic() - start) * 1000, 3)}


def stream(origin, expected):
    start = time.monotonic()
    pieces = []
    finishes = []
    first_ms = None
    done = False
    with request(origin, CHAT, {**body_for(PROMPTS[0]), "stream": True}) as response:
        require(response.headers.get_content_type() == "text/event-stream", "Missing SSE content type")
        for line in response:
            if not line.startswith(b"data:"):
                continue
            event = line[5:].strip()
            if event == b"[DONE]":
                done = True
                break
            chunk = json.loads(event)
            require(chunk["model"] == MODEL, "Unexpected stream model")
            for choice in chunk["choices"]:
                delta = choice["delta"].get("content")
                if delta:
                    require(not finishes, "Text arrived after finish")
                    if first_ms is None:
                        first_ms = round((time.monotonic() - start) * 1000, 3)
                    pieces.append(delta)
                if choice["finish_reason"] is not None:
                    finishes.append(choice["finish_reason"])
    output = "".join(pieces)
    require(done and output == expected["output"] and finishes == [expected["finish_reason"]],
            "SSE text or finish differs from the reference request")
    return {"output": output, "finish_reason": finishes[0], "first_text_ms": first_ms, "done": done}


def parallel(origin, serial):
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda prompt: completion(origin, prompt), PROMPTS))
    for actual, expected in zip(results, serial):
        require(actual["output"] == expected["output"], "Concurrent output differs from the serial reference")
    return {"results": results}


def unknown_model(origin):
    try:
        with request(origin, CHAT, {**body_for(PROMPTS[0]), "model": "invalid-model"}):
            raise ValueError("Unknown model request succeeded")
    except HTTPError as error:
        with error:
            payload = json.load(error)
            detail = payload.get("error", payload)
            require(error.code == 404 and bool(detail.get("message")), "Expected structured HTTP 404")
            return {"status": error.code, "message": detail["message"]}


def engine_metrics(origin):
    with request(origin, "/metrics") as response:
        samples = [float(line.rsplit(None, 1)[-1]) for line in response.read().decode().splitlines()
                   if line.startswith("vllm:generation_tokens_total{")]
    require(sum(samples) > 0, "No generated tokens reported")
    return {"generated_tokens": int(sum(samples))}


def evaluate(origin):
    checks = {}

    def record(name, callback, *args):
        try:
            checks[name] = {"passed": True, **callback(origin, *args)}
        except (ValueError, TypeError, KeyError, AttributeError, OSError, URLError) as error:
            checks[name] = {"passed": False, "error": f"{type(error).__name__}: {error}"}
        return checks[name]

    record("models", models)
    first = record("completion_first", completion, PROMPTS[0])
    second = record("completion_second", completion, PROMPTS[1])
    if first["passed"]:
        record("stream_consistency", stream, first)
    else:
        checks["stream_consistency"] = {"passed": False, "error": "Serial reference failed"}
    if first["passed"] and second["passed"]:
        record("parallel_consistency", parallel, (first, second))
    else:
        checks["parallel_consistency"] = {"passed": False, "error": "Serial reference failed"}
    record("unknown_model", unknown_model)
    record("engine_metrics", engine_metrics)
    return {"recorded_at": datetime.now(timezone.utc).isoformat(), "checks": checks,
            "passed": all(row["passed"] for row in checks.values())}
