"""Single-turn model adapters. Only request text crosses the model boundary."""

import http.client
import json
import os
import re
import socket
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class Reply:
    status: str
    text: Optional[str] = None
    model: Optional[str] = None
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    http_status: Optional[int] = None
    finish_reason: Optional[str] = None


def redact(text):
    if text is None:
        return None
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if key:
        text = text.replace(key, "[REDACTED]")
    return re.sub(r"(?ai)\b(?:bearer\s+|sk-)[\w.+=/-]+", "[REDACTED]", text)


def redact_fields(value):
    """Apply the same display rules to decoded, nested report values."""
    if isinstance(value, dict):
        return {k: redact_fields(v) for k, v in value.items()}
    if isinstance(value, list):
        return [redact_fields(v) for v in value]
    return redact(value) if isinstance(value, str) else value


def _http(connection, path, payload=None, key=None):
    """Return only parsed successes or safe error codes. Never follow redirects."""
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    try:
        body = json.dumps(payload, ensure_ascii=False).encode() if payload is not None else None
        connection.request("POST" if body else "GET", path, body, headers)
        result = connection.getresponse()
        code = result.status
        if code != 200:
            if code in (408, 504):
                status = "timeout"
            elif code == 429:
                status = "rate_limit"
            elif 500 <= code < 600:
                status = "server_error"
            else:
                status = "http_error"
            return Reply(status, http_status=code)
        raw = result.read(2_000_001)
        if len(raw) <= 2_000_000:
            obj = json.loads(raw.decode("utf-8"))
            if isinstance(obj, dict):
                return obj
    except (socket.timeout, TimeoutError):
        return Reply("timeout")
    except (http.client.HTTPException, OSError):
        return Reply("network_error")
    except (ValueError, RecursionError):
        pass
    finally:
        connection.close()
    return Reply("invalid_response")


def _tokens(value):
    return value if type(value) is int and 0 <= value < 2**63 else None


def _parse(data, provider):
    if isinstance(data, Reply):
        return data
    try:
        if provider == "ollama":
            if data.get("done") is not True:
                raise ValueError
            text = data["message"]["content"]
            reason = data.get("done_reason")
            inputs, outputs = data.get("prompt_eval_count"), data.get("eval_count")
        else:
            choice = data["choices"][0]
            text = choice["message"]["content"]
            reason = choice.get("finish_reason")
            usage = data.get("usage") or {}
            inputs, outputs = usage.get("prompt_tokens"), usage.get("completion_tokens")
        model = data["model"]
        if not isinstance(text, str) or not isinstance(model, str) or not model.strip():
            raise ValueError
        # JSON can contain unpaired surrogates, which SQLite cannot store.
        if reason is not None and not isinstance(reason, str):
            raise ValueError
        for field in (text, model, reason or ""):
            field.encode("utf-8")
        return Reply("ok", text, model, _tokens(inputs), _tokens(outputs), 200, reason)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        return Reply("invalid_response", http_status=200)


def _ollama(config):
    def local():
        return http.client.HTTPConnection("127.0.0.1", 11434, timeout=config.timeout)

    tags = _http(local(), "/api/tags")
    if isinstance(tags, Reply) or not isinstance(tags.get("models"), list):
        raise ValueError("无法读取本地 Ollama 模型列表")
    digest = next((m.get("digest") for m in tags["models"]
                   if isinstance(m, dict) and m.get("name") == config.model), None)
    if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError("未找到带摘要的本地版本，请先拉取指定模型")

    def call(prompt):
        data = _http(local(), "/api/chat", {
            "model": config.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": {"temperature": config.temperature, "num_predict": config.max_tokens},
        })
        return _parse(data, "ollama")

    return digest, call


def _openai(config):
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not key or not key.isascii() or not key.isprintable() or " " in key:
        raise ValueError("请在服务端配置有效的 OPENAI_API_KEY")

    def call(prompt):
        connection = http.client.HTTPSConnection("api.openai.com", timeout=config.timeout)
        data = _http(connection, "/v1/chat/completions", {
            "model": config.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": config.temperature,
            "max_completion_tokens": config.max_tokens,
        }, key)
        return _parse(data, "openai")

    return None, call


def connect(config):
    """Resolve a version and return a single-turn callable for this run."""
    if config.provider == "mock":
        return None, lambda prompt: Reply("ok", "-4%", "mock-v1")
    if config.provider == "ollama":
        return _ollama(config)
    if config.provider == "openai":
        return _openai(config)
    raise ValueError("未知模型服务")
