"""Create immutable plans, then execute or resume one run at a time."""

import re
import time
from dataclasses import dataclass, fields, replace

from . import providers, storage
from .baseline import load_baseline
from .providers import redact

RETRYABLE = {"timeout", "rate_limit", "server_error", "network_error"}


@dataclass(frozen=True)
class Config:
    provider: str = "mock"
    model: str = "mock-v1"
    temperature: float = 0
    max_tokens: int = 128
    timeout: float = 30
    max_retries: int = 2
    max_calls: int = 200
    max_input_chars: int = 4096
    rpm: int = 0

    def validate(self):
        if not (0 <= self.temperature <= 2 and 0 < self.timeout <= 600
                and 1 <= self.max_tokens <= 32768 and 0 <= self.max_retries <= 10
                and 1 <= self.max_calls <= 100000 and 1 <= self.max_input_chars <= 100000
                and (0 if self.provider == "mock" else 1) <= self.rpm <= 60000):
            raise ValueError("生成参数或调用限制超出范围")
        if self.provider == "mock" and self.model != "mock-v1":
            raise ValueError("模拟服务仅支持 mock-v1")
        if self.provider == "ollama" and (":" not in self.model or self.model.endswith(":latest")):
            raise ValueError("请指定本地模型版本标签")
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._:/-]{0,159}", self.model) or (
                redact(self.model) != self.model):
            raise ValueError("无效模型版本")


def start(db, run_id, config, *, question=None, language=None, rounds=1, stop_after=None):
    config.validate()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,79}", run_id) or redact(run_id) != run_id:
        raise ValueError("无效运行编号")
    if storage.get_run(db, run_id):
        raise ValueError("运行编号已存在，请使用 resume 或更换编号")
    samples = [s for s in load_baseline()
               if (question is None or s.question_id == question)
               and (language is None or s.input_language == language)]
    if not samples or rounds < 1:
        raise ValueError("没有符合条件的样本或轮数不足")
    if len(samples) * rounds > config.max_calls:
        raise ValueError("计划请求数超过调用上限")
    if any(len(s.request_text) > config.max_input_chars for s in samples):
        raise ValueError("存在超长输入，已取消整批请求")
    if any(redact(s.request_text) != s.request_text for s in samples):
        raise ValueError("输入疑似含密钥，已取消整批请求")
    digest, call = providers.connect(config)
    storage.create_plan(db, run_id, config, digest, samples, rounds)
    return _execute(db, run_id, config, call, stop_after)


def resume(db, run_id, *, stop_after=None):
    stats = storage.progress(db, run_id)
    if stats["finished"] == stats["planned"]:
        return stats
    row = storage.get_run(db, run_id)
    config = Config(**{f.name: row[f.name] for f in fields(Config)})
    config.validate()
    digest, call = providers.connect(config)
    if digest != row["model_digest"]:
        raise ValueError("模型摘要已变化，请恢复原版本或新建运行")
    return _execute(db, run_id, config, call, stop_after)


def _execute(db, run_id, config, call, stop_after):
    stats = storage.progress(db, run_id)
    tasks = storage.pending(db, run_id)
    # Reserve one call for every untouched request, even after a crash.
    spare = config.max_calls - stats["attempts"] - sum(t["tried"] == 0 for t in tasks)
    last_start = stats["last_start"]
    calls = 0
    for task in tasks:
        request_id, prompt, tried = task
        if tried:
            # A killed worker may have sent this call. Never refund it.
            exhausted = tried > config.max_retries or spare <= 0
            storage.recover_attempt(db, request_id, tried, exhausted)
            if exhausted:
                continue
        while True:
            if stop_after is not None and calls >= stop_after:
                return storage.progress(db, run_id)
            interval = 60 / config.rpm if config.rpm else 0
            if tried:
                spare -= 1
                interval = max(interval, min(2 ** (tried - 1), 30))
            if last_start is not None:
                delay = last_start + interval - time.time()
                if delay > 0:
                    time.sleep(delay)
            tried += 1
            calls += 1
            last_start = time.time()
            storage.start_attempt(db, request_id, tried, last_start)
            before = time.monotonic()
            reply = call(prompt)
            elapsed_ms = (time.monotonic() - before) * 1000
            reply = replace(reply, model=redact(reply.model), text=redact(reply.text),
                            finish_reason=redact(reply.finish_reason))
            final = reply.status not in RETRYABLE or tried > config.max_retries or spare <= 0
            storage.finish_attempt(db, request_id, tried, elapsed_ms, reply, final)
            if final:
                break
    return storage.progress(db, run_id)
