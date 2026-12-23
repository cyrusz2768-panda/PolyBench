"""Offline scoring and traceable reports. No provider connection is needed."""

import re
from dataclasses import asdict
from decimal import Decimal

from . import storage
from .baseline import load_baseline
from .dataset import DATASET_VERSION, LANGUAGES
from .experiments import expand
from .metrics import Case, aggregate
from .providers import redact
from .scoring import SCORING_VERSION, Judgment, Score, judge

ERRORS = {
    "wrong_answer": "答案错误", "wrong_language": "语言错误", "format_violation": "格式违规",
    "divergent": "答案分歧", "unparseable": "解析失败", "request_failed": "请求失败",
    "needs_review": "待复核",
}
REVIEW_LANGUAGES = (*LANGUAGES, "other", "unknown")


def review(db, run_id, request_id, language, format_ok, percent, reason):
    reason = reason.strip()
    if not reason or redact(reason) != reason:
        raise ValueError("请填写不含敏感信息的复核依据")
    if language not in REVIEW_LANGUAGES or type(format_ok) is not bool:
        raise ValueError("需要复核语言与格式判定")
    if percent is not None and not re.fullmatch(r"[+-]?[0-9]+(?:\.[0-9]+)?", percent):
        raise ValueError("请用带方向的十进制数表示百分比，例如 -4")
    storage.add_review(db, run_id, request_id, SCORING_VERSION, language, format_ok, percent, reason)


def _evaluate(row, index, reviews):
    key = (row["mode"], row["question_id"], row["input_language"], row["target_language"])
    sample = index.get(key)
    if (not sample or row["question_sha256"] != sample.question_sha256
            or row["task"] != sample.task or row["input_text"] != sample.request_text):
        raise ValueError(f"请求 {row['request_id']} 与当前题库或实验输入不匹配")
    if row["status"] is None or (row["status"] == "ok" and row["output_text"] is None):
        return Case(row, Judgment(Score("pending", None, None, None), None))
    response = row["output_text"] if row["status"] == "ok" else None
    automatic = judge(sample, response)
    history = reviews.get((row["request_id"], row["attempt_no"]), [])
    if history:
        return Case(row, judge(sample, response, history[-1]), history, automatic)
    return Case(row, automatic)


def _decision(decision):
    fields = asdict(decision.score)
    value = fields["normalized"]
    if isinstance(value, Decimal):
        # Avoid rounding through floats and give equivalent percentages the same spelling.
        text = format(value, "f") if value else "0"
        fields["normalized"] = text.rstrip("0").rstrip(".") if "." in text else text
    return {**fields, "format_ok": decision.format_ok, "language": decision.language}


def _case_record(case):
    fields = ("request_id", "attempt_no", "attempts", "question_id", "question_sha256", "task", "round_no",
              "mode", "input_language", "target_language", "finish_reason", "elapsed_ms",
              "input_tokens", "output_tokens")
    record = {key: case.row[key] for key in fields}
    record.update(_decision(case.decision), arm=case.arm, group=case.group,
                  request_status=case.row["status"], errors=case.errors)
    if case.reviews:
        record.update(automatic=_decision(case.automatic), reviews=case.reviews)
    return record


def evaluate(db, run_id):
    run = storage.get_run(db, run_id)
    if not run:
        raise ValueError("找不到本次运行")
    if run["dataset_version"] != DATASET_VERSION:
        raise ValueError("运行与题库版本不匹配")
    index = {(s.mode, s.question_id, s.input_language, s.target_language): s
             for s in expand(load_baseline(), "all")}
    reviews = storage.reviews(db, run_id, SCORING_VERSION)
    cases = [_evaluate(dict(row), index, reviews) for row in storage.evaluation_rows(db, run_id)]
    models = {c.row["actual_model"] for c in cases if c.row["status"] == "ok"}
    if len(models) > 1:
        raise ValueError("同一运行返回了不同的实际模型版本，无法合并判分")
    return run, next(iter(models), None), cases, aggregate(cases)


def build(db, run_id):
    run, actual_model, cases, metrics = evaluate(db, run_id)
    archive = {name: [] for name in ERRORS}
    for case in cases:
        for error in case.errors:
            archive[error].append(case.row["request_id"])
    return {"run": dict(run), "actual_model": actual_model,
            "scoring_version": SCORING_VERSION, **metrics, "archive": archive,
            "cases": [_case_record(c) for c in cases]}


def _rate(metric):
    n, d = metric["numerator"], metric["denominator"]
    return f"{n}/{d} ({metric['value']:.1%})" if d else "无数据 (0/0)"


def _tokens(metric):
    if metric["total"] is None:
        return "无数据"
    return f"{metric['total']}（已报 {metric['reported']} 条）"


def _label(row):
    mode = {"base": "基础", "switch": "切换", "mixed": "混合"}[row["mode"]]
    return mode + {"base": "", "control": "对照", "treatment": "实验"}[row["arm"]]


def render(report):
    run = report["run"]
    model = report["actual_model"] or run["model"]
    yield (f"{run['run_id']} · {run['provider']}/{model} · 题库 {run['dataset_version']} · "
           f"判分 {report['scoring_version']} · 温度 {run['temperature']} · 输出上限 {run['max_tokens']}")
    for row in report["rounds"]:
        latency = row["latency_ms"]
        ms = (f"{latency['value']:.3f} ms（{latency['denominator']} 条）"
              if latency["denominator"] else "无数据 (0/0)")
        yield (f"第 {row['round_no']} 轮 · {_label(row)} · 回答覆盖率 {_rate(row['coverage'])} · "
               f"待完成 {row['pending']} · 最终失败 {row['failed']} · "
               f"失败率 {_rate(row['failure_rate'])} · 重试 {row['retries']}")
        yield (f"  准确率 {_rate(row['accuracy'])} · 指令遵循率 {_rate(row['compliance'])} · "
               f"平均响应延迟 {ms} · 输入/输出 Token {_tokens(row['input_tokens'])} / {_tokens(row['output_tokens'])}")
        if row["mode"] == "base":
            yield (f"  四语一致率 {_rate(row['consistency'])} · 题组覆盖率 {_rate(row['group_coverage'])} · "
                   f"一致但错误 {row['groups'].get('consistent_wrong', 0)} 组")
        if row["errors"]:
            yield "  " + " · ".join(f"{ERRORS[k]} {n}" for k, n in row["errors"].items())
    for row in report["comparisons"]:
        yield (f"第 {row['round_no']} 轮 · {row['mode']} · 配对答案相同 {_rate(row['agreement'])} · "
               f"配对覆盖率 {_rate(row['pair_coverage'])}")
    for row in report["repeats"]:
        yield (f"{_label(row)} · {row['rounds']} 轮 · 重复稳定率 {_rate(row['stability'])} · "
               f"重复样本覆盖率 {_rate(row['repeat_coverage'])}")
