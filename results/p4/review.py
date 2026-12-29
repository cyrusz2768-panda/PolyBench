"""Local-only review queue. Never publish the resulting sheet."""
import csv
import hashlib
import json
import os
import re
import unicodedata
from pathlib import Path

from polybench import report
from polybench.baseline import load_baseline
from polybench.dataset import LABELS

FLAGS = ("wrong", "correct_bad_format", "period_recovered", "other_punct",
         "width", "decimal", "prose", "multiple", "opposed", "length",
         "ambiguous_ids", "prompt_check", "unknown")


def flags(old, new, reasons):
    """Non-exclusive diagnostic signals. Never use these for scoring."""
    r = old.row
    if r["status"] != "ok":
        return set()
    text = unicodedata.normalize("NFC", r["output_text"].strip())
    task = r["task"]
    tags = set()
    if new.score.status == "parsed":
        if not new.score.correct:
            tags.add("wrong")
        elif not new.decision.format_ok:
            tags.add("correct_bad_format")
    else:
        tags.add("unknown")
    if "terminal_period" in reasons and "whole_label" in reasons:
        tags.add("period_recovered")
    elif old.score.status == "unparseable" and re.search(r"[.!?。．｡！？,，、;；:：]$", text):
        tags.add("other_punct")
    if re.search(r"[\uff01-\uff60\uff61-\uff65]", text):
        tags.add("width")
    if task == "math" and re.search(r"\d[.,，．]\d", text):
        tags.add("decimal")
    if r["finish_reason"] == "length":
        tags.add("length")
    if task == "logic":
        labels = {i for lang, choices in LABELS.items() for i, label in enumerate(choices)
                  if re.search((r"\b" + label + r"\b") if lang in ("fr", "en") else label,
                               text, re.I)}
        if len(labels) > 1:
            tags.add("multiple")
        if {0, 1} <= labels:
            tags.add("opposed")
    if task == "extract" and new.score.status != "parsed" and re.search("[A-Z][0-9]+", text):
        tags.add("ambiguous_ids")
        if len(set(re.findall("[A-Z][0-9]+", text))) > 1:
            tags.add("multiple")
    if task == "math" and len(re.findall(r"\d+(?:[.,，．]\d+)?", text)) > 1:
        tags.add("multiple")
    if task == "format" and text.count("{") > 1:
        tags.add("multiple")
    if "unknown" in tags and re.search(r"[a-zA-Z]{4,}\s+[a-zA-Z]{2,}|[ぁ-んァ-ン一-鿿]{6,}", text):
        tags.add("prose")
    if r["question_id"] == "extract-004" and r["input_language"] == "ja":
        tags.add("prompt_check")
    return tags


def priority(pair):
    r = pair.old.row
    key = r["question_id"], r["input_language"]
    if r["mode"] == "base":
        if pair.model == "qwen":
            if (key[0] in ("logic-001", "logic-002") and key[1] in ("en", "zh")
                    or key in (("logic-004", "fr"), ("logic-010", "fr"), ("extract-004", "ja"))):
                return "P2"
        elif key == ("logic-004", "fr") and r["round_no"] == 1:
            return "P2"
    if pair.old.score.status == "parsed" and pair.new.score.status != "parsed":
        return "lost"
    return ""


def split(qid):
    reserve = qid[-3:] in ("006", "008", "009") and qid != "format-009"
    return "holdout" if reserve else "development"


def select(pairs, size=112):
    pool = sorted((p for p in pairs if p.old.score.status != "request_failed"),
                  key=lambda p: hashlib.sha256(("p4/" + p.key).encode()).digest())
    chosen = {p.key for p in pool if priority(p)}
    for dimensions in (("task", "input_language", "mode"), ("question_id",)):
        seen = set()
        for p in sorted(pool, key=lambda p: split(p.old.row["question_id"]) != "holdout"):
            r = p.old.row
            group = (p.model, *(r[k] for k in dimensions))
            if "mode" in dimensions:
                group += (p.old.arm, p.old.score.status)
            if group not in seen and len(chosen) < size:
                chosen.add(p.key)
                seen.add(group)
    for p in pool:
        if len(chosen) >= size:
            break
        chosen.add(p.key)
    return chosen


def encode(value):
    # A JSON string literal preserves line breaks and guards against CSV formulas.
    return json.dumps(value, ensure_ascii=False, default=str)


def review_rows(pairs, selected):
    samples = {s.question_id: s for s in load_baseline(version="m2.1")}
    for p in sorted(pairs, key=lambda p: (not priority(p), p.key)):
        if p.key not in selected:
            continue
        r = p.old.row
        sample = samples[r["question_id"]]
        yield dict(sample_id=p.key, question_id=sample.question_id, split=split(sample.question_id),
                   model=p.model, language=r["input_language"], target=r["target_language"],
                   task=r["task"], round=r["round_no"], mode=r["mode"], arm=p.old.arm,
                   prompt_json=encode(r["input_text"]), response_json=encode(r["output_text"]),
                   finish_reason=encode(r["finish_reason"]), human_content="", human_format="",
                   human_language="", human_error="", human_reason="", reviewer_type="",
                   review_status="待人工确认", reference=encode(sample.reference),
                   rationale=sample.rationale, m41=encode(report._decision(p.old.decision)),
                   m42=encode(report._decision(p.new.decision)), error_signals="|".join(sorted(p.tags)),
                   rule_trace="|".join(p.reasons), priority=priority(p))


def write_private(pairs, selected):
    directory = Path(".polybench/p4")
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    if directory.resolve() != Path.cwd().resolve() / directory:
        raise ValueError("复核目录不可为符号链接")
    path = directory / "review.csv"
    rows = list(review_rows(pairs, selected))
    with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600),
                   "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
