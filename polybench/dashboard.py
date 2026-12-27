"""Read-only dashboard projections over a single scored run."""

import hashlib
import json
import sqlite3
from collections import defaultdict
from pathlib import Path

from . import metrics, report, runner, storage
from .baseline import load_baseline
# The bundled demo.json is the M6 publication. SQLite snapshots carry their own version.
from .dataset import M6_DATASET_VERSION as DATASET_VERSION
from .experiments import expand
from .providers import redact
from .scoring import SCORING_VERSION, judge

DEMO_PATH = Path(__file__).resolve().parents[1] / "demo.json"
DEMO_SHA256 = "abd92738a1502dfd6f82ce2b1cdb0f5c619b38616dc0f8fedc1e3575d8264269"


def demo():
    db = sqlite3.connect(":memory:")
    db.row_factory = sqlite3.Row
    db.executescript(storage.SCHEMA)
    runner.start(db, "demo", runner.Config(max_calls=368), mode="all", rounds=2)
    return db


def readonly_demo(db):
    """Only the seed's two complete mock rounds may supply displayed data."""
    error = "演示数据与专用模拟快照不符，请检查版本或重新生成快照。"
    version = DATASET_VERSION
    if db is not None:
        runs = list(db.execute("SELECT run_id, provider, model, dataset_version FROM runs"))
        if len(runs) != 1:
            raise ValueError(error)
        run_id, provider, model, version = runs[0]
        if (run_id, provider, model) != ("demo", "mock", "mock-v1"):
            raise ValueError(error)
    samples = expand(load_baseline(version=version), "all")
    plan = [(n, s) for n in (1, 2) for s in samples]
    if db is not None:
        if (db.execute("SELECT 1 FROM reviews LIMIT 1").fetchone()
                or db.execute("SELECT COUNT(*) FROM attempts").fetchone()[0] != len(plan)
                or db.execute("""
                    SELECT 1 FROM attempts WHERE attempt_no != 1 OR is_final != 1
                    OR status != 'ok' OR actual_model IS NOT 'mock-v1' OR output_text IS NOT '-4%'
                    OR finish_reason IS NOT NULL OR http_status IS NOT NULL
                    OR input_tokens IS NOT NULL OR output_tokens IS NOT NULL
                    OR typeof(started_at) != 'real' OR typeof(elapsed_ms) != 'real' OR elapsed_ms < 0
                    LIMIT 1""").fetchone()):
            raise ValueError(error)
        result = report.evaluate(db, "demo")
        rows = [c.row for c in result[2]]
    else:
        # Only the reviewed public package may supply timings. Never read real answer classes.
        raw = DEMO_PATH.read_bytes()
        if hashlib.sha256(raw).hexdigest() != DEMO_SHA256:
            raise ValueError(error)
        data = json.loads(raw)
        if (data["source"], data["dataset"], data["scoring"]) != ("示例", DATASET_VERSION, SCORING_VERSION):
            raise ValueError(error)
        rows = data["rows"]
    if len(rows) != len(plan):
        raise ValueError(error)
    cases = []
    for i, ((n, sample), row) in enumerate(zip(plan, rows), 1):
        if (row["round_no"] != n or row["attempts"] != 1
                or any(row[k] != getattr(sample, k) for k in
                       ("mode", "task", "question_id", "input_language", "target_language"))
                or type(row["elapsed_ms"]) not in (float, int) or row["elapsed_ms"] < 0):
            raise ValueError(error)
        if db is None:
            record = dict(request_id=i, status="ok", input_text=sample.request_text,
                          round_no=n, mode=sample.mode, task=sample.task, question_id=sample.question_id,
                          input_language=sample.input_language, target_language=sample.target_language,
                          attempts=1, elapsed_ms=row["elapsed_ms"],
                          question_sha256=sample.question_sha256, output_text="-4%", attempt_no=1,
                          actual_model="mock-v1", finish_reason=None, input_tokens=None, output_tokens=None)
            cases.append(metrics.Case(record, judge(sample, "-4%")))
    if db is not None:
        return result
    run = dict(run_id="demo", provider="mock", model="mock-v1", dataset_version=DATASET_VERSION)
    return run, run["model"], cases, metrics.aggregate(cases)


def cells(cases):
    grouped = defaultdict(list)
    for case in cases:
        grouped[case.row["input_language"], case.row["task"]].append(case)
    return grouped


def summarize(cases, comparisons):
    stats = {**metrics.summarize_requests(cases), **metrics.repeat_stats(cases)}
    if cases[0].arm == "base":
        # Group labels come from the complete run, even for a single language.
        groups = {(c.row["round_no"], c.row["question_id"]): c.group for c in cases}
        same = sum(g in ("all_correct", "consistent_wrong") for g in groups.values())
        valid = same + sum(g == "divergent" for g in groups.values())
        stats.update(consistency=metrics.ratio(same, valid),
                     group_coverage=metrics.ratio(valid, len(groups)))
    else:
        ids = {c.row["request_id"] for c in cases}
        pairs = [p["status"] for item in comparisons for p in item["pairs"]
                 if p[cases[0].arm] in ids]
        valid = len(pairs) - pairs.count("undetermined")
        stats.update(agreement=metrics.ratio(pairs.count("same"), valid),
                     pair_coverage=metrics.ratio(valid, len(pairs)))
    return stats


def export(run, actual, cases, comparisons):
    # Exclude free text, including human notes and provider metadata.
    records = []
    for case in cases:
        record = report._case_record(case)
        records.append({k: record[k] for k in (
            "request_id", "question_id", "round_no", "mode", "arm", "input_language",
            "target_language", "task", "status", "correct", "compliant", "errors")})
    payload = {
        "source": "示例" if run["provider"] == "mock" else "实测",
        "run": {k: redact(run[k]) for k in ("provider", "model", "run_id", "dataset_version")},
        "actual_model": redact(actual), "scoring_version": SCORING_VERSION,
        "summary": summarize(cases, comparisons), "cases": records,
        "cells": [dict(input_language=lang, task=task, **summarize(group, comparisons))
                  for (lang, task), group in cells(cases).items()],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)
