"""Read-only dashboard projections over a single scored run."""

import json
import sqlite3
from collections import defaultdict

from . import metrics, report, runner, storage
from .providers import redact
from .scoring import SCORING_VERSION


def demo():
    db = sqlite3.connect(":memory:")
    db.row_factory = sqlite3.Row
    db.executescript(storage.SCHEMA)
    runner.start(db, "demo", runner.Config(max_calls=368), mode="all", rounds=2)
    return db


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
