"""Export scored rows without text and replay metrics without SQLite."""

import argparse
import json
import math
from pathlib import Path

from . import metrics, report, storage
from .dataset import DATASET_DIRS, LANGUAGES, SCORERS
from .experiments import arm
from .scoring import Judgment, SCORING_VERSION, Score

FIELDS = ("question_id", "task", "mode", "round_no", "input_language", "target_language",
          "attempts", "elapsed_ms", "input_tokens", "output_tokens")
PARAMETERS = ("temperature", "max_tokens", "timeout", "max_retries", "max_calls",
              "max_input_chars", "rpm")


def export(db, run_id):
    run, _, cases, _ = report.evaluate(db, run_id)
    classes, rows = {}, []
    for case in cases:
        row = {key: case.row[key] for key in FIELDS}
        decision = case.decision
        score = case.score
        # Only equality within one question is needed for groups, pairs and repeats.
        labels = classes.setdefault(row["question_id"], [])
        label = None
        if score.status == "parsed":
            if score.normalized not in labels:
                labels.append(score.normalized)
            label = labels.index(score.normalized)
        if decision.language not in (*LANGUAGES, "other", "unknown", None):
            raise ValueError("未知语言标记")
        rows.append(dict(row, status=score.status, answer_class=label, correct=score.correct,
                         compliant=score.compliant, format_ok=decision.format_ok,
                         language=decision.language))
    return {"schema": 1, "dataset": run["dataset_version"], "scoring": SCORING_VERSION,
            "source": "示例" if run["provider"] == "mock" else "实测",
            "parameters": {key: run[key] for key in PARAMETERS}, "rows": rows}


def _validate_row(row, seen, classes):
    # An exported request has no database ID. Use the same unique key as requests.
    mode, source, target = (row[k] for k in ("mode", "input_language", "target_language"))
    key = (row["round_no"], mode, row["question_id"], source, target)
    if key in seen:
        raise ValueError("判分记录包含重复计划请求")
    seen.add(key)
    if (type(row["round_no"]) is not int or row["round_no"] < 1
            or row["task"] not in SCORERS or not row["question_id"].startswith(row["task"] + "-")
            or mode not in ("base", "switch", "mixed") or target not in LANGUAGES
            or (mode == "base" and source != target)
            or (mode == "switch" and source not in LANGUAGES)
            or (mode == "mixed" and (source not in ("mixed", "zh") or target != "zh"))
            or ("arm" in row and row["arm"] != arm(mode, source, target))):
        raise ValueError("请求分组或语言不匹配")
    status, label = row["status"], row["answer_class"]
    if (status not in ("parsed", "unparseable", "pending", "request_failed")
            or type(row["attempts"]) is not int or row["attempts"] < int(status != "pending")
            or row["language"] not in (*LANGUAGES, "other", "unknown", None)):
        raise ValueError("请求状态、语言或尝试次数无效")
    elapsed = row["elapsed_ms"]
    if elapsed is not None and (type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0):
        raise ValueError("耗时无效")
    if status == "parsed":
        if type(label) is not int or label < 0:
            raise ValueError("可解析回答缺少有效等价类")
        if classes.setdefault((row["question_id"], label), row["correct"]) != row["correct"]:
            raise ValueError("同题等价类的内容判定冲突")
    elif label is not None:
        raise ValueError("不可判定的回答不能有等价类")
    flags = row["correct"], row["compliant"], row["format_ok"]
    if status in ("parsed", "unparseable"):
        if (not all(type(v) is bool for v in flags)
                or (status == "unparseable" and (row["correct"] or row["compliant"]))):
            raise ValueError("回答与判定标记不匹配")
    elif any(v is not None for v in flags):
        raise ValueError("无回答的请求不能有判分")


def replay(payload):
    if (payload["schema"] != 1 or payload["scoring"] != SCORING_VERSION
            or not isinstance(payload["dataset"], str) or payload["dataset"] not in DATASET_DIRS):
        raise ValueError("请使用对应版本复算")
    cases, seen, classes = [], set(), {}
    for index, row in enumerate(payload["rows"], 1):
        _validate_row(row, seen, classes)
        score = Score(row["status"], row["answer_class"], row["correct"], row["compliant"])
        decision = Judgment(score, row["format_ok"], row["language"])
        cases.append(metrics.Case(dict(row, request_id=index), decision))
    return metrics.aggregate(cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="operation", required=True)
    publish = commands.add_parser("export")
    publish.add_argument("database")
    publish.add_argument("run")
    read = commands.add_parser("replay")
    read.add_argument("file", type=Path)
    args = parser.parse_args()
    if args.operation == "export":
        with storage.database(args.database) as db:
            db.execute("BEGIN")
            data = export(db, args.run)
    else:
        payload = json.loads(args.file.read_text(encoding="utf-8"))
        data = {"source": payload["source"], **replay(payload)}
    print(json.dumps(data, ensure_ascii=False, indent=2 if args.operation == "replay" else None))


if __name__ == "__main__":
    main()
