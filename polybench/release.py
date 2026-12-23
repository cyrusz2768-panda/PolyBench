"""Export scored rows without text and replay metrics without SQLite."""

import argparse
import json
from pathlib import Path

from . import metrics, report, storage
from .dataset import DATASET_VERSION, LANGUAGES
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
    return {"schema": 1, "dataset": DATASET_VERSION, "scoring": SCORING_VERSION,
            "source": "示例" if run["provider"] == "mock" else "实测",
            "parameters": {key: run[key] for key in PARAMETERS}, "rows": rows}


def replay(payload):
    if (payload["schema"], payload["dataset"], payload["scoring"]) != (
            1, DATASET_VERSION, SCORING_VERSION):
        raise ValueError("请使用对应版本复算")
    cases = []
    for index, row in enumerate(payload["rows"], 1):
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
