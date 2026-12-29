"""Opt-in offline scoring. Keep production scoring and human overrides separate."""

import argparse
import json
import re
import sqlite3
import unicodedata
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from . import metrics, report, scoring
from .baseline import load_baseline
from .dataset import strict_json
from .experiments import expand

LEGACY = "m4.1"
CANDIDATE = "m4.2"
VERSIONS = (LEGACY, CANDIDATE)
# Fold only full-width Latin letters. NFKC also collapses unrelated symbols.
_WIDTH = str.maketrans({n: n - 0xFEE0 for start in (0xFF21, 0xFF41)
                        for n in range(start, start + 26)})
_FENCE = re.compile(r"```(?:json)?\s*(\{.*\})\s*```", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class Assessment:
    version: str
    decision: scoring.Judgment
    reasons: tuple


def unknown():
    return scoring.Judgment(scoring.Score("unparseable", None, False, False), False)


def _logic(text, sample):
    steps = []
    folded = unicodedata.normalize("NFC", text).translate(_WIDTH)
    if folded != text:
        steps.append("unicode")
    if folded.endswith((".", "。", "．", "｡")):
        folded = folded[:-1]
        steps.append("terminal_period")
    value, language = scoring._label(folded)
    if value is None:
        return unknown(), steps + ["not_single_label"]
    # Keep the original strict format requirement, including literal width.
    valid = scoring._label(text)[0] is not None
    score = scoring.Score("parsed", value, value == sample.reference,
                          valid and language == sample.target_language)
    return scoring.Judgment(score, valid, language), steps + ["whole_label"]


def _shipment(text, sample):
    # Restrict recovery to a single fenced answer. Prose may retract the object.
    fence = _FENCE.fullmatch(text)
    body = fence[1] if fence else text
    steps = ["code_fence"] if fence else []
    try:
        obj = strict_json(body)
    except (ValueError, RecursionError):
        return unknown(), steps + ["invalid_json_or_surrounding_text"]
    steps.append("json_object" if isinstance(obj, dict) else "not_object")
    if not isinstance(obj, dict) or not {"code", "count"} <= obj.keys():
        return unknown(), steps + ["missing_fields"]
    if len(obj) > 2:
        steps.append("extra_fields")
        # Even a scalar can supply a second count, code or retraction.
        if any(obj[k] is not None for k in obj.keys() - {"code", "count"}):
            return unknown(), steps + ["possible_alternative"]
    if not isinstance(obj["code"], str):
        steps.append("invalid_code_type")
    if type(obj["count"]) is not int:
        steps.append("string_count" if isinstance(obj["count"], str) else "invalid_count_type")
    decision = scoring.judge(sample, body)
    if decision.score.status != "parsed":
        return decision, steps + ["invalid_field_value"]
    if fence:
        score = decision.score
        decision = scoring.Judgment(scoring.Score("parsed", score.normalized, score.correct, False), False)
    return decision, steps + ["code_and_count"]


def assess(sample, response, version, *, truncated=False):
    """Return a versioned automatic verdict without mutating the input or any database."""
    if version not in VERSIONS:
        raise ValueError("未知评分版本")
    if scoring.SCORING_VERSION != LEGACY:
        raise ValueError("需保留 m4.1 解析器")
    steps = ["length_limit"] if truncated else []
    if response is None:
        decision = scoring.judge(sample, None)
        steps.append("request_failed")
    elif version == LEGACY:
        decision = scoring.judge(sample, response)
        steps.append(sample.scorer if sample.mode != "switch" else "switch")
    elif truncated or not response.strip():
        decision = unknown()
        steps.append("incomplete" if truncated else "empty")
    else:
        text = response.strip()
        if text != response:
            steps.append("trim")
        if sample.scorer == "entailment":
            decision, rules = _logic(text, sample)
        elif sample.scorer == "shipment_json":
            decision, rules = _shipment(text, sample)
        else:
            decision = scoring.judge(sample, text)
            if sample.scorer == "id_set":
                rules = ["id_set" if decision.score.status == "parsed" else "invalid_id_list"]
                if decision.score.status == "parsed" and not decision.format_ok:
                    rules.append("duplicate_or_separator")
            else:
                rules = ["switch_sentence_or_number" if sample.mode == "switch" else "percent"]
                if scoring._numeric_text(text) != text:
                    rules.append("numeric_width_or_sign")
                if "," in scoring._numeric_text(text) and decision.score.status == "parsed":
                    rules.append("decimal_comma")
                if decision.score.status != "parsed":
                    rules.append("no_unique_supported_expression")
        steps.extend(rules)
    return Assessment(version, decision, tuple(steps))


def readonly(path):
    db = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA query_only=ON")
    db.execute("BEGIN")
    return db


def evaluate(db, run_id, version):
    """Use the report's hash and exact-input checks, but compare automatic scores only."""
    run, _, original, _ = report.evaluate(db, run_id)
    samples = expand(load_baseline(version=run["dataset_version"]), "all")
    index = {(s.mode, s.question_id, s.input_language, s.target_language): s for s in samples}
    cases, reasons = [], []
    if not original:
        raise ValueError("空计划")
    for case in original:
        if case.score.status == "pending":
            raise ValueError("请先完成计划")
        row = case.row
        sample = index[row["mode"], row["question_id"], row["input_language"], row["target_language"]]
        response = row["output_text"] if row["status"] == "ok" else None
        result = assess(sample, response, version, truncated=row["finish_reason"] == "length")
        cases.append(metrics.Case(row, result.decision))
        reasons.append(result.reasons)
    return run, cases, reasons, metrics.aggregate(cases)


def summary(db, run_id, version):
    run, cases, reasons, totals = evaluate(db, run_id, version)
    # Do not expose normalized answers, free text, paths, model names or local IDs.
    details = [{"position": n, "status": c.score.status, "correct": c.score.correct,
                "format_ok": c.decision.format_ok, "language": c.decision.language,
                "compliant": c.score.compliant, "reasons": steps}
               for n, (c, steps) in enumerate(zip(cases, reasons), 1)]
    return {"dataset": run["dataset_version"], "scoring": version,
            "rounds": totals["rounds"], "repeats": totals["repeats"],
            "comparisons": [{k: v for k, v in item.items() if k != "pairs"}
                            for item in totals["comparisons"]], "decisions": details}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("db", type=Path)
    parser.add_argument("run")
    parser.add_argument("--scoring", choices=VERSIONS, required=True)
    args = parser.parse_args()
    with closing(readonly(args.db)) as db:
        print(json.dumps(summary(db, args.run, args.scoring), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
