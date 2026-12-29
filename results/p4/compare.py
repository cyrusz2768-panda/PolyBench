"""Paired M6 replay. Public data contain only categorical verdicts and diagnostic flags."""
import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from polybench import metrics, release, rescore, storage
from polybench.scoring import Judgment, Score
from . import review

HERE = Path(__file__).resolve().parent


@dataclass
class Pair:
    model: str
    key: str
    old: metrics.Case
    new: metrics.Case
    tags: set
    reasons: tuple = ()


def archive(model):
    data = json.loads((HERE.parent / "m6" / (model + ".json")).read_text(encoding="utf-8"))
    release.replay(data)
    if data["dataset"] != "m2.1" or data["scoring"] != "m4.1":
        raise ValueError("历史版本不匹配")
    return data


def local(db, model):
    data = archive(model)
    run_id = "real-" + model
    run, old, _, _ = rescore.evaluate(db, run_id, "m4.1")
    _, new, traces, _ = rescore.evaluate(db, run_id, "m4.2")
    snapshot = release.export(db, run_id)
    http = [r["http_status"] for r in storage.results(db, run_id)]
    if (any(run[k] != data[k] for k in ("model", "model_digest"))
            or any(v != data[k] for k, v in snapshot.items() if k != "rows")
            or len(old) != len(data["rows"]) or len(http) != len(old) or len(new) != len(old)):
        raise ValueError("运行或参数不匹配")
    pairs = []
    for i, (a, b, trace) in enumerate(zip(old, new, traces)):
        row = dict(snapshot["rows"][i], arm=a.arm, http_status=http[i],
                   length_limit=a.row["finish_reason"] == "length")
        if a.row != b.row or a.reviews or row != data["rows"][i]:
            raise ValueError(f"第 {i + 1} 条与 M6 归档不符或含人工覆盖")
        pairs.append(Pair(model, f"{model}-{i+1:03}", a, b, review.flags(a, b, trace), trace))
    return pairs


def sanitize(pairs):
    classes = defaultdict(list)
    for p in pairs:
        c = p.new
        label = None
        if c.score.status == "parsed":
            values = classes[p.model, c.row["question_id"]]
            if c.score.normalized not in values:
                values.append(c.score.normalized)
            label = values.index(c.score.normalized)
        yield dict(sample=p.key, scoring="m4.2", status=c.score.status, answer_class=label,
                   correct=c.score.correct, compliant=c.score.compliant,
                   format_ok=c.decision.format_ok, language=c.decision.language,
                   tags=sorted(p.tags))


def public():
    entries = [json.loads(line) for line in (HERE / "paired.jsonl").read_text().splitlines()]
    pairs = []
    for model in ("small", "qwen"):
        data = archive(model)
        old, new = [], []
        seen, classes = set(), {}
        for i, row in enumerate(data["rows"], 1):
            key = f"{model}-{i:03}"
            if len(pairs) >= len(entries):
                raise ValueError("缺少配对记录")
            record = entries[len(pairs)]
            if (record["sample"] != key or record["scoring"] != "m4.2"
                    or set(record["tags"]) - set(review.FLAGS)
                    or record["status"] not in ("parsed", "unparseable", "request_failed")
                    or (record["status"] == "request_failed") != (row["status"] == "request_failed")):
                raise ValueError("配对或版本错误")
            fields = ("status", "answer_class", "correct", "compliant", "format_ok", "language")
            release._validate_row(dict(row, **{k: record[k] for k in fields}), seen, classes)
            for cases, item in ((old, row), (new, record)):
                score = Score(item["status"], item["answer_class"], item["correct"], item["compliant"])
                cases.append(metrics.Case(dict(row, request_id=i),
                                          Judgment(score, item["format_ok"], item["language"])))
            pairs.append(Pair(model, key, old[-1], new[-1], set(record["tags"])))
        for cases in (old, new):
            metrics.aggregate(cases)
    if len(entries) != len(pairs):
        raise ValueError("额外记录")
    return pairs


def counts(cases):
    groups = {(c.row["round_no"], c.row["question_id"]): c.group for c in cases if c.group}
    repeats = metrics.repeat_stats(cases)
    return dict(parsed=sum(c.score.status == "parsed" for c in cases),
                failed_parse=sum(c.score.status == "unparseable" for c in cases),
                correct=sum(c.score.correct is True for c in cases),
                compliant=sum(c.score.compliant is True for c in cases),
                groups=len(groups), valid=sum(g != "undetermined" for g in groups.values()),
                consistent=sum(g in ("all_correct", "consistent_wrong") for g in groups.values()),
                repeat_plan=repeats["repeat_coverage"]["denominator"],
                repeat_valid=repeats["stability"]["denominator"],
                stable=repeats["stability"]["numerator"])


def verdict(case):
    return ("right" if case.score.correct else "wrong") if case.score.status == "parsed" else case.score.status


def summarize(batch, selected):
    received = [p for p in batch if p.old.score.status != "request_failed"]
    result = dict(planned=len(batch), received=len(received))
    for prefix, cases in (("m41", [p.old for p in batch]), ("m42", [p.new for p in batch])):
        result.update({prefix + "_" + k: v for k, v in counts(cases).items()})
    both = [p for p in received if p.old.score.status == p.new.score.status == "parsed"]
    transitions = Counter((verdict(p.old), verdict(p.new)) for p in received)
    result.update(common=len(both), common_old_correct=sum(p.old.score.correct for p in both),
                  common_new_correct=sum(p.new.score.correct for p in both),
                  added=result["m42_parsed"] - len(both), lost=result["m41_parsed"] - len(both),
                  added_correct=transitions["unparseable", "right"],
                  lost_correct=transitions["right", "unparseable"],
                  right_wrong=transitions["right", "wrong"], wrong_right=transitions["wrong", "right"],
                  unchanged=sum(n for (a, b), n in transitions.items() if a == b),
                  pending=sum(p.key in selected for p in received))
    result.update({tag: sum(tag in p.tags for p in received) for tag in review.FLAGS})
    return result


def table(pairs):
    selected = review.select(pairs)
    groups = defaultdict(list)
    for p in pairs:
        r = p.old.row
        for dims in ((), ("input_language",), ("task",), ("round_no",),
                     ("input_language", "task"), ("input_language", "task", "round_no")):
            key = (p.model, r["mode"], p.old.arm,
                   *(r[d] if d in dims else "*" for d in ("input_language", "task", "round_no")))
            groups[key].append(p)
    for key, batch in groups.items():
        yield dict(zip(("model", "mode", "arm", "language", "task", "round"), key),
                   **summarize(batch, selected))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path)
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--private-review", action="store_true")
    output.add_argument("--sanitized", action="store_true")
    args = parser.parse_args()
    if args.db:
        with closing(rescore.readonly(args.db)) as db:
            pairs = local(db, "small") + local(db, "qwen")
    elif args.private_review or args.sanitized:
        parser.error("重新判分需要 --db")
    else:
        pairs = public()
    if args.private_review:
        review.write_private(pairs, review.select(pairs))
    elif args.sanitized:
        for record in sanitize(pairs):
            print(json.dumps(record, separators=(",", ":")))
    else:
        rows = list(table(pairs))
        writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
