"""Admission checks for the reviewed four-language baseline."""

from collections import Counter
from pathlib import Path

from .dataset import DATASET_DIRS, DATASET_VERSION, LANGUAGES, SCORERS, load_samples, strict_json
from .scoring import score

QUESTIONS_PER_TASK = 10


def _check_reviews(path, digests, version):
    manifest = strict_json(Path(path).read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("dataset_version") != version:
        raise ValueError("复核记录与题库版本不匹配")
    if manifest.get("method") not in ("ai", "human"):
        raise ValueError("缺少有效的复核方式")
    reviews = manifest.get("questions")
    if not isinstance(reviews, dict):
        raise ValueError("复核记录缺少 questions 对象")
    if reviews.keys() != digests.keys():
        raise ValueError(f"复核记录与题库题号不匹配：{sorted(reviews.keys() ^ digests.keys())}")
    for qid, digest in digests.items():
        review = reviews[qid]
        if not isinstance(review, dict) or review.get("status") != "passed":
            raise ValueError(f"{qid} 未通过语义复核")
        if review.get("sha256") != digest:
            raise ValueError(f"{qid} 题目与复核快照不符，需要重新复核")
        for field in ("notes", "revision"):
            if field == "revision" and field in review and review[field] is None:
                continue
            if not isinstance(review.get(field), str) or not review[field].strip():
                raise ValueError(f"{qid} 复核记录 {field} 无效")


def sample_counts(samples):
    return Counter((s.task, s.input_language) for s in samples)


def load_baseline(path=None, review_path=None, *, version=DATASET_VERSION):
    """Load only a complete, reviewed snapshot with scorable answer examples."""
    samples = load_samples(path, version=version)
    if review_path is None:
        review_path = DATASET_DIRS[version] / "reviews.json"
    counts = sample_counts(samples)
    for task in SCORERS:
        for lang in LANGUAGES:
            if counts[task, lang] != QUESTIONS_PER_TASK:
                raise ValueError(f"{task}/{lang} 需要 {QUESTIONS_PER_TASK} 条，实际 {counts[task, lang]} 条")
    digests = {}
    for sample in samples:
        result = score(sample, sample.accepted_answer)
        if not result.correct or not result.compliant:
            raise ValueError(f"{sample.question_id}/{sample.input_language} 答案示例与标准答案或评分规则不符")
        digests[sample.question_id] = sample.question_sha256
    _check_reviews(review_path, digests, version)
    return samples
