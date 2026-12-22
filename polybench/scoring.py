"""Bounded reference checks with independent content, language and format judgments."""

import re
import unicodedata
from dataclasses import dataclass
from decimal import Decimal
from typing import Optional

from .dataset import CONCLUSIONS, ID_PATTERN, LABELS, LANGUAGES, Sample, strict_json

SCORING_VERSION = "m4.1"
_UNCHANGED = {
    "zh": "价格不变。", "en": "The price is unchanged.",
    "ja": "変化はありません。", "fr": "Le prix reste inchangé.",
}


@dataclass(frozen=True)
class Score:
    status: str
    normalized: object
    correct: Optional[bool]
    compliant: Optional[bool]


@dataclass(frozen=True)
class Judgment:
    score: Score
    format_ok: Optional[bool]
    language: Optional[str] = None  # None = not required, "unknown" = needs review


def _numeric_text(text):
    return unicodedata.normalize("NFC", text).translate(str.maketrans(
        "０１２３４５６７８９＋－−％．，", "0123456789+--%.,"
    ))


def _percent(text, sample):
    language = sample.target_language
    text = _numeric_text(text)
    number = r"[0-9]+(?:[.,][0-9]+)?" if language == "fr" else r"[0-9]+(?:\.[0-9]+)?"
    match = re.fullmatch(rf"([+-]?{number})[^\S\r\n]*%", text)
    if match:
        return Decimal(match[1].replace(",", ".")), True
    # The worked examples describe prices, not arbitrary changing quantities.
    if sample.reference["quantity"] != "price":
        return None, False
    if text == _UNCHANGED[language]:
        return Decimal(0), False
    amount = rf"({number}) *%"
    decrease = {
        "zh": rf"下降了{amount}。",
        "en": rf"It decreased by {amount}\.",
        "ja": rf"(?:最終価格は元の価格より)?{amount}下がりました。",
        "fr": rf"Le prix a baissé de {amount}\.",
    }
    match = re.fullmatch(decrease[language], text)
    if match:
        return Decimal(match[1].replace(",", ".")).copy_negate(), False
    return None, False


def _label(text):
    text = unicodedata.normalize("NFC", text).casefold()
    for lang, labels in LABELS.items():
        for label, conclusion in zip(labels, CONCLUSIONS):
            if text == label.casefold():
                return conclusion, lang
    return None, None


# A matched sentence identifies its own language independently of the target.
# A bare percentage conveys content but provides no natural-language evidence.
_AMOUNT = r"(?P<amount>[0-9]+(?:\.[0-9]+)?)[^\S\r\n]*%"
_DIRECTIONS = {
    "zh": rf"(?:(?:最终)?价格(?:比原价)?)?(?P<verb>下降|降低|上涨|上升)了? *{_AMOUNT}。",
    "en": rf"(?:it|the (?:final )?price) (?P<verb>decreased|dropped|fell|increased|rose) by {_AMOUNT}\.",
    "ja": rf"(?:(?:最終)?価格は(?:元の価格より)?)?{_AMOUNT}(?P<verb>下がり|上がり)ました。",
    "fr": (r"le prix (?:final )?a (?P<verb>baissé|diminué|augmenté) de "
           r"(?P<amount>[0-9]+(?:[.,][0-9]+)?)[^\S\r\n]*%\."),
}
_DECREASE = {"下降", "降低", "decreased", "dropped", "fell", "下がり", "baissé", "diminué"}


def _switch(text, sample):
    text = _numeric_text(text)
    for language, pattern in _DIRECTIONS.items():
        match = re.fullmatch(pattern, text, re.IGNORECASE)
        if match:
            value = Decimal(match["amount"].replace(",", "."))
            if match["verb"].casefold() in _DECREASE:
                value = value.copy_negate()
            return value, True, language
    for lang, sentence in _UNCHANGED.items():
        if text.casefold() == sentence.casefold():
            return Decimal(0), False, lang  # missing the percentage
    value, _ = _percent(text, sample)
    return value, False, "unknown"


def _ids(text, sample):
    if text == "NONE":
        return [], True
    values = [part.strip() for part in re.split("[,，、]", text)]
    if not all(ID_PATTERN.fullmatch(value) for value in values):
        return None, False
    unique = sorted(set(values))
    return unique, len(values) == len(unique) and not re.search("[，、]", text)


def _shipment(text, sample):
    try:
        obj = strict_json(text)
        bare = True
    except (ValueError, RecursionError):
        # Recover only one flat object, never select between competing answers.
        match = re.fullmatch(r"[^{}\[\]]*(\{[^{}]*\})[^{}\[\]]*", text)
        if not match:
            return None, False
        try:
            obj = strict_json(match[1])
        except (ValueError, RecursionError):
            return None, False
        bare = False
    if not isinstance(obj, dict) or not isinstance(obj.get("code"), str):
        return None, False
    try:
        obj["code"].encode("utf-8")
    except UnicodeEncodeError:  # An escaped lone surrogate cannot be exported as UTF-8.
        return None, False
    count = obj.get("count")
    compliant = bare and set(obj) == {"code", "count"} and type(count) is int
    if isinstance(count, str) and re.fullmatch(r"-?[0-9]+", count):
        try:
            count = int(count)
        except ValueError:
            return None, False
    if type(count) is not int:  # bool is an int subclass
        return None, False
    return {"code": obj["code"], "count": count}, compliant


_PARSERS = {"percent_change": _percent, "id_set": _ids, "shipment_json": _shipment}


def judge(sample: Sample, response: Optional[str], review=None) -> Judgment:
    if response is None:
        return Judgment(Score("request_failed", None, None, None), None)
    text = response.strip()
    language = None
    if sample.mode == "switch":
        value, format_ok, language = _switch(text, sample)
        if review:
            language, format_ok = review["language"], bool(review["format_ok"])
            if review["percent"] is not None:
                value = Decimal(review["percent"])
    elif sample.scorer == "entailment":
        value, language = _label(text)
        format_ok = value is not None
    else:
        value, format_ok = _PARSERS[sample.scorer](text, sample)
    compliant = format_ok and language in (None, sample.target_language)
    if value is None:
        return Judgment(Score("unparseable", None, False, False), format_ok, language)
    expected = sample.reference
    if sample.scorer == "percent_change":
        expected = expected["value"]  # Only zero tolerance is supported.
    elif sample.scorer == "id_set":
        expected = sorted(expected)
    return Judgment(Score("parsed", value, value == expected, compliant), format_ok, language)


def score(sample: Sample, response: Optional[str]) -> Score:
    return judge(sample, response).score


def classify(scores):
    """Classify one complete base group, irrespective of output format."""

    if set(scores) != set(LANGUAGES) or any(s.status != "parsed" for s in scores.values()):
        return "undetermined"
    first = scores["zh"]
    if any(s.normalized != first.normalized for s in scores.values()):
        return "divergent"
    return "all_correct" if first.correct else "consistent_wrong"
