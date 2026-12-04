"""Remove personal data from logged inputs and outputs, locally, before anything is written to disk.

Two backends:

- ``regex`` (default, standard library): e-mail addresses, phone numbers, payment card numbers (Luhn-checked),
  IBANs (mod-97-checked), IPv4 addresses and US social security numbers.
- ``presidio``: the regex patterns plus Presidio's analyzer (names, locations and its other recognizers).
  Needs ``pip install presidio-analyzer`` and a spaCy English model.

Each span found becomes a placeholder such as ``<EMAIL>``. The report counts entities by type and items
changed; it never holds the values found. JSON replies are scrubbed value by value, so they stay valid JSON
and a value copied from the input is replaced exactly as it is in the input.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field

BACKENDS = ("regex", "presidio", "none")

_EMAIL = re.compile(r"(?<![\w.+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}(?![\w-])")
_IBAN = re.compile(r"(?<![A-Za-z0-9])[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,4})?(?![A-Za-z0-9])")
_CARD = re.compile(r"(?<![\d-])(?:\d[ -]?){12,18}\d(?![\d-])")
_SSN = re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)")
_PHONE = re.compile(r"(?<![\w+])(?:\+\d{1,3}[ .-]?)?(?:\(\d{2,4}\)[ .-]?)?\d{2,5}(?:[ .-]\d{2,5}){1,4}(?![\w])"
                    r"|(?<![\w+])\+\d{1,3}[ .-]?\d{6,12}(?!\w)")  # country code, then one block of digits
_IPV4 = re.compile(r"(?<![\d.])(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)(?![\d.])")


def luhn_ok(number: str) -> bool:
    digits = [int(c) for c in number if c.isdigit()]
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
    return total % 10 == 0


def iban_ok(value: str) -> bool:
    s = value.replace(" ", "")
    if not 15 <= len(s) <= 34:
        return False
    s = s[4:] + s[:4]
    return int("".join(str(int(c, 36)) for c in s)) % 97 == 1


def _phone_ok(value: str) -> bool:
    n = sum(c.isdigit() for c in value)
    return 9 <= n <= 15


# (entity, pattern, validator) in priority order: an earlier entity wins an overlapping span.
_RULES = [
    ("EMAIL", _EMAIL, None),
    ("IBAN", _IBAN, iban_ok),
    ("CREDIT_CARD", _CARD, luhn_ok),
    ("US_SSN", _SSN, None),
    ("IP_ADDRESS", _IPV4, None),
    ("PHONE", _PHONE, _phone_ok),
]


def regex_spans(text: str) -> list[tuple[int, int, str]]:
    found: list[tuple[int, int, str]] = []
    for entity, pattern, ok in _RULES:
        for m in pattern.finditer(text):
            if ok is not None and not ok(m.group()):
                continue
            found.append((m.start(), m.end(), entity))
    return found


def _resolve(spans: list[tuple[int, int, str]]) -> list[tuple[int, int, str]]:
    """Non-overlapping spans: earlier-listed (higher-priority) spans first, then longer ones."""
    kept: list[tuple[int, int, str]] = []
    for s in spans:  # already in priority order
        if all(s[1] <= k[0] or s[0] >= k[1] for k in kept):
            kept.append(s)
    return sorted(kept)


@dataclass
class Report:
    backend: str
    items: int = 0
    items_changed: int = 0
    entities: Counter = field(default_factory=Counter)

    def as_dict(self) -> dict:
        return {"backend": self.backend, "items": self.items, "items_changed": self.items_changed,
                "entities": dict(sorted(self.entities.items()))}


class Scrubber:
    """``scrub(text)`` returns the text with placeholders; ``scrub_record`` handles an input/output pair."""

    def __init__(self, backend: str = "regex", presidio_entities: list[str] | None = None,
                 presidio_threshold: float = 0.5):
        if backend not in BACKENDS:
            raise ValueError(f"scrub backend must be one of {BACKENDS}")
        self.backend = backend
        self.report = Report(backend)
        self._analyzer = None
        self._presidio_entities = presidio_entities
        self._threshold = presidio_threshold
        if backend == "presidio":
            try:
                from presidio_analyzer import AnalyzerEngine
            except ImportError:
                raise SystemExit("the presidio backend needs `pip install presidio-analyzer` and a spaCy English "
                                 "model (`python -m spacy download en_core_web_lg`)") from None
            self._analyzer = AnalyzerEngine()

    def spans(self, text: str) -> list[tuple[int, int, str]]:
        if self.backend == "none" or not text:
            return []
        found = regex_spans(text)
        if self._analyzer is not None:
            for r in self._analyzer.analyze(text=text, entities=self._presidio_entities, language="en"):
                if r.score >= self._threshold:
                    found.append((r.start, r.end, r.entity_type))
        return _resolve(found)

    def scrub(self, text: str, counts: Counter | None = None) -> str:
        spans = self.spans(text)
        if not spans:
            return text
        out, pos = [], 0
        for start, end, entity in spans:
            out += [text[pos:start], f"<{entity}>"]
            pos = end
            if counts is not None:
                counts[entity] += 1
        out.append(text[pos:])
        return "".join(out)

    def _scrub_json(self, value, counts: Counter):
        if isinstance(value, str):
            return self.scrub(value, counts)
        if isinstance(value, list):
            return [self._scrub_json(v, counts) for v in value]
        if isinstance(value, dict):
            return {k: self._scrub_json(v, counts) for k, v in value.items()}
        return value

    def scrub_output(self, text: str, counts: Counter) -> str:
        """A JSON reply is scrubbed value by value and re-serialised only if something changed."""
        try:
            obj = json.loads(text)
        except (json.JSONDecodeError, ValueError):
            return self.scrub(text, counts)
        if not isinstance(obj, (dict, list)):
            return self.scrub(text, counts)
        before = sum(counts.values())
        new = self._scrub_json(obj, counts)
        return text if sum(counts.values()) == before else json.dumps(new, ensure_ascii=False)

    def scrub_record(self, text: str, output: str) -> tuple[str, str]:
        counts: Counter = Counter()
        new_text = self.scrub(text, counts)
        new_output = self.scrub_output(output, counts)
        self.report.items += 1
        if counts:
            self.report.items_changed += 1
            self.report.entities.update(counts)
        return new_text, new_output
