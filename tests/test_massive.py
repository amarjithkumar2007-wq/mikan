"""MASSIVE data module against a tiny synthetic tarball with two locale files (no download)."""

import io
import json
import tarfile
import urllib.request

import pytest

from mikan.data import massive

TARBALL = "amazon-massive-dataset-1.1.tar.gz"

# (id, utterance, annotated utterance, intent, partition)
DE = [
    (1, "wecke mich um sieben uhr", "wecke mich um [time : sieben uhr]", "alarm_set", "train"),
    (2, "wie ist das wetter in berlin", "wie ist das wetter in [place_name : berlin]", "weather_query", "train"),
    (3, "stelle einen wecker auf acht uhr", "stelle einen wecker auf [time : acht uhr]", "alarm_set", "train"),
    (4, "wird es morgen regnen", "wird es morgen regnen", "weather_query", "train"),
    (5, "wecke mich um neun uhr", "wecke mich um [time : neun uhr]", "alarm_set", "dev"),
    (6, "wetter in hamburg", "wetter in [place_name : hamburg]", "weather_query", "dev"),
    (7, "wecke mich um sechs uhr", "wecke mich um [time : sechs uhr]", "alarm_set", "test"),
    (8, "wetter in koeln", "wetter in [place_name : koeln]", "weather_query", "test"),
]
JA = [
    (1, "七時に起こして", "[time : 七時]に起こして", "alarm_set", "train"),
    (2, "東京の天気は", "[place_name : 東京]の天気は", "weather_query", "train"),
    (3, "八時にアラームをセット", "[time : 八時]にアラームをセット", "alarm_set", "train"),
    (4, "明日は雨ですか", "明日は雨ですか", "weather_query", "train"),
    (5, "九時に起こして", "[time : 九時]に起こして", "alarm_set", "dev"),
    (6, "大阪の天気", "[place_name : 大阪]の天気", "weather_query", "dev"),
    (7, "六時に起こして", "[time : 六時]に起こして", "alarm_set", "test"),
    (8, "札幌の天気", "[place_name : 札幌]の天気", "weather_query", "test"),
]


def _lines(rows):
    keys = ("id", "utt", "annot_utt", "intent", "partition")
    return "".join(json.dumps(dict(zip(keys, row)), ensure_ascii=False) + "\n" for row in rows)


def _make_tarball(path, locales):
    with tarfile.open(path, "w:gz") as tar:
        for locale, rows in locales.items():
            data = _lines(rows).encode("utf-8")
            info = tarfile.TarInfo(massive.MEMBER.format(locale=locale))
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return path


@pytest.fixture
def raw_dir(tmp_path, monkeypatch):
    """A raw dir holding the synthetic tarball; any attempt to download fails the test."""
    def no_network(*args, **kwargs):
        raise AssertionError("the test must not download anything")

    monkeypatch.setattr(urllib.request, "urlopen", no_network)
    raw = tmp_path / "raw"
    raw.mkdir()
    _make_tarball(raw / TARBALL, {"de-DE": DE, "ja-JP": JA})
    return raw


def _prepare(tmp_path, raw_dir, locale):
    out = tmp_path / locale
    manifest = massive.prepare(out, fewshot_per_intent=1, locale=locale, raw_dir=raw_dir)
    return out, manifest


def _golden(out):
    return [json.loads(line) for line in (out / "golden.jsonl").read_text(encoding="utf-8").splitlines()]


@pytest.mark.parametrize("locale,rows", [("de-DE", DE), ("ja-JP", JA)])
def test_each_locale_is_read_from_its_own_member(tmp_path, raw_dir, locale, rows):
    out, manifest = _prepare(tmp_path, raw_dir, locale)

    assert manifest["dataset"] == f"AmazonScience/massive v1.1 ({locale})"
    assert manifest["locale"] == locale
    assert manifest["source"]["member"] == f"1.1/data/{locale}.jsonl"
    assert manifest["golden_grounded_rate"] == 1.0
    assert manifest["counts"]["golden"] == 2
    assert json.loads((out / "manifest.json").read_text(encoding="utf-8")) == manifest

    # every golden text comes from this locale's file, none from the other one
    expected = {row[1] for row in rows if row[4] == "test"}
    assert {r["text"] for r in _golden(out)} == expected
    assert (out / "intents.txt").read_text(encoding="utf-8").split() == ["alarm_set", "weather_query"]
    assert (out / "slot_types.txt").read_text(encoding="utf-8").split() == ["place_name", "time"]


def test_unknown_locale_raises(tmp_path, raw_dir):
    with pytest.raises(ValueError, match="fr-FR"):
        massive.read_records(raw_dir / TARBALL, locale="fr-FR")
    with pytest.raises(ValueError, match="fr-FR"):
        massive.prepare(tmp_path / "fr-FR", locale="fr-FR", raw_dir=raw_dir)


def test_slot_value_missing_from_utterance_lowers_grounded_rate(tmp_path, raw_dir):
    # item 7 now annotates a value ("elf uhr") that does not occur in its utterance
    ungrounded = [
        (7, "wecke mich um sechs uhr", "wecke mich um [time : elf uhr]", "alarm_set", "test") if row[0] == 7 else row
        for row in DE
    ]
    _make_tarball(raw_dir / TARBALL, {"de-DE": ungrounded})

    out, manifest = _prepare(tmp_path, raw_dir, "de-DE")

    assert manifest["golden_grounded_rate"] == 0.5
    # the item is kept and counted, not dropped
    assert manifest["counts"]["golden"] == 2
    kept = {r["id"]: r for r in _golden(out)}
    assert kept["massive-00007"]["frame"]["slots"] == [{"type": "time", "value": "elf uhr"}]
