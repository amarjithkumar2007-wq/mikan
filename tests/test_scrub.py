import json

import pytest

from mikan.scrub import Scrubber, iban_ok, luhn_ok


@pytest.mark.parametrize("text,entity", [
    ("mail me at jane.doe+bank@example.co.uk please", "EMAIL"),
    ("call +44 20 7946 0958 tomorrow", "PHONE"),
    ("my number is (415) 555-2671", "PHONE"),
    ("whatsapp +91 9855637248", "PHONE"),
    ("whatsapp +919855637248", "PHONE"),
    ("card 4111 1111 1111 1111 was declined", "CREDIT_CARD"),
    ("send to GB82 WEST 1234 5698 7654 32", "IBAN"),
    ("ssn 123-45-6789", "US_SSN"),
    ("login from 192.168.10.4 failed", "IP_ADDRESS"),
])
def test_regex_entities(text, entity):
    s = Scrubber("regex")
    out = s.scrub(text)
    assert f"<{entity}>" in out and out.count("<") == 1


@pytest.mark.parametrize("text", [
    "wake me up at five am this week", "I was charged 100 000 twice", "transfer on 2019-01-02",
    "card ending 1234", "top up 25.00", "order 9855637248 is late", "set an alarm for 7 30", "4111 1111 1111 1112",  # fails Luhn
])
def test_ordinary_text_is_left_alone(text):
    assert Scrubber("regex").scrub(text) == text


def test_checksums():
    assert luhn_ok("4111111111111111") and not luhn_ok("4111111111111112")
    assert iban_ok("GB82WEST12345698765432") and not iban_ok("GB82WEST12345698765433")


def test_record_scrubbing_keeps_json_replies_valid_and_counts_without_values():
    s = Scrubber("regex")
    frame = {"intent": "email_sendemail", "slots": [{"type": "email_address", "value": "bob@example.com"}]}
    text, out = s.scrub_record("email bob@example.com now", json.dumps(frame))
    assert text == "email <EMAIL> now"
    assert json.loads(out)["slots"][0]["value"] == "<EMAIL>"
    s.scrub_record("nothing here", "a")
    assert s.report.as_dict() == {"backend": "regex", "items": 2, "items_changed": 1, "entities": {"EMAIL": 2}}
    assert "bob" not in json.dumps(s.report.as_dict())


def test_none_backend_and_unknown_backend():
    assert Scrubber("none").scrub("bob@example.com") == "bob@example.com"
    with pytest.raises(ValueError):
        Scrubber("magic")


def test_presidio_backend_finds_names():
    pytest.importorskip("presidio_analyzer")
    try:
        s = Scrubber("presidio")
    except (OSError, SystemExit):
        pytest.skip("no spaCy model installed")
    assert "<PERSON>" in s.scrub("please transfer money to John Smith")
