package scrub

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestRegexEntities(t *testing.T) {
	cases := []struct {
		text   string
		entity string
	}{
		{"mail me at jane.doe+bank@example.co.uk please", "EMAIL"},
		{"call +44 20 7946 0958 tomorrow", "PHONE"},
		{"my number is (415) 555-2671", "PHONE"},
		{"whatsapp +91 9855637248", "PHONE"},
		{"whatsapp +919855637248", "PHONE"},
		{"card 4111 1111 1111 1111 was declined", "CREDIT_CARD"},
		{"send to GB82 WEST 1234 5698 7654 32", "IBAN"},
		{"ssn 123-45-6789", "US_SSN"},
		{"login from 192.168.10.4 failed", "IP_ADDRESS"},
	}
	for _, tc := range cases {
		out, changed := Text(tc.text)
		if !changed || !strings.Contains(out, "<"+tc.entity+">") || strings.Count(out, "<") != 1 {
			t.Fatalf("Text(%q) = (%q, %v), expected <%s>", tc.text, out, changed, tc.entity)
		}
	}
}

func TestOrdinaryTextLeftAlone(t *testing.T) {
	clean := []string{
		"wake me up at five am this week",
		"I was charged 100 000 twice",
		"transfer on 2019-01-02",
		"card ending 1234",
		"top up 25.00",
		"order 9855637248 is late",
		"set an alarm for 7 30",
		"4111 1111 1111 1112", // fails Luhn
		"user+tag@localhost",
		"abc+1234567890",
	}
	for _, text := range clean {
		out, changed := Text(text)
		if changed || out != text {
			t.Fatalf("Text(%q) = (%q, %v), want unchanged", text, out, changed)
		}
	}
}

func TestChecksums(t *testing.T) {
	if !LuhnOK("4111111111111111") || LuhnOK("4111111111111112") {
		t.Fatal("LuhnOK mismatch")
	}
	if !IBANOK("GB82WEST12345698765432") || IBANOK("GB82WEST12345698765433") {
		t.Fatal("IBANOK mismatch")
	}
}

func TestOutputPreservesJSONAndUnchanged(t *testing.T) {
	raw := `{"intent":"email_sendemail","slots":[{"type":"email_address","value":"bob@example.com"}]}`
	out, changed := Output(raw)
	if !changed {
		t.Fatal("expected JSON output to be scrubbed")
	}
	var parsed map[string]any
	if err := json.Unmarshal([]byte(out), &parsed); err != nil {
		t.Fatalf("scrubbed output invalid JSON: %v (%s)", err, out)
	}
	slots := parsed["slots"].([]any)
	val := slots[0].(map[string]any)["value"].(string)
	if val != "<EMAIL>" {
		t.Fatalf("slot value = %q, want <EMAIL>", val)
	}

	unchangedRaw := `{"intent":"balance","slots":[]}`
	out2, changed2 := Output(unchangedRaw)
	if changed2 || out2 != unchangedRaw {
		t.Fatalf("Output(%q) = (%q, %v), want exact original", unchangedRaw, out2, changed2)
	}
}
