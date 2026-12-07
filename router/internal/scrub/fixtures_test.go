package scrub

import (
	"encoding/json"
	"os"
	"reflect"
	"strings"
	"testing"
)

func TestTrailingTextAfterJSONIsScrubbed(t *testing.T) {
	for _, in := range []string{`{"intent":"x"} contact bob@example.com`, `{"a":1} {"b":"bob@example.com"}`} {
		if out, _ := Output(in); strings.Contains(out, "bob@") {
			t.Errorf("Output(%q) = %q", in, out)
		}
	}
}

// TestMatchesPython checks the contract fixtures written by `python -m mikan.scrub.fixtures`.
func TestMatchesPython(t *testing.T) {
	raw, err := os.ReadFile("testdata/scrub.json")
	if err != nil {
		t.Fatal(err)
	}
	var fx struct{ Text, Output [][2]string }
	if err := json.Unmarshal(raw, &fx); err != nil {
		t.Fatal(err)
	}
	if len(fx.Text) < 100 || len(fx.Output) < 5 {
		t.Fatalf("too few fixtures: %d, %d", len(fx.Text), len(fx.Output))
	}
	for _, c := range fx.Text {
		if out, _ := Text(c[0]); out != c[1] {
			t.Errorf("Text(%q) = %q, Python gives %q", c[0], out, c[1])
		}
	}
	for _, c := range fx.Output {
		out, _ := Output(c[0])
		var a, b any // key order may differ
		if json.Unmarshal([]byte(out), &a) == nil && json.Unmarshal([]byte(c[1]), &b) == nil && reflect.DeepEqual(a, b) {
			continue
		}
		if out != c[1] {
			t.Errorf("Output(%q) = %q, Python gives %q", c[0], out, c[1])
		}
	}
}
