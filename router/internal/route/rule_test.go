package route

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"
)

type fixture struct {
	Name        string         `json:"name"`
	Task        Task           `json:"task"`
	Route       Rule           `json:"route"`
	InputPrefix string         `json:"input_prefix"`
	InputSuffix string         `json:"input_suffix"`
	Request     map[string]any `json:"request"`
	Student     struct {
		Content  string    `json:"content"`
		Logprobs []float64 `json:"logprobs"`
	} `json:"student"`
	Expect struct {
		Bypass       *string  `json:"bypass"`
		StudentInput string   `json:"student_input"`
		Answer       string   `json:"answer"`
		Valid        bool     `json:"valid"`
		Score        *float64 `json:"score"`
		Route        string   `json:"route"`
	} `json:"expect"`
}

func loadFixtures(t *testing.T) []fixture {
	t.Helper()
	paths, err := filepath.Glob(filepath.Join("..", "..", "testdata", "*.json"))
	if err != nil || len(paths) == 0 {
		t.Fatalf("no fixtures found (%v)", err)
	}
	var out []fixture
	for _, p := range paths {
		raw, err := os.ReadFile(p)
		if err != nil {
			t.Fatal(err)
		}
		var f fixture
		if err := json.Unmarshal(raw, &f); err != nil {
			t.Fatalf("%s: %v", p, err)
		}
		out = append(out, f)
	}
	return out
}

// TestContractFixtures checks the Go rule against every case the Python rule wrote down.
func TestContractFixtures(t *testing.T) {
	for _, f := range loadFixtures(t) {
		t.Run(f.Name, func(t *testing.T) {
			if err := f.Task.Prepare(); err != nil {
				t.Fatal(err)
			}
			if err := f.Route.Validate(); err != nil {
				t.Fatal(err)
			}
			reason := BypassReason(f.Request)
			if f.Expect.Bypass != nil {
				if reason != *f.Expect.Bypass || f.Expect.Route != Bypass {
					t.Fatalf("bypass = %q, want %q", reason, *f.Expect.Bypass)
				}
				return
			}
			if reason != "" {
				t.Fatalf("bypass = %q, want none", reason)
			}
			if got := StudentInput(f.Request, f.InputPrefix, f.InputSuffix); got != f.Expect.StudentInput {
				t.Fatalf("student input = %q, want %q", got, f.Expect.StudentInput)
			}
			d := Decide(f.Student.Content, f.Student.Logprobs, &f.Task, f.Route)
			if d.Route != f.Expect.Route || d.Valid != f.Expect.Valid || d.Answer != f.Expect.Answer {
				t.Fatalf("got route=%s valid=%v answer=%q, want route=%s valid=%v answer=%q",
					d.Route, d.Valid, d.Answer, f.Expect.Route, f.Expect.Valid, f.Expect.Answer)
			}
			switch {
			case f.Expect.Score == nil:
				if !math.IsInf(d.Score, -1) {
					t.Fatalf("score = %v, want -Inf", d.Score)
				}
			case d.Score != *f.Expect.Score: // bit-identical, not approximately equal
				t.Fatalf("score = %.17g, want %.17g", d.Score, *f.Expect.Score)
			}
		})
	}
}

// TestPySpaceTable pins IsPySpace to Python's str.isspace() code points (listed from CPython).
func TestPySpaceTable(t *testing.T) {
	want := map[rune]bool{}
	for _, r := range []rune{0x9, 0xa, 0xb, 0xc, 0xd, 0x1c, 0x1d, 0x1e, 0x1f, 0x20, 0x85, 0xa0, 0x1680, 0x2000,
		0x2001, 0x2002, 0x2003, 0x2004, 0x2005, 0x2006, 0x2007, 0x2008, 0x2009, 0x200a, 0x2028, 0x2029, 0x202f,
		0x205f, 0x3000} {
		want[r] = true
	}
	for r := rune(0); r <= 0x10ffff; r++ {
		if IsPySpace(r) != want[r] {
			t.Fatalf("IsPySpace(%U) = %v, want %v", r, IsPySpace(r), want[r])
		}
	}
}

func TestPrepareAndValidate(t *testing.T) {
	if (&Task{Kind: "labels", Labels: []string{"a"}}).Prepare() == nil {
		t.Fatal("one label should be refused")
	}
	if (&Task{Kind: "json"}).Prepare() == nil {
		t.Fatal("json task without schema should be refused")
	}
	if (&Task{Kind: "other"}).Prepare() == nil {
		t.Fatal("unknown kind should be refused")
	}
	if (Rule{Aggregate: "max"}).Validate() == nil || (Rule{Aggregate: "min", Threshold: math.Inf(-1)}).Validate() == nil {
		t.Fatal("bad rules should be refused")
	}
}
