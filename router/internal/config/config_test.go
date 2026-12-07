package config

import (
	"os"
	"path/filepath"
	"testing"
)

func baseConfigJSON(extra string) string {
	return `{
		"task": {"kind": "labels", "labels": ["a", "b"]},
		"route": {"aggregate": "min", "threshold": -0.5},
		"student": {"url": "http://student:8000/v1", "model": "student", "system": "classify"},
		"upstream": {"url": "https://api.example.com/v1"}` + extra + `
	}`
}

func TestShadowConfigValidationAndEnv(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "router.json")

	// Rate > 0 without log_path must fail.
	if err := os.WriteFile(path, []byte(baseConfigJSON(`,"shadow":{"rate":0.1}`)), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := Load(path); err == nil {
		t.Fatal("expected error when shadow.rate > 0 without log_path")
	}

	// Out-of-range rate must fail.
	if err := os.WriteFile(path, []byte(baseConfigJSON(`,"shadow":{"rate":1.5,"log_path":"shadow.jsonl"}`)), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := Load(path); err == nil {
		t.Fatal("expected error when shadow.rate > 1")
	}

	// Valid defaults + env override.
	if err := os.WriteFile(path, []byte(baseConfigJSON("")), 0o600); err != nil {
		t.Fatal(err)
	}
	t.Setenv("MIKAN_SHADOW_RATE", "0.25")
	t.Setenv("MIKAN_SHADOW_LOG_PATH", filepath.Join(dir, "shadow.jsonl"))
	cfg, err := Load(path)
	if err != nil {
		t.Fatalf("Load failed: %v", err)
	}
	if cfg.Shadow.Rate != 0.25 || cfg.Shadow.MaxQueue != 256 || cfg.Shadow.TimeoutMS != cfg.Upstream.TimeoutMS {
		t.Fatalf("unexpected shadow config: %+v", cfg.Shadow)
	}
}
