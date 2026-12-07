package proxy

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/mikan-research/mikan/router/internal/config"
	"github.com/mikan-research/mikan/router/internal/route"
)

func readShadowLines(t *testing.T, path string) []shadowRecord {
	t.Helper()
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read shadow log: %v", err)
	}
	var out []shadowRecord
	for _, line := range strings.Split(strings.TrimSpace(string(raw)), "\n") {
		if line == "" {
			continue
		}
		var rec shadowRecord
		if err := json.Unmarshal([]byte(line), &rec); err != nil {
			t.Fatalf("unmarshal shadow line %q: %v", line, err)
		}
		out = append(out, rec)
	}
	return out
}

func TestShadowSamplingStudentAndUpstreamWithScrubbing(t *testing.T) {
	dir := t.TempDir()
	logPath := filepath.Join(dir, "logs", "shadow.jsonl")
	e := setup(t, func(c *config.Config) {
		c.Shadow = config.Shadow{Rate: 1.0, LogPath: logPath, MaxQueue: 16, TimeoutMS: 2000}
	})

	// 1. Student-served call (streaming client request should still shadow-fetch non-streamed upstream).
	body1 := `{"model":"gpt-4o","stream":true,"messages":[{"role":"user","content":"email me at alice@example.com for refund"}]}`
	req1 := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(body1))
	req1.Header.Set("Authorization", "Bearer client-secret")
	rec1 := httptest.NewRecorder()
	e.h.ServeHTTP(rec1, req1)
	if rec1.Code != http.StatusOK || rec1.Header().Get("X-Mikan-Route") != route.Student {
		t.Fatalf("unexpected student response: status=%d route=%s", rec1.Code, rec1.Header().Get("X-Mikan-Route"))
	}

	// 2. Escalated call (low logprob): upstream is called synchronously once, no duplicate shadow call.
	e.student.mu.Lock()
	e.student.logprobs = []float64{-2.5}
	e.student.mu.Unlock()
	body2 := `{"model":"gpt-4o","messages":[{"role":"user","content":"call +44 20 7946 0958 about card 4111 1111 1111 1111"}]}`
	req2 := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(body2))
	rec2 := httptest.NewRecorder()
	e.h.ServeHTTP(rec2, req2)
	if rec2.Code != http.StatusOK || rec2.Header().Get("X-Mikan-Route") != route.Upstream {
		t.Fatalf("unexpected upstream response: status=%d route=%s", rec2.Code, rec2.Header().Get("X-Mikan-Route"))
	}

	// Drain worker before inspecting file.
	e.srv.Close(context.Background())

	// Exactly 2 upstream calls total: 1 async shadow for req1 + 1 synchronous forward for req2.
	if got := e.upstream.calls.Load(); got != 2 {
		t.Fatalf("upstream calls = %d, want 2", got)
	}
	records := readShadowLines(t, logPath)
	if len(records) != 2 {
		t.Fatalf("shadow records = %d, want 2", len(records))
	}
	if records[0].Route != route.Student { // workers may finish in either order
		records[0], records[1] = records[1], records[0]
	}
	if records[0].Route != route.Student || !records[0].Valid || records[0].StudentPred != "refund" || records[0].APIPred != "top_up" {
		t.Fatalf("unexpected record[0]: %+v", records[0])
	}
	if strings.Contains(records[0].Text, "alice@example.com") || !strings.Contains(records[0].Text, "<EMAIL>") {
		t.Fatalf("email not scrubbed in record[0].Text: %q", records[0].Text)
	}
	if records[1].Route != route.Upstream || !records[1].Valid || records[1].APIPred != "top_up" {
		t.Fatalf("unexpected record[1]: %+v", records[1])
	}
	if strings.Contains(records[1].Text, "4111") || !strings.Contains(records[1].Text, "<PHONE>") || !strings.Contains(records[1].Text, "<CREDIT_CARD>") {
		t.Fatalf("PII not scrubbed in record[1].Text: %q", records[1].Text)
	}
	// Check Prometheus metrics.
	mrec := httptest.NewRecorder()
	e.h.ServeHTTP(mrec, httptest.NewRequest(http.MethodGet, "/metrics", nil))
	metricsBody := mrec.Body.String()
	if !strings.Contains(metricsBody, "mikan_router_shadow_written_total 2") {
		t.Fatalf("missing shadow written metric in:\n%s", metricsBody)
	}
}

func TestShadowSamplingDisabledWhenRateZero(t *testing.T) {
	dir := t.TempDir()
	logPath := filepath.Join(dir, "shadow.jsonl")
	e := setup(t, func(c *config.Config) {
		c.Shadow = config.Shadow{Rate: 0, LogPath: logPath}
	})
	body := `{"model":"gpt-4o","messages":[{"role":"user","content":"refund please"}]}`
	rec := httptest.NewRecorder()
	e.h.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(body)))
	e.srv.Close(context.Background())
	if _, err := os.Stat(logPath); !os.IsNotExist(err) {
		t.Fatalf("shadow log should not exist when rate=0, err=%v", err)
	}
	if e.upstream.calls.Load() != 0 {
		t.Fatalf("upstream should not be called when rate=0")
	}
}

func TestShadowSamplingUpstreamStreamingCapture(t *testing.T) {
	dir := t.TempDir()
	logPath := filepath.Join(dir, "shadow.jsonl")
	e := setup(t, func(c *config.Config) {
		c.Shadow = config.Shadow{Rate: 1.0, LogPath: logPath, MaxQueue: 8, TimeoutMS: 2000}
	})
	e.student.logprobs = []float64{-2.5} // escalate to upstream
	body := `{"model":"gpt-4o","stream":true,"messages":[{"role":"user","content":"refund please"}]}`
	rec := httptest.NewRecorder()
	e.h.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(body)))
	e.srv.Close(context.Background())

	if e.upstream.calls.Load() != 1 {
		t.Fatalf("upstream calls = %d, want 1", e.upstream.calls.Load())
	}
	records := readShadowLines(t, logPath)
	if len(records) != 1 || records[0].APIPred != "refund" {
		t.Fatalf("unexpected streaming shadow record: %+v", records)
	}
}

func TestShadowRetriesUpstream(t *testing.T) {
	logPath := filepath.Join(t.TempDir(), "shadow.jsonl")
	e := setup(t, func(c *config.Config) {
		c.Shadow = config.Shadow{Rate: 1, LogPath: logPath, MaxQueue: 8, TimeoutMS: 5000}
		c.Upstream.MaxRetries = 2
	})
	e.upstream.statuses = []int{503}
	body := `{"model":"gpt-4o","messages":[{"role":"user","content":"refund please"}]}`
	e.h.ServeHTTP(httptest.NewRecorder(), httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(body)))
	e.srv.Close(context.Background())
	if got := readShadowLines(t, logPath); len(got) != 1 {
		t.Fatalf("shadow records = %d, want 1 after a retry", len(got))
	}
}

func TestCutOffStreamIsNotAnAnswer(t *testing.T) {
	chunk := `data: {"choices":[{"delta":{"content":"card_"}}]}` + "\n\n"
	if got, ok := extractUpstreamContent("text/event-stream", []byte(chunk)); ok {
		t.Fatalf("cut-off stream accepted as %q", got)
	}
	for _, end := range []string{"data: [DONE]\n\n", `data: {"choices":[{"delta":{},"finish_reason":"stop"}]}` + "\n\n"} {
		if got, ok := extractUpstreamContent("text/event-stream", []byte(chunk+end)); !ok || got != "card_" {
			t.Fatalf("complete stream: %q %v", got, ok)
		}
	}
}

func TestShadowCloseKeepsItsDeadline(t *testing.T) {
	release := make(chan struct{})
	up := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) { <-release }))
	defer up.Close()
	defer close(release)
	logPath := filepath.Join(t.TempDir(), "shadow.jsonl")
	e := setup(t, func(c *config.Config) {
		c.Shadow = config.Shadow{Rate: 1, LogPath: logPath, MaxQueue: 32, TimeoutMS: 30000}
		c.Upstream.URL = up.URL
	})
	for range 20 {
		e.srv.shadow.enqueue(shadowJob{routeLabel: route.Student, reqBody: []byte("{}")})
	}
	e.srv.shadow.enqueue(shadowJob{routeLabel: route.Upstream, apiPred: "refund", hasAPIPred: true})
	ctx, cancel := context.WithTimeout(context.Background(), 100*time.Millisecond)
	defer cancel()
	start := time.Now()
	e.srv.Close(ctx)
	if d := time.Since(start); d > 3*time.Second {
		t.Fatalf("close took %v", d)
	}
	if got := readShadowLines(t, logPath); len(got) != 1 {
		t.Fatalf("complete pairs written = %d, want 1", len(got))
	}
}
