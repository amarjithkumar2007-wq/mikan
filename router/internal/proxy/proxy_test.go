package proxy

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/mikan-research/mikan/router/internal/config"
	"github.com/mikan-research/mikan/router/internal/route"
)

// fakeStudent answers like a vLLM server: content plus per-token logprobs, ending in the end-of-turn token.
type fakeStudent struct {
	mu       sync.Mutex
	content  string
	logprobs []float64
	status   int
	delay    time.Duration
	calls    atomic.Int64
	last     map[string]any
}

func (f *fakeStudent) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	f.calls.Add(1)
	var body map[string]any
	json.NewDecoder(r.Body).Decode(&body)
	f.mu.Lock()
	f.last = body
	content, lps, status, delay := f.content, f.logprobs, f.status, f.delay
	f.mu.Unlock()
	if delay > 0 {
		select {
		case <-time.After(delay):
		case <-r.Context().Done():
			return
		}
	}
	if status != 0 && status != 200 {
		w.WriteHeader(status)
		return
	}
	toks := []map[string]any{}
	for _, lp := range lps {
		toks = append(toks, map[string]any{"token": "t", "logprob": lp})
	}
	toks = append(toks, map[string]any{"token": "<|im_end|>", "logprob": -9.0}) // must be dropped
	json.NewEncoder(w).Encode(map[string]any{
		"choices": []any{map[string]any{"message": map[string]any{"content": content},
			"logprobs": map[string]any{"content": toks}, "finish_reason": "stop"}},
		"usage": map[string]any{"prompt_tokens": 12, "completion_tokens": len(lps), "total_tokens": 12 + len(lps)},
	})
}

type fakeUpstream struct {
	mu       sync.Mutex
	statuses []int // statuses to return in order; then 200
	calls    atomic.Int64
	bodies   [][]byte
	auth     []string
}

func (f *fakeUpstream) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	n := f.calls.Add(1)
	body, _ := io.ReadAll(r.Body)
	f.mu.Lock()
	f.bodies = append(f.bodies, body)
	f.auth = append(f.auth, r.Header.Get("Authorization"))
	status := 200
	if int(n) <= len(f.statuses) {
		status = f.statuses[n-1]
	}
	f.mu.Unlock()
	if status != 200 {
		w.Header().Set("Retry-After", "0")
		w.WriteHeader(status)
		io.WriteString(w, `{"error": "busy"}`)
		return
	}
	var req map[string]any
	json.Unmarshal(body, &req)
	if req["stream"] == true {
		w.Header().Set("Content-Type", "text/event-stream")
		for _, part := range []string{"re", "fund"} {
			io.WriteString(w, `data: {"choices":[{"delta":{"content":"`+part+`"}}]}`+"\n\n")
			w.(http.Flusher).Flush()
		}
		io.WriteString(w, "data: [DONE]\n\n")
		return
	}
	w.Header().Set("Content-Type", "application/json")
	io.WriteString(w, `{"choices":[{"message":{"role":"assistant","content":"top_up"}}],"model":"api-model"}`)
}

type env struct {
	srv      *Server
	h        http.Handler
	student  *fakeStudent
	upstream *fakeUpstream
	cfg      *config.Config
}

func setup(t *testing.T, mutate func(*config.Config)) *env {
	t.Helper()
	st := &fakeStudent{content: "refund", logprobs: []float64{-0.01, -0.02}}
	up := &fakeUpstream{}
	sts, ups := httptest.NewServer(st), httptest.NewServer(up)
	t.Cleanup(func() { sts.Close(); ups.Close() })
	cfg := &config.Config{
		Task:  route.Task{Kind: "labels", Labels: []string{"card_lost", "refund", "top_up"}},
		Route: route.Rule{Aggregate: "min", Threshold: -0.5},
		Student: config.Student{URL: sts.URL + "/v1", Model: "student", System: "Classify the message.",
			StopTokens: []string{"<|im_end|>"}, StructuredOutputs: json.RawMessage(`{"choice":["card_lost","refund","top_up"]}`),
			InputPrefix: "Message:\n"},
		Upstream: config.Upstream{URL: ups.URL + "/v1", MaxRetries: 2},
		Breaker:  config.Breaker{Failures: 2, CooldownMS: 50},
	}
	if mutate != nil {
		mutate(cfg)
	}
	raw, _ := json.Marshal(cfg)
	path := filepath.Join(t.TempDir(), "router.json")
	os.WriteFile(path, raw, 0o600)
	loaded, err := config.Load(path)
	if err != nil {
		t.Fatal(err)
	}
	s := New(loaded, slog.New(slog.NewJSONHandler(io.Discard, nil)))
	s.sleep = func(context.Context, time.Duration) error { return nil }
	return &env{srv: s, h: s.Handler(), student: st, upstream: up, cfg: loaded}
}

func chatBody(extra string) string {
	return `{"model":"api-model","messages":[{"role":"system","content":"long API prompt"},` +
		`{"role":"user","content":"Message:\n  where is my refund "}]` + extra + `}`
}

func (e *env) do(t *testing.T, body string, headers ...string) *httptest.ResponseRecorder {
	t.Helper()
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(body))
	for i := 0; i+1 < len(headers); i += 2 {
		req.Header.Set(headers[i], headers[i+1])
	}
	rec := httptest.NewRecorder()
	e.h.ServeHTTP(rec, req)
	return rec
}

func content(t *testing.T, rec *httptest.ResponseRecorder) string {
	t.Helper()
	var out struct {
		Choices []struct {
			Message struct{ Content string } `json:"message"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &out); err != nil || len(out.Choices) == 0 {
		t.Fatalf("bad response %q", rec.Body.String())
	}
	return out.Choices[0].Message.Content
}

func TestConfidentStudentAnswers(t *testing.T) {
	e := setup(t, nil)
	rec := e.do(t, chatBody(""))
	if rec.Code != 200 || rec.Header().Get("X-Mikan-Route") != "student" || content(t, rec) != "refund" {
		t.Fatalf("got %d %s %q", rec.Code, rec.Header().Get("X-Mikan-Route"), rec.Body.String())
	}
	if e.upstream.calls.Load() != 0 {
		t.Fatal("upstream must not be called")
	}
	// the student gets its own prompt and the input without the wrapper, with logprobs and the constraint
	msgs := e.student.last["messages"].([]any)
	if msgs[0].(map[string]any)["content"] != "Classify the message." || msgs[1].(map[string]any)["content"] != "where is my refund" {
		t.Fatalf("student messages %v", msgs)
	}
	if e.student.last["logprobs"] != true || e.student.last["structured_outputs"] == nil || e.student.last["model"] != "student" {
		t.Fatalf("student request %v", e.student.last)
	}
	if rec.Header().Get("X-Mikan-Score") != "-0.02" { // the end-of-turn token (-9) is not scored
		t.Fatalf("score header %q", rec.Header().Get("X-Mikan-Score"))
	}
}

func TestUnsureOrInvalidStudentEscalates(t *testing.T) {
	for name, set := range map[string]func(*fakeStudent){
		"unsure":  func(f *fakeStudent) { f.logprobs = []float64{-0.01, -2} },
		"invalid": func(f *fakeStudent) { f.content = "refunds" },
		"no-logprobs": func(f *fakeStudent) {
			f.logprobs = nil
		},
	} {
		t.Run(name, func(t *testing.T) {
			e := setup(t, nil)
			set(e.student)
			body := chatBody("")
			rec := e.do(t, body, "Authorization", "Bearer client-key")
			if rec.Header().Get("X-Mikan-Route") != "upstream" || content(t, rec) != "top_up" {
				t.Fatalf("got %s %q", rec.Header().Get("X-Mikan-Route"), rec.Body.String())
			}
			if string(e.upstream.bodies[0]) != body || e.upstream.auth[0] != "Bearer client-key" {
				t.Fatal("the upstream must get the client's request and key unchanged")
			}
		})
	}
}

func TestBypassSkipsTheStudent(t *testing.T) {
	e := setup(t, nil)
	rec := e.do(t, chatBody(`,"tools":[{"type":"function"}]`))
	if rec.Header().Get("X-Mikan-Route") != "bypass" || e.student.calls.Load() != 0 {
		t.Fatal("tool requests must bypass the student")
	}
	rec = e.do(t, `not json`)
	if rec.Header().Get("X-Mikan-Route") != "bypass" {
		t.Fatal("unparsable requests go upstream as they are")
	}
}

func TestStudentFailuresFallBackAndOpenTheBreaker(t *testing.T) {
	e := setup(t, nil)
	e.student.status = 500
	for i := 0; i < 2; i++ {
		if rec := e.do(t, chatBody("")); rec.Header().Get("X-Mikan-Route") != routeFallback || rec.Code != 200 {
			t.Fatalf("call %d: %s %d", i, rec.Header().Get("X-Mikan-Route"), rec.Code)
		}
	}
	before := e.student.calls.Load()
	e.do(t, chatBody("")) // breaker open: the student is not tried
	if e.student.calls.Load() != before {
		t.Fatal("an open breaker must keep calls from the student")
	}
	time.Sleep(60 * time.Millisecond) // cooldown passes; one trial call, which now works
	e.student.status = 0
	if rec := e.do(t, chatBody("")); rec.Header().Get("X-Mikan-Route") != "student" {
		t.Fatalf("half-open trial should reach the student, got %s", rec.Header().Get("X-Mikan-Route"))
	}
	if e.srv.breaker.Open() {
		t.Fatal("a good trial closes the breaker")
	}
}

func TestStudentTimeoutFallsBack(t *testing.T) {
	e := setup(t, func(c *config.Config) { c.Student.TimeoutMS = 30 })
	e.student.delay = 300 * time.Millisecond
	start := time.Now()
	rec := e.do(t, chatBody(""))
	if rec.Header().Get("X-Mikan-Route") != routeFallback || time.Since(start) > 250*time.Millisecond {
		t.Fatalf("timeout fallback took %v (%s)", time.Since(start), rec.Header().Get("X-Mikan-Route"))
	}
	if !strings.Contains(metricsText(e), `mikan_router_student_errors_total{reason="timeout"} 1`) {
		t.Fatal(metricsText(e))
	}
}

func TestUpstreamRetries(t *testing.T) {
	e := setup(t, nil)
	e.student.content = "nope"
	e.upstream.statuses = []int{503, 429}
	rec := e.do(t, chatBody(""))
	if rec.Code != 200 || e.upstream.calls.Load() != 3 {
		t.Fatalf("got %d after %d calls", rec.Code, e.upstream.calls.Load())
	}
	e2 := setup(t, func(c *config.Config) { c.Upstream.MaxRetries = 1 })
	e2.student.content = "nope"
	e2.upstream.statuses = []int{503, 503, 503}
	if rec := e2.do(t, chatBody("")); rec.Code != 503 || e2.upstream.calls.Load() != 2 {
		t.Fatalf("retries exhausted: want the last 503 relayed after 2 calls, got %d after %d", rec.Code, e2.upstream.calls.Load())
	}
	e3 := setup(t, nil)
	e3.student.content = "nope"
	e3.upstream.statuses = []int{400}
	if rec := e3.do(t, chatBody("")); rec.Code != 400 || e3.upstream.calls.Load() != 1 {
		t.Fatal("client errors are not retried")
	}
}

func TestStreaming(t *testing.T) {
	e := setup(t, nil)
	rec := e.do(t, chatBody(`,"stream":true,"stream_options":{"include_usage":true}`))
	body := rec.Body.String()
	if rec.Header().Get("Content-Type") != "text/event-stream" || !strings.Contains(body, `"content":"refund"`) ||
		!strings.Contains(body, `"finish_reason":"stop"`) || !strings.Contains(body, `"usage"`) ||
		!strings.HasSuffix(body, "data: [DONE]\n\n") {
		t.Fatalf("student stream %q", body)
	}
	e.student.logprobs = []float64{-3}
	rec = e.do(t, chatBody(`,"stream":true`))
	if rec.Header().Get("X-Mikan-Route") != "upstream" || !strings.Contains(rec.Body.String(), `"fund"`) {
		t.Fatalf("upstream stream %q", rec.Body.String())
	}
}

func TestUpstreamKeyFromEnvironment(t *testing.T) {
	t.Setenv("TEST_UPSTREAM_KEY", "server-key")
	e := setup(t, func(c *config.Config) { c.Upstream.APIKeyEnv = "TEST_UPSTREAM_KEY" })
	e.student.content = "nope"
	e.do(t, chatBody(""), "Authorization", "Bearer client-key")
	if e.upstream.auth[0] != "Bearer server-key" {
		t.Fatalf("auth %q", e.upstream.auth[0])
	}
}

func TestBodyLimitHealthAndMetrics(t *testing.T) {
	e := setup(t, func(c *config.Config) { c.MaxBodyBytes = 64 })
	if rec := e.do(t, chatBody("")); rec.Code != http.StatusRequestEntityTooLarge {
		t.Fatalf("got %d", rec.Code)
	}
	for _, p := range []string{"/healthz", "/readyz"} {
		rec := httptest.NewRecorder()
		e.h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, p, nil))
		if rec.Code != 200 {
			t.Fatalf("%s: %d", p, rec.Code)
		}
	}
	e2 := setup(t, nil)
	e2.do(t, chatBody(""))
	e2.student.content = "nope"
	e2.do(t, chatBody(""))
	m := metricsText(e2)
	for _, want := range []string{`mikan_router_requests_total{route="student"} 1`, `mikan_router_requests_total{route="upstream"} 1`,
		"mikan_router_student_invalid_total 1", `mikan_router_request_duration_seconds_bucket{route="student",le="+Inf"} 1`,
		"mikan_router_breaker_open 0", "# TYPE mikan_router_student_duration_seconds histogram"} {
		if !strings.Contains(m, want) {
			t.Fatalf("metrics missing %q:\n%s", want, m)
		}
	}
}

func metricsText(e *env) string {
	var b bytes.Buffer
	e.srv.Metrics.Write(&b)
	return b.String()
}

func TestConfigValidationAndEnv(t *testing.T) {
	dir := t.TempDir()
	write := func(c map[string]any) string {
		raw, _ := json.Marshal(c)
		p := filepath.Join(dir, "c.json")
		os.WriteFile(p, raw, 0o600)
		return p
	}
	good := map[string]any{
		"task":     map[string]any{"kind": "labels", "labels": []string{"a", "b"}},
		"route":    map[string]any{"aggregate": "min", "threshold": -0.1},
		"student":  map[string]any{"url": "http://s:8000/v1", "model": "m", "system": "s"},
		"upstream": map[string]any{"url": "https://api.example.com/v1"},
	}
	t.Setenv("MIKAN_STUDENT_URL", "http://other:9000/v1")
	c, err := config.Load(write(good))
	if err != nil || c.Student.URL != "http://other:9000/v1" || c.Listen != ":8080" || c.Student.MaxTokens != 24 {
		t.Fatalf("load: %v %+v", err, c)
	}
	bad := map[string]any{}
	for k, v := range good {
		bad[k] = v
	}
	bad["route"] = map[string]any{"aggregate": "max", "threshold": 0}
	if _, err := config.Load(write(bad)); err == nil {
		t.Fatal("bad aggregate accepted")
	}
	t.Setenv("MIKAN_STUDENT_URL", "ftp://x")
	if _, err := config.Load(write(good)); err == nil {
		t.Fatal("non-http URL accepted")
	}
}

func TestBackoff(t *testing.T) {
	if backoff(1, 1) != 200*time.Millisecond || backoff(3, 1) != 800*time.Millisecond || backoff(10, 1) != 5*time.Second || backoff(2, 0) != 0 {
		t.Fatal("backoff schedule")
	}
}
