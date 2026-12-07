// Package proxy is the OpenAI-compatible routing proxy: the student answers first, and the call goes to the
// upstream API when the student's answer is invalid or not confident enough (internal/route), when the request
// is not one the student handles, or when the student is unavailable.
//
// The proxy is stateless (scale it by replicas) and applies a frozen rule; it computes no statistics.
package proxy

import (
	"bytes"
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"math"
	mrand "math/rand/v2"
	"net"
	"net/http"
	"os"
	"strconv"
	"strings"
	"time"

	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/codes"
	"go.opentelemetry.io/otel/propagation"
	"go.opentelemetry.io/otel/trace"

	"github.com/mikan-research/mikan/router/internal/config"
	"github.com/mikan-research/mikan/router/internal/route"
)

const (
	routeFallback = "upstream_fallback" // the student was unavailable
	chatPath      = "/chat/completions"
)

// Server holds the frozen configuration and the shared clients; it is safe for concurrent use.
type Server struct {
	cfg      *config.Config
	student  *http.Client
	upstream *http.Client
	breaker  *Breaker
	shadow   *shadowSampler
	Metrics  *Metrics
	log      *slog.Logger
	tracer   trace.Tracer
	prop     propagation.TextMapPropagator
	stops    map[string]bool
	sleep    func(context.Context, time.Duration) error
}

// New builds a server. The transports keep connections alive, so a replica reuses them across requests.
func New(cfg *config.Config, log *slog.Logger) *Server {
	transport := func(header time.Duration) *http.Transport {
		return &http.Transport{
			Proxy:                 http.ProxyFromEnvironment,
			DialContext:           (&net.Dialer{Timeout: 5 * time.Second, KeepAlive: 30 * time.Second}).DialContext,
			MaxIdleConns:          512,
			MaxIdleConnsPerHost:   256,
			IdleConnTimeout:       90 * time.Second,
			ResponseHeaderTimeout: header,
			ForceAttemptHTTP2:     true,
		}
	}
	s := &Server{
		cfg:      cfg,
		student:  &http.Client{Transport: transport(cfg.Student.Timeout())},
		upstream: &http.Client{Transport: transport(cfg.Upstream.Timeout())},
		breaker:  NewBreaker(cfg.Breaker.Failures, cfg.Breaker.Cooldown()),
		Metrics:  NewMetrics(),
		log:      log,
		tracer:   otel.Tracer("github.com/mikan-research/mikan/router"),
		prop:     propagation.TraceContext{},
		stops:    map[string]bool{},
		sleep:    sleepCtx,
	}
	s.shadow = newShadowSampler(cfg, s.upstream, s.Metrics, log)
	for _, t := range cfg.Student.StopTokens {
		s.stops[t] = true
	}
	s.Metrics.Gauge("mikan_router_breaker_open", func() float64 {
		if s.breaker.Open() {
			return 1
		}
		return 0
	})
	return s
}

// Close flushes and stops background workers such as the shadow sampler, until ctx is done at the latest.
func (s *Server) Close(ctx context.Context) {
	s.shadow.close(ctx)
}

// Handler returns the HTTP routes: the chat endpoint, health, readiness and metrics.
func (s *Server) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("POST /v1/chat/completions", s.chat)
	mux.HandleFunc("GET /healthz", func(w http.ResponseWriter, _ *http.Request) { io.WriteString(w, "ok\n") })
	mux.HandleFunc("GET /readyz", func(w http.ResponseWriter, _ *http.Request) {
		// Ready whenever the config is loaded: with the student down, every call still goes upstream.
		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(map[string]any{"ready": true, "student_breaker_open": s.breaker.Open()})
	})
	mux.HandleFunc("GET /metrics", func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/plain; version=0.0.4")
		s.Metrics.Write(w)
	})
	return mux
}

type outcome struct {
	route, reason   string
	valid           bool
	score           float64
	status          int
	studentMS       float64
	upstreamAttempt int
}

func (s *Server) chat(w http.ResponseWriter, r *http.Request) {
	start := time.Now()
	ctx := s.prop.Extract(r.Context(), propagation.HeaderCarrier(r.Header))
	ctx, span := s.tracer.Start(ctx, "router.chat", trace.WithSpanKind(trace.SpanKindServer))
	defer span.End()
	id := newID()
	w.Header().Set("X-Mikan-Request-Id", id)
	o := &outcome{score: math.NaN()}
	defer func() {
		s.Metrics.Inc("mikan_router_requests_total", "route", o.route)
		s.Metrics.Observe("mikan_router_request_duration_seconds", time.Since(start).Seconds(), "route", o.route)
		span.SetAttributes(attribute.String("mikan.route", o.route), attribute.String("mikan.reason", o.reason),
			attribute.Int("http.response.status_code", o.status))
		attrs := []any{"request_id", id, "route", o.route, "status", o.status,
			"duration_ms", float64(time.Since(start).Microseconds()) / 1000}
		if sc := span.SpanContext(); sc.HasTraceID() {
			attrs = append(attrs, "trace_id", sc.TraceID().String())
		}
		if o.reason != "" {
			attrs = append(attrs, "reason", o.reason)
		}
		if o.route == route.Student || o.route == route.Upstream {
			attrs = append(attrs, "valid", o.valid, "student_ms", o.studentMS)
			if !math.IsInf(o.score, 0) && !math.IsNaN(o.score) {
				attrs = append(attrs, "score", o.score)
			}
		}
		if o.upstreamAttempt > 0 {
			attrs = append(attrs, "upstream_attempts", o.upstreamAttempt)
		}
		s.log.Info("chat", attrs...) // never the request or answer text
	}()

	body, err := io.ReadAll(http.MaxBytesReader(w, r.Body, s.cfg.MaxBodyBytes))
	if err != nil {
		o.route, o.reason, o.status = route.Bypass, "body_too_large", http.StatusRequestEntityTooLarge
		writeError(w, o.status, "request body too large")
		return
	}
	var req map[string]any
	if json.Unmarshal(body, &req) != nil {
		o.route, o.reason = route.Bypass, "unparsable" // let the upstream API answer as it would
		o.status, o.upstreamAttempt = s.forward(ctx, w, r, body, route.Bypass)
		return
	}
	stream := req["stream"] == true
	if reason := route.BypassReason(req); reason != "" {
		o.route, o.reason = route.Bypass, reason
		o.status, o.upstreamAttempt = s.forward(ctx, w, r, body, route.Bypass)
		return
	}
	if !s.breaker.Allow() {
		o.route, o.reason = routeFallback, "breaker_open"
		o.status, o.upstreamAttempt = s.forward(ctx, w, r, body, routeFallback)
		return
	}

	t0 := time.Now()
	reply, err := s.askStudent(ctx, req)
	o.studentMS = float64(time.Since(t0).Microseconds()) / 1000
	s.Metrics.Observe("mikan_router_student_duration_seconds", time.Since(t0).Seconds())
	if err != nil {
		s.breaker.Failure()
		reason := studentErrReason(err)
		s.Metrics.Inc("mikan_router_student_errors_total", "reason", reason)
		o.route, o.reason = routeFallback, "student_"+reason
		o.status, o.upstreamAttempt = s.forward(ctx, w, r, body, routeFallback)
		return
	}
	s.breaker.Success()
	d := route.Decide(reply.content, reply.logprobs, &s.cfg.Task, s.cfg.Route)
	o.valid, o.score = d.Valid, d.Score
	span.SetAttributes(attribute.Bool("mikan.valid", d.Valid))
	if !d.Valid {
		s.Metrics.Inc("mikan_router_student_invalid_total")
	}
	if d.Route == route.Student {
		o.route, o.status = route.Student, http.StatusOK
		model, _ := req["model"].(string)
		s.answer(w, req, stream, model, d, reply.usage)
		if s.shadow.shouldSample() {
			s.shadow.enqueue(shadowJob{
				requestID:   id,
				routeLabel:  route.Student,
				valid:       d.Valid,
				score:       d.Score,
				text:        route.StudentInput(req, s.cfg.Student.InputPrefix, s.cfg.Student.InputSuffix),
				studentPred: studentShadowPred(d, reply.content),
				reqBody:     nonStreamBody(req),
				authHeader:  r.Header.Get("Authorization"),
				orgHeader:   r.Header.Get("OpenAI-Organization"),
				projHeader:  r.Header.Get("OpenAI-Project"),
			})
		}
		return
	}
	o.route = route.Upstream
	sampled := s.shadow.shouldSample()
	var capBody []byte
	var capType string
	o.status, o.upstreamAttempt, capType, capBody = s.forwardCapture(ctx, w, r, body, route.Upstream, sampled)
	if sampled {
		if apiPred, ok := extractUpstreamContent(capType, capBody); ok && o.status == http.StatusOK {
			s.shadow.enqueue(shadowJob{
				requestID:   id,
				routeLabel:  route.Upstream,
				valid:       d.Valid,
				score:       d.Score,
				text:        route.StudentInput(req, s.cfg.Student.InputPrefix, s.cfg.Student.InputSuffix),
				studentPred: studentShadowPred(d, reply.content),
				apiPred:     apiPred,
				hasAPIPred:  true,
			})
		} else {
			s.shadow.drop("bad_response", route.Upstream)
		}
	}
}

type studentReply struct {
	content  string
	logprobs []float64
	usage    json.RawMessage
}

var errBadResponse = errors.New("bad student response")

func studentErrReason(err error) string {
	switch {
	case errors.Is(err, context.DeadlineExceeded):
		return "timeout"
	case errors.Is(err, errBadResponse):
		return "bad_response"
	}
	var se statusError
	if errors.As(err, &se) {
		return "http_" + strconv.Itoa(int(se))
	}
	return "unreachable"
}

type statusError int

func (e statusError) Error() string { return "student returned HTTP " + strconv.Itoa(int(e)) }

// askStudent sends the student exactly what it was trained on: its own prompt and the input text.
func (s *Server) askStudent(ctx context.Context, req map[string]any) (*studentReply, error) {
	ctx, span := s.tracer.Start(ctx, "router.student", trace.WithSpanKind(trace.SpanKindClient))
	defer span.End()
	ctx, cancel := context.WithTimeout(ctx, s.cfg.Student.Timeout())
	defer cancel()
	st := s.cfg.Student
	payload := map[string]any{
		"model": st.Model,
		"messages": []map[string]string{
			{"role": "system", "content": st.System},
			{"role": "user", "content": route.StudentInput(req, st.InputPrefix, st.InputSuffix)},
		},
		"temperature": 0, "max_tokens": st.MaxTokens, "logprobs": true, "stream": false,
	}
	if len(st.StructuredOutputs) > 0 {
		payload["structured_outputs"] = st.StructuredOutputs
	}
	raw, _ := json.Marshal(payload)
	hreq, err := http.NewRequestWithContext(ctx, http.MethodPost, strings.TrimRight(st.URL, "/")+chatPath, bytes.NewReader(raw))
	if err != nil {
		return nil, err
	}
	hreq.Header.Set("Content-Type", "application/json")
	if st.APIKeyEnv != "" {
		hreq.Header.Set("Authorization", "Bearer "+os.Getenv(st.APIKeyEnv))
	}
	s.prop.Inject(ctx, propagation.HeaderCarrier(hreq.Header))
	resp, err := s.student.Do(hreq)
	if err != nil {
		span.SetStatus(codes.Error, "unreachable")
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		io.Copy(io.Discard, io.LimitReader(resp.Body, 1<<16))
		span.SetStatus(codes.Error, resp.Status)
		return nil, statusError(resp.StatusCode)
	}
	var out struct {
		Choices []struct {
			Message struct {
				Content *string `json:"content"`
			} `json:"message"`
			Logprobs *struct {
				Content []struct {
					Token   string  `json:"token"`
					Logprob float64 `json:"logprob"`
				} `json:"content"`
			} `json:"logprobs"`
		} `json:"choices"`
		Usage json.RawMessage `json:"usage"`
	}
	if err := json.NewDecoder(io.LimitReader(resp.Body, 1<<22)).Decode(&out); err != nil || len(out.Choices) == 0 ||
		out.Choices[0].Message.Content == nil {
		return nil, errBadResponse
	}
	c := out.Choices[0]
	var lps []float64
	if c.Logprobs != nil {
		toks := c.Logprobs.Content
		end := len(toks)
		for end > 0 && s.stops[toks[end-1].Token] { // the end-of-turn token is not part of the answer
			end--
		}
		lps = make([]float64, end)
		for i := 0; i < end; i++ {
			lps[i] = toks[i].Logprob
		}
	}
	return &studentReply{content: *c.Message.Content, logprobs: lps, usage: out.Usage}, nil
}

// answer writes the student's answer as an OpenAI chat completion (or its stream).
func (s *Server) answer(w http.ResponseWriter, req map[string]any, stream bool, model string, d route.Decision,
	usage json.RawMessage) {
	if model == "" {
		model = s.cfg.Student.Model
	}
	id, created := "chatcmpl-mikan-"+newID(), time.Now().Unix()
	w.Header().Set("X-Mikan-Route", route.Student)
	w.Header().Set("X-Mikan-Score", strconv.FormatFloat(d.Score, 'g', -1, 64))
	if !stream {
		w.Header().Set("Content-Type", "application/json")
		resp := map[string]any{
			"id": id, "object": "chat.completion", "created": created, "model": model,
			"choices": []any{map[string]any{"index": 0, "finish_reason": "stop", "logprobs": nil,
				"message": map[string]any{"role": "assistant", "content": d.Answer}}},
		}
		if len(usage) > 0 {
			resp["usage"] = usage
		}
		json.NewEncoder(w).Encode(resp)
		return
	}
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	chunk := func(delta map[string]any, finish any) {
		b, _ := json.Marshal(map[string]any{"id": id, "object": "chat.completion.chunk", "created": created,
			"model": model, "choices": []any{map[string]any{"index": 0, "delta": delta, "finish_reason": finish}}})
		fmt.Fprintf(w, "data: %s\n\n", b)
	}
	chunk(map[string]any{"role": "assistant", "content": d.Answer}, nil)
	chunk(map[string]any{}, "stop")
	if opts, _ := req["stream_options"].(map[string]any); opts != nil && opts["include_usage"] == true && len(usage) > 0 {
		b, _ := json.Marshal(map[string]any{"id": id, "object": "chat.completion.chunk", "created": created,
			"model": model, "choices": []any{}, "usage": usage})
		fmt.Fprintf(w, "data: %s\n\n", b)
	}
	io.WriteString(w, "data: [DONE]\n\n")
	if f, ok := w.(http.Flusher); ok {
		f.Flush()
	}
}

func retryable(status int) bool {
	return status == http.StatusTooManyRequests || status == http.StatusBadGateway ||
		status == http.StatusServiceUnavailable || status == http.StatusGatewayTimeout || status == http.StatusInternalServerError
}

// forward is forwardCapture without keeping the response.
func (s *Server) forward(ctx context.Context, w http.ResponseWriter, r *http.Request, body []byte, label string) (int, int) {
	status, attempt, _, _ := s.forwardCapture(ctx, w, r, body, label, false)
	return status, attempt
}

// forwardCapture sends the client's original request to the upstream API and relays the response (streams included).
// Retries happen only before anything is written to the client. Returns the status and the attempts made.
// When capture is true and the upstream responds 200 OK, it retains up to 1 MiB of the response for shadow logging.
func (s *Server) forwardCapture(ctx context.Context, w http.ResponseWriter, r *http.Request, body []byte, label string,
	capture bool) (int, int, string, []byte) {
	ctx, span := s.tracer.Start(ctx, "router.upstream", trace.WithSpanKind(trace.SpanKindClient))
	defer span.End()
	up := s.cfg.Upstream
	var resp *http.Response
	attempt := 0
	for {
		attempt++
		hreq, err := http.NewRequestWithContext(ctx, http.MethodPost, strings.TrimRight(up.URL, "/")+chatPath, bytes.NewReader(body))
		if err != nil {
			writeError(w, http.StatusBadGateway, "bad upstream URL")
			return http.StatusBadGateway, attempt, "", nil
		}
		hreq.Header.Set("Content-Type", "application/json")
		if up.APIKeyEnv != "" {
			hreq.Header.Set("Authorization", "Bearer "+os.Getenv(up.APIKeyEnv))
		} else if a := r.Header.Get("Authorization"); a != "" {
			hreq.Header.Set("Authorization", a)
		}
		for _, h := range []string{"OpenAI-Organization", "OpenAI-Project", "Accept"} {
			if v := r.Header.Get(h); v != "" {
				hreq.Header.Set(h, v)
			}
		}
		s.prop.Inject(ctx, propagation.HeaderCarrier(hreq.Header))
		resp, err = s.upstream.Do(hreq)
		status := 0
		if err == nil {
			status = resp.StatusCode
		}
		if (err == nil && !retryable(status)) || attempt > up.MaxRetries || ctx.Err() != nil {
			if err != nil {
				s.Metrics.Inc("mikan_router_upstream_responses_total", "class", "error")
				span.SetStatus(codes.Error, "upstream unreachable")
				writeError(w, http.StatusBadGateway, "upstream unreachable")
				return http.StatusBadGateway, attempt, "", nil
			}
			break
		}
		wait := backoff(attempt, mrand.Float64())
		if err == nil {
			if ra, perr := strconv.Atoi(resp.Header.Get("Retry-After")); perr == nil && ra >= 0 {
				wait = min(time.Duration(ra)*time.Second, 10*time.Second)
			}
			io.Copy(io.Discard, io.LimitReader(resp.Body, 1<<16))
			resp.Body.Close()
		}
		s.Metrics.Inc("mikan_router_upstream_retries_total")
		if s.sleep(ctx, wait) != nil {
			writeError(w, http.StatusGatewayTimeout, "client went away")
			return http.StatusGatewayTimeout, attempt, "", nil
		}
	}
	defer resp.Body.Close()
	s.Metrics.Inc("mikan_router_upstream_responses_total", "class", strconv.Itoa(resp.StatusCode/100)+"xx")
	for _, h := range []string{"Content-Type", "Cache-Control", "X-Request-Id", "Openai-Processing-Ms", "Retry-After"} {
		if v := resp.Header.Get(h); v != "" {
			w.Header().Set(h, v)
		}
	}
	w.Header().Set("X-Mikan-Route", label)
	w.WriteHeader(resp.StatusCode)
	flusher, _ := w.(http.Flusher)
	buf := make([]byte, 16<<10)
	var capBuf bytes.Buffer
	const maxCap = 1 << 20
	for {
		n, err := resp.Body.Read(buf)
		if n > 0 {
			if capture && resp.StatusCode == http.StatusOK && capBuf.Len() < maxCap {
				rem := maxCap - capBuf.Len()
				capBuf.Write(buf[:min(n, rem)])
			}
			if _, werr := w.Write(buf[:n]); werr != nil {
				break
			}
			if flusher != nil {
				flusher.Flush()
			}
		}
		if err != nil {
			break
		}
	}
	if resp.StatusCode >= 500 {
		span.SetStatus(codes.Error, resp.Status)
	}
	return resp.StatusCode, attempt, resp.Header.Get("Content-Type"), capBuf.Bytes()
}

// backoff is exponential with full jitter: up to 200 ms, 400 ms, 800 ms ... capped at 5 s.
func backoff(attempt int, jitter float64) time.Duration {
	ceiling := min(200*time.Millisecond<<(attempt-1), 5*time.Second)
	return time.Duration(jitter * float64(ceiling))
}

func sleepCtx(ctx context.Context, d time.Duration) error {
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-t.C:
		return nil
	}
}

func writeError(w http.ResponseWriter, status int, msg string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	json.NewEncoder(w).Encode(map[string]any{"error": map[string]any{"message": msg, "type": "mikan_router"}})
}

func newID() string {
	b := make([]byte, 8)
	rand.Read(b)
	return hex.EncodeToString(b)
}
