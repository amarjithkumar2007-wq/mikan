package proxy

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"io"
	"log/slog"
	"maps"
	"math"
	mrand "math/rand/v2"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/mikan-research/mikan/router/internal/config"
	"github.com/mikan-research/mikan/router/internal/route"
	"github.com/mikan-research/mikan/router/internal/scrub"
)

type shadowRecord struct {
	TS          string   `json:"ts"`
	RequestID   string   `json:"request_id"`
	Route       string   `json:"route"`
	Valid       bool     `json:"valid"`
	Score       *float64 `json:"score,omitempty"`
	Text        string   `json:"text"`
	StudentPred string   `json:"student_pred"`
	APIPred     string   `json:"api_pred"`
	PIIScrubbed bool     `json:"pii_scrubbed"`
}

type shadowJob struct {
	requestID   string
	routeLabel  string
	valid       bool
	score       float64
	text        string
	studentPred string
	apiPred     string
	hasAPIPred  bool
	reqBody     []byte
	authHeader  string
	orgHeader   string
	projHeader  string
}

// shadowWorkers bounds how many shadow calls reach the upstream API at once.
const shadowWorkers = 4

type shadowSampler struct {
	rate     float64
	logPath  string
	timeout  time.Duration
	upstream config.Upstream
	client   *http.Client
	metrics  *Metrics
	log      *slog.Logger
	queue    chan shadowJob
	wg       sync.WaitGroup
	fileMu   sync.Mutex
	closeMu  sync.Mutex
	closed   bool
	randFn   func() float64
	ctx      context.Context // cancelled when the drain deadline passes
	cancel   context.CancelFunc
}

func newShadowSampler(cfg *config.Config, client *http.Client, metrics *Metrics, log *slog.Logger) *shadowSampler {
	if cfg.Shadow.Rate <= 0 {
		return nil
	}
	s := &shadowSampler{
		rate:     cfg.Shadow.Rate,
		logPath:  cfg.Shadow.LogPath,
		timeout:  cfg.Shadow.Timeout(),
		upstream: cfg.Upstream,
		client:   client,
		metrics:  metrics,
		log:      log,
		queue:    make(chan shadowJob, cfg.Shadow.MaxQueue),
		randFn:   mrand.Float64,
	}
	s.ctx, s.cancel = context.WithCancel(context.Background())
	if err := s.appendLine(nil); err != nil { // say so now; monitoring never stops the router from serving
		log.Error("shadow_log_not_writable", "path", s.logPath, "error", err.Error())
	}
	s.wg.Add(shadowWorkers)
	for range shadowWorkers {
		go s.worker()
	}
	return s
}

func (s *shadowSampler) shouldSample() bool {
	if s == nil || s.rate <= 0 {
		return false
	}
	if s.rate >= 1 {
		return true
	}
	return s.randFn() < s.rate
}

func (s *shadowSampler) enqueue(job shadowJob) {
	if s == nil {
		return
	}
	s.closeMu.Lock()
	defer s.closeMu.Unlock()
	if s.closed {
		s.drop("closed", job.routeLabel)
		return
	}
	select {
	case s.queue <- job:
		s.metrics.Inc("mikan_router_shadow_sampled_total", "route", job.routeLabel)
	default:
		s.drop("queue_full", job.routeLabel)
	}
}

// close stops sampling and drains the queue. Once ctx is done, calls in flight are cancelled and queued samples that
// still need the API are dropped; pairs already complete are written.
func (s *shadowSampler) close(ctx context.Context) {
	if s == nil {
		return
	}
	s.closeMu.Lock()
	if !s.closed {
		s.closed = true
		close(s.queue)
	}
	s.closeMu.Unlock()
	stop := context.AfterFunc(ctx, s.cancel)
	s.wg.Wait()
	stop()
	s.cancel()
}

// drop counts a lost sample. The route is a label because uneven losses would bias the monitored rates.
func (s *shadowSampler) drop(reason, routeLabel string) {
	s.metrics.Inc("mikan_router_shadow_dropped_total", "reason", reason, "route", routeLabel)
}

func (s *shadowSampler) worker() {
	defer s.wg.Done()
	for job := range s.queue {
		s.process(job)
	}
}

func (s *shadowSampler) process(job shadowJob) {
	apiPred := job.apiPred
	if !job.hasAPIPred {
		var reason string
		apiPred, reason = s.fetchUpstream(job)
		if reason != "" {
			s.drop(reason, job.routeLabel)
			return
		}
	}
	scrubbedText, _ := scrub.Text(job.text)
	scrubbedStudent, _ := scrub.Output(job.studentPred)
	scrubbedAPI, _ := scrub.Output(apiPred)

	var scorePtr *float64
	if !math.IsNaN(job.score) && !math.IsInf(job.score, 0) {
		v := job.score
		scorePtr = &v
	}
	rec := shadowRecord{
		TS:          time.Now().UTC().Format(time.RFC3339Nano),
		RequestID:   job.requestID,
		Route:       job.routeLabel,
		Valid:       job.valid,
		Score:       scorePtr,
		Text:        scrubbedText,
		StudentPred: scrubbedStudent,
		APIPred:     scrubbedAPI,
		PIIScrubbed: true,
	}
	line, err := json.Marshal(rec)
	if err != nil {
		s.drop("marshal_error", job.routeLabel)
		return
	}
	if err := s.appendLine(line); err != nil {
		s.drop("write_error", job.routeLabel)
		s.log.Error("shadow_write", "error", err.Error())
		return
	}
	s.metrics.Inc("mikan_router_shadow_written_total")
}

// fetchUpstream asks the API, retrying like a forwarded call. It returns the answer, or why there is none.
func (s *shadowSampler) fetchUpstream(job shadowJob) (string, string) {
	ctx, cancel := context.WithTimeout(s.ctx, s.timeout)
	defer cancel()
	for attempt := 1; ; attempt++ {
		content, reason, retry := s.fetchOnce(ctx, job)
		if s.ctx.Err() != nil && reason != "" {
			return "", "shutdown"
		}
		if !retry || attempt > s.upstream.MaxRetries || sleepCtx(ctx, backoff(attempt, mrand.Float64())) != nil {
			return content, reason
		}
	}
}

func (s *shadowSampler) fetchOnce(ctx context.Context, job shadowJob) (content, reason string, retry bool) {
	url := strings.TrimRight(s.upstream.URL, "/") + chatPath
	hreq, err := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewReader(job.reqBody))
	if err != nil {
		return "", "bad_request", false
	}
	hreq.Header.Set("Content-Type", "application/json")
	if s.upstream.APIKeyEnv != "" {
		hreq.Header.Set("Authorization", "Bearer "+os.Getenv(s.upstream.APIKeyEnv))
	} else if job.authHeader != "" {
		hreq.Header.Set("Authorization", job.authHeader)
	}
	if job.orgHeader != "" {
		hreq.Header.Set("OpenAI-Organization", job.orgHeader)
	}
	if job.projHeader != "" {
		hreq.Header.Set("OpenAI-Project", job.projHeader)
	}
	resp, err := s.client.Do(hreq)
	if err != nil {
		return "", "upstream_error", true
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		io.Copy(io.Discard, io.LimitReader(resp.Body, 1<<16))
		return "", "upstream_status", retryable(resp.StatusCode)
	}
	body, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if err != nil {
		return "", "upstream_error", true
	}
	answer, ok := extractUpstreamContent(resp.Header.Get("Content-Type"), body)
	if !ok {
		return "", "bad_response", false
	}
	return answer, "", false
}

func (s *shadowSampler) appendLine(line []byte) error {
	s.fileMu.Lock()
	defer s.fileMu.Unlock()
	if dir := filepath.Dir(s.logPath); dir != "" && dir != "." {
		if err := os.MkdirAll(dir, 0o750); err != nil {
			return err
		}
	}
	f, err := os.OpenFile(s.logPath, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o600)
	if err != nil {
		return err
	}
	defer f.Close()
	if line == nil {
		return nil // only checking that the log can be opened
	}
	_, err = f.Write(append(line, '\n'))
	return err
}

func nonStreamBody(req map[string]any) []byte {
	cp := maps.Clone(req)
	cp["stream"] = false
	delete(cp, "stream_options")
	b, _ := json.Marshal(cp)
	return b
}

func extractUpstreamContent(contentType string, raw []byte) (string, bool) {
	if strings.Contains(contentType, "text/event-stream") || bytes.HasPrefix(bytes.TrimSpace(raw), []byte("data:")) {
		var b strings.Builder
		seen, complete := false, false // a stream cut off part-way is not an answer
		sc := bufio.NewScanner(bytes.NewReader(raw))
		sc.Buffer(make([]byte, 4096), 1<<20)
		for sc.Scan() {
			line := strings.TrimSpace(sc.Text())
			if !strings.HasPrefix(line, "data:") {
				continue
			}
			payload := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
			if payload == "[DONE]" {
				complete = true
				continue
			}
			var chunk struct {
				Choices []struct {
					Delta struct {
						Content *string `json:"content"`
					} `json:"delta"`
					FinishReason string `json:"finish_reason"`
				} `json:"choices"`
			}
			if json.Unmarshal([]byte(payload), &chunk) != nil || len(chunk.Choices) == 0 {
				continue
			}
			if c := chunk.Choices[0].Delta.Content; c != nil {
				b.WriteString(*c)
				seen = true
			}
			complete = complete || chunk.Choices[0].FinishReason != ""
		}
		if seen && complete {
			return b.String(), true
		}
		return "", false
	}
	var out struct {
		Choices []struct {
			Message struct {
				Content *string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
	}
	if json.Unmarshal(raw, &out) != nil || len(out.Choices) == 0 || out.Choices[0].Message.Content == nil {
		return "", false
	}
	return *out.Choices[0].Message.Content, true
}

func studentShadowPred(d route.Decision, rawContent string) string {
	if d.Valid {
		return d.Answer
	}
	return rawContent
}
