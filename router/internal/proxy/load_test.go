package proxy

import (
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"os"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"
)

// Load-test targets (CI runs this on every change to router/), over real TCP with a student that answers at once:
//   - throughput     >= 1,000 requests/s at 64 concurrent clients
//   - p99 overhead   <= 10 ms at 4 concurrent clients: router p99 minus the p99 of calling the student directly.
//     Measured below saturation, because the load generator, router and fake student share the test machine's
//     cores: at 64 clients the router's p99 is mostly CPU queueing on that machine, not latency the router adds.
//   - live heap      <= 64 MiB after the runs
const (
	targetRPS          = 1000.0
	targetP99Overhd    = 10 * time.Millisecond
	targetHeapMiB      = 64.0
	loadConcurrency    = 64
	latencyConcurrency = 4
	defaultLoadCalls   = 20000
)

func runLoad(t *testing.T, url, body string, calls, concurrency int) ([]time.Duration, time.Duration) {
	t.Helper()
	client := &http.Client{Transport: &http.Transport{MaxIdleConnsPerHost: concurrency * 2}}
	lat := make([]time.Duration, calls)
	var next sync.WaitGroup
	jobs := make(chan int, calls)
	for i := 0; i < calls; i++ {
		jobs <- i
	}
	close(jobs)
	start := time.Now()
	errs := make(chan error, concurrency)
	for w := 0; w < concurrency; w++ {
		next.Add(1)
		go func() {
			defer next.Done()
			for i := range jobs {
				t0 := time.Now()
				resp, err := client.Post(url, "application/json", strings.NewReader(body))
				if err != nil {
					errs <- err
					return
				}
				io.Copy(io.Discard, resp.Body)
				resp.Body.Close()
				if resp.StatusCode != 200 {
					errs <- io.ErrUnexpectedEOF
					return
				}
				lat[i] = time.Since(t0)
			}
		}()
	}
	next.Wait()
	elapsed := time.Since(start)
	close(errs)
	for err := range errs {
		t.Fatalf("load request failed: %v", err)
	}
	sort.Slice(lat, func(i, j int) bool { return lat[i] < lat[j] })
	return lat, elapsed
}

func pct(lat []time.Duration, p float64) time.Duration { return lat[int(p*float64(len(lat)-1))] }

func TestLoad(t *testing.T) {
	if testing.Short() || raceEnabled {
		t.Skip("load test skipped in -short mode and under the race detector (its targets are for normal builds)")
	}
	calls := defaultLoadCalls
	if v, err := strconv.Atoi(os.Getenv("MIKAN_LOAD_CALLS")); err == nil && v > 0 {
		calls = v
	}
	e := setup(t, nil)
	e.srv.log = slog.New(slog.NewJSONHandler(io.Discard, nil))
	router := httptest.NewServer(e.h)
	defer router.Close()
	studentURL := strings.TrimSuffix(e.cfg.Student.URL, "/v1") + "/v1/chat/completions"
	body := chatBody("")

	chat := router.URL + "/v1/chat/completions"
	runLoad(t, chat, body, 2000, loadConcurrency) // warm up connections
	_, elapsed := runLoad(t, chat, body, calls, loadConcurrency)
	rps := float64(calls) / elapsed.Seconds()
	direct, _ := runLoad(t, studentURL, body, calls/4, latencyConcurrency)
	lat, _ := runLoad(t, chat, body, calls/4, latencyConcurrency)
	overhead := pct(lat, 0.99) - pct(direct, 0.99)

	runtime.GC()
	var ms runtime.MemStats
	runtime.ReadMemStats(&ms)
	heap := float64(ms.HeapInuse) / (1 << 20)
	t.Logf("%d calls at concurrency %d: %.0f req/s; at concurrency %d: router p50 %v p99 %v, student direct p99 %v, "+
		"overhead p99 %v; heap %.1f MiB", calls, loadConcurrency, rps, latencyConcurrency, pct(lat, 0.5), pct(lat, 0.99),
		pct(direct, 0.99), overhead, heap)
	if e.upstream.calls.Load() != 0 {
		t.Fatalf("every call should have been answered by the student, %d went upstream", e.upstream.calls.Load())
	}
	if rps < targetRPS {
		t.Errorf("throughput %.0f req/s below the target %.0f", rps, targetRPS)
	}
	if overhead > targetP99Overhd {
		t.Errorf("p99 overhead %v above the target %v", overhead, targetP99Overhd)
	}
	if heap > targetHeapMiB {
		t.Errorf("heap %.1f MiB above the target %.0f MiB", heap, targetHeapMiB)
	}
}
