package proxy

import (
	"fmt"
	"io"
	"math"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
)

// Metrics is a small Prometheus registry (text exposition format 0.0.4), so the proxy has no metrics dependency.
type Metrics struct {
	mu       sync.Mutex
	counters map[string]*atomic.Uint64 // full series name with labels -> value
	help     map[string]string
	hists    map[string]*histogram
	gauges   map[string]func() float64
}

type histogram struct {
	mu      sync.Mutex
	bounds  []float64
	buckets []uint64
	sum     float64
	count   uint64
}

var latencyBuckets = []float64{.001, .0025, .005, .01, .025, .05, .1, .25, .5, 1, 2.5, 5, 10, 30, 60}

func NewMetrics() *Metrics {
	m := &Metrics{counters: map[string]*atomic.Uint64{}, help: map[string]string{}, hists: map[string]*histogram{},
		gauges: map[string]func() float64{}}
	m.help["mikan_router_requests_total"] = "Chat requests by route: student, upstream (escalated), bypass, or upstream_fallback (student unavailable)."
	m.help["mikan_router_student_invalid_total"] = "Student answers outside the task schema (always escalated)."
	m.help["mikan_router_student_errors_total"] = "Failed student calls by reason."
	m.help["mikan_router_upstream_responses_total"] = "Upstream responses by HTTP status class."
	m.help["mikan_router_upstream_retries_total"] = "Upstream retries."
	m.help["mikan_router_request_duration_seconds"] = "End-to-end request latency by route."
	m.help["mikan_router_student_duration_seconds"] = "Student call latency."
	m.help["mikan_router_breaker_open"] = "1 while the student circuit breaker is open or half-open."
	m.help["mikan_router_shadow_sampled_total"] = "Requests selected for shadow monitoring by route."
	m.help["mikan_router_shadow_written_total"] = "Scrubbed shadow pairs written to the shadow log."
	m.help["mikan_router_shadow_dropped_total"] = "Shadow samples dropped by reason and route."
	return m
}

func series(name string, labels ...string) string {
	if len(labels) == 0 {
		return name
	}
	parts := make([]string, 0, len(labels)/2)
	for i := 0; i+1 < len(labels); i += 2 {
		parts = append(parts, fmt.Sprintf("%s=%q", labels[i], labels[i+1]))
	}
	return name + "{" + strings.Join(parts, ",") + "}"
}

// Inc adds one to a counter; labels are key, value pairs.
func (m *Metrics) Inc(name string, labels ...string) {
	key := series(name, labels...)
	m.mu.Lock()
	c, ok := m.counters[key]
	if !ok {
		c = new(atomic.Uint64)
		m.counters[key] = c
	}
	m.mu.Unlock()
	c.Add(1)
}

// Observe records a value (seconds) in a histogram.
func (m *Metrics) Observe(name string, v float64, labels ...string) {
	key := series(name, labels...)
	m.mu.Lock()
	h, ok := m.hists[key]
	if !ok {
		h = &histogram{bounds: latencyBuckets, buckets: make([]uint64, len(latencyBuckets))}
		m.hists[key] = h
	}
	m.mu.Unlock()
	h.mu.Lock()
	for i, b := range h.bounds {
		if v <= b {
			h.buckets[i]++
		}
	}
	h.sum += v
	h.count++
	h.mu.Unlock()
}

// Gauge registers a value read at scrape time.
func (m *Metrics) Gauge(name string, f func() float64) {
	m.mu.Lock()
	m.gauges[name] = f
	m.mu.Unlock()
}

func baseName(s string) string {
	if i := strings.IndexByte(s, '{'); i >= 0 {
		return s[:i]
	}
	return s
}

func withLabel(s, extra string) string {
	if i := strings.IndexByte(s, '{'); i >= 0 {
		return s[:len(s)-1] + "," + extra + "}"
	}
	return s + "{" + extra + "}"
}

// Write prints every series in the text exposition format.
func (m *Metrics) Write(w io.Writer) {
	m.mu.Lock()
	defer m.mu.Unlock()
	seen := map[string]bool{}
	header := func(name, kind string) {
		if !seen[name] {
			seen[name] = true
			if h := m.help[name]; h != "" {
				fmt.Fprintf(w, "# HELP %s %s\n", name, h)
			}
			fmt.Fprintf(w, "# TYPE %s %s\n", name, kind)
		}
	}
	keys := make([]string, 0, len(m.counters))
	for k := range m.counters {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		header(baseName(k), "counter")
		fmt.Fprintf(w, "%s %d\n", k, m.counters[k].Load())
	}
	keys = keys[:0]
	for k := range m.hists {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		name := baseName(k)
		header(name, "histogram")
		h := m.hists[k]
		h.mu.Lock()
		labels := strings.TrimPrefix(k, name)
		for i, b := range h.bounds {
			fmt.Fprintf(w, "%s %d\n", withLabel(name+"_bucket"+labels, fmt.Sprintf("le=%q", trimFloat(b))), h.buckets[i])
		}
		fmt.Fprintf(w, "%s %d\n", withLabel(name+"_bucket"+labels, `le="+Inf"`), h.count)
		fmt.Fprintf(w, "%s_sum%s %g\n%s_count%s %d\n", name, labels, h.sum, name, labels, h.count)
		h.mu.Unlock()
	}
	names := make([]string, 0, len(m.gauges))
	for k := range m.gauges {
		names = append(names, k)
	}
	sort.Strings(names)
	for _, k := range names {
		header(k, "gauge")
		v := m.gauges[k]()
		if math.IsNaN(v) {
			continue
		}
		fmt.Fprintf(w, "%s %g\n", k, v)
	}
}

func trimFloat(f float64) string {
	return strings.TrimRight(strings.TrimRight(fmt.Sprintf("%f", f), "0"), ".")
}
