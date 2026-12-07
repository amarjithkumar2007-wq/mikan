// Package config loads the router configuration: a JSON file (written by `mikan route config` from the frozen
// task, route file and student prompt), with deployment settings overridable from the environment.
//
// The routing rule, threshold, schema and student prompt come only from the file: they are what was evaluated,
// so a deployment cannot change them with an environment variable. URLs, the listen address and API key
// variables can be set per environment.
package config

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"net/url"
	"os"
	"strconv"
	"strings"
	"time"

	"github.com/mikan-research/mikan/router/internal/route"
)

type Student struct {
	URL               string          `json:"url"` // OpenAI-compatible base URL, e.g. http://student:8000/v1
	Model             string          `json:"model"`
	System            string          `json:"system"` // the student prompt it was trained with
	MaxTokens         int             `json:"max_tokens"`
	TimeoutMS         int             `json:"timeout_ms"`
	APIKeyEnv         string          `json:"api_key_env,omitempty"`
	StructuredOutputs json.RawMessage `json:"structured_outputs,omitempty"` // vLLM: {"choice": [...]} or {"json": schema}
	StopTokens        []string        `json:"stop_tokens,omitempty"`        // trailing logprob tokens to drop, e.g. <|im_end|>
	InputPrefix       string          `json:"input_prefix,omitempty"`
	InputSuffix       string          `json:"input_suffix,omitempty"`
}

type Upstream struct {
	URL        string `json:"url"` // OpenAI-compatible base URL of the API the student stands in for
	TimeoutMS  int    `json:"timeout_ms"`
	MaxRetries int    `json:"max_retries"`
	APIKeyEnv  string `json:"api_key_env,omitempty"` // if empty, the client's Authorization header is passed on
}

type Breaker struct {
	Failures   int `json:"failures"`    // consecutive student failures that open the breaker
	CooldownMS int `json:"cooldown_ms"` // how long it stays open before one trial call
}

type Shadow struct {
	Rate      float64 `json:"rate"`                 // share [0, 1] of eligible requests shadow-sampled for monitoring
	LogPath   string  `json:"log_path,omitempty"`   // JSONL path for scrubbed (input, student, api) shadow pairs
	TimeoutMS int     `json:"timeout_ms,omitempty"` // async shadow upstream call timeout (default: upstream.timeout_ms)
	MaxQueue  int     `json:"max_queue,omitempty"`  // bounded async queue size (default: 256)
}

type Config struct {
	Listen       string     `json:"listen"`
	Task         route.Task `json:"task"`
	Route        route.Rule `json:"route"`
	Student      Student    `json:"student"`
	Upstream     Upstream   `json:"upstream"`
	Breaker      Breaker    `json:"breaker"`
	Shadow       Shadow     `json:"shadow,omitempty"`
	MaxBodyBytes int64      `json:"max_body_bytes"`
	Provenance   any        `json:"provenance,omitempty"` // hashes of the task config and route file it was built from
}

func (s Student) Timeout() time.Duration  { return time.Duration(s.TimeoutMS) * time.Millisecond }
func (u Upstream) Timeout() time.Duration { return time.Duration(u.TimeoutMS) * time.Millisecond }
func (b Breaker) Cooldown() time.Duration { return time.Duration(b.CooldownMS) * time.Millisecond }
func (s Shadow) Timeout() time.Duration   { return time.Duration(s.TimeoutMS) * time.Millisecond }

// Load reads the file, applies environment overrides and defaults, and validates the result.
func Load(path string) (*Config, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var c Config
	if err := json.Unmarshal(raw, &c); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	if err := c.applyEnv(os.Getenv); err != nil {
		return nil, err
	}
	c.defaults()
	return &c, c.Validate()
}

func (c *Config) applyEnv(get func(string) string) error {
	set := map[string]*string{
		"MIKAN_ROUTER_LISTEN":   &c.Listen,
		"MIKAN_STUDENT_URL":     &c.Student.URL,
		"MIKAN_UPSTREAM_URL":    &c.Upstream.URL,
		"MIKAN_SHADOW_LOG_PATH": &c.Shadow.LogPath,
	}
	for k, p := range set {
		if v := get(k); v != "" {
			*p = v
		}
	}
	if v := get("MIKAN_SHADOW_RATE"); v != "" {
		f, err := strconv.ParseFloat(v, 64)
		if err != nil {
			return fmt.Errorf("MIKAN_SHADOW_RATE: %w", err)
		}
		c.Shadow.Rate = f
	}
	ints := map[string]*int{
		"MIKAN_STUDENT_TIMEOUT_MS":   &c.Student.TimeoutMS,
		"MIKAN_UPSTREAM_TIMEOUT_MS":  &c.Upstream.TimeoutMS,
		"MIKAN_UPSTREAM_MAX_RETRIES": &c.Upstream.MaxRetries,
	}
	for k, p := range ints {
		if v := get(k); v != "" {
			n, err := strconv.Atoi(v)
			if err != nil {
				return fmt.Errorf("%s: %w", k, err)
			}
			*p = n
		}
	}
	return nil
}

func (c *Config) defaults() {
	if c.Listen == "" {
		c.Listen = ":8080"
	}
	if c.Student.MaxTokens == 0 {
		c.Student.MaxTokens = 24
		if c.Task.Kind == "frames" {
			c.Student.MaxTokens = 160
		}
	}
	if c.Student.TimeoutMS == 0 {
		c.Student.TimeoutMS = 2000
	}
	if c.Upstream.TimeoutMS == 0 {
		c.Upstream.TimeoutMS = 60000
	}
	if c.Breaker.Failures == 0 {
		c.Breaker.Failures = 5
	}
	if c.Breaker.CooldownMS == 0 {
		c.Breaker.CooldownMS = 10000
	}
	if c.Shadow.TimeoutMS == 0 {
		c.Shadow.TimeoutMS = c.Upstream.TimeoutMS
	}
	if c.Shadow.MaxQueue == 0 {
		c.Shadow.MaxQueue = 256
	}
	if c.MaxBodyBytes == 0 {
		c.MaxBodyBytes = 1 << 20
	}
}

// Validate checks the config is complete and internally consistent.
func (c *Config) Validate() error {
	if err := c.Task.Prepare(); err != nil {
		return fmt.Errorf("task: %w", err)
	}
	if err := c.Route.Validate(); err != nil {
		return fmt.Errorf("route: %w", err)
	}
	for name, u := range map[string]string{"student.url": c.Student.URL, "upstream.url": c.Upstream.URL} {
		p, err := url.Parse(u)
		if err != nil || (p.Scheme != "http" && p.Scheme != "https") || p.Host == "" {
			return fmt.Errorf("%s must be an http(s) URL, got %q", name, u)
		}
	}
	if c.Student.Model == "" || c.Student.System == "" {
		return errors.New("student.model and student.system are required")
	}
	if c.Upstream.MaxRetries < 0 || c.Upstream.MaxRetries > 5 {
		return errors.New("upstream.max_retries must be between 0 and 5")
	}
	if c.Student.TimeoutMS < 0 || c.Upstream.TimeoutMS < 0 || c.Breaker.Failures < 1 {
		return errors.New("timeouts must be positive and breaker.failures at least 1")
	}
	if math.IsNaN(c.Shadow.Rate) || c.Shadow.Rate < 0 || c.Shadow.Rate > 1 {
		return errors.New("shadow.rate must be between 0 and 1")
	}
	if c.Shadow.Rate > 0 && strings.TrimSpace(c.Shadow.LogPath) == "" {
		return errors.New("shadow.log_path is required when shadow.rate > 0")
	}
	if c.Shadow.TimeoutMS < 0 || c.Shadow.MaxQueue < 1 {
		return errors.New("shadow.timeout_ms must be non-negative and shadow.max_queue at least 1")
	}
	return nil
}
