// Command mikan-router serves the student-first, API-fallback chat endpoint.
//
//	mikan-router -config router.json
//
// Point an OpenAI client at http://<router>/v1 instead of the API; nothing else changes. The config is written
// by `mikan route config` from the frozen task, route file and student prompt. Tracing is on when the standard
// OTEL_EXPORTER_OTLP_ENDPOINT (or OTEL_EXPORTER_OTLP_TRACES_ENDPOINT) variable is set.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"log/slog"
	"net/http"
	"os"
	"os/signal"
	"syscall"
	"time"

	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/exporters/otlp/otlptrace/otlptracehttp"
	"go.opentelemetry.io/otel/propagation"
	"go.opentelemetry.io/otel/sdk/resource"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	semconv "go.opentelemetry.io/otel/semconv/v1.26.0"

	"github.com/mikan-research/mikan/router/internal/config"
	"github.com/mikan-research/mikan/router/internal/proxy"
)

var version = "dev" // set at build time: -ldflags "-X main.version=v0.3.0"

func main() {
	path := flag.String("config", envOr("MIKAN_ROUTER_CONFIG", "router.json"), "router config (JSON)")
	check := flag.Bool("check", false, "validate the config and exit")
	showVersion := flag.Bool("version", false, "print the version and exit")
	flag.Parse()
	if *showVersion {
		fmt.Println(version)
		return
	}
	log := slog.New(slog.NewJSONHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelInfo}))
	cfg, err := config.Load(*path)
	if err != nil {
		log.Error("config", "error", err.Error())
		os.Exit(2)
	}
	if *check {
		fmt.Printf("ok: %s task, %d outputs, rule %s >= %g\n", cfg.Task.Kind, len(cfg.Task.Labels)+len(cfg.Task.Intents),
			cfg.Route.Aggregate, cfg.Route.Threshold)
		return
	}
	shutdownTracing, err := setupTracing(context.Background())
	if err != nil {
		log.Error("tracing", "error", err.Error())
		os.Exit(2)
	}
	proxySrv := proxy.New(cfg, log)
	srv := &http.Server{
		Addr:              cfg.Listen,
		Handler:           proxySrv.Handler(),
		ReadHeaderTimeout: 10 * time.Second,
		ReadTimeout:       30 * time.Second,
		IdleTimeout:       120 * time.Second,
	}
	errc := make(chan error, 1)
	go func() { errc <- srv.ListenAndServe() }()
	log.Info("listening", "addr", cfg.Listen, "version", version, "task", cfg.Task.Kind,
		"aggregate", cfg.Route.Aggregate, "threshold", cfg.Route.Threshold)

	sig := make(chan os.Signal, 1)
	signal.Notify(sig, syscall.SIGINT, syscall.SIGTERM)
	select {
	case err := <-errc:
		if !errors.Is(err, http.ErrServerClosed) {
			log.Error("serve", "error", err.Error())
			closeWithin(proxySrv, 5*time.Second)
			os.Exit(1)
		}
	case s := <-sig:
		log.Info("shutting down", "signal", s.String())
		ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
		defer cancel()
		srv.Shutdown(ctx) // finish in-flight requests (streams included) before exiting
	}
	closeWithin(proxySrv, 10*time.Second)
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	shutdownTracing(ctx)
}

// closeWithin drains the shadow queue for at most d, so that shutdown stays inside the pod's grace period.
func closeWithin(s *proxy.Server, d time.Duration) {
	ctx, cancel := context.WithTimeout(context.Background(), d)
	defer cancel()
	s.Close(ctx)
}

func envOr(k, def string) string {
	if v := os.Getenv(k); v != "" {
		return v
	}
	return def
}

// setupTracing installs an OTLP/HTTP exporter when an endpoint is configured; otherwise tracing is a no-op.
// W3C trace context is always propagated to the student and the upstream API.
func setupTracing(ctx context.Context) (func(context.Context) error, error) {
	otel.SetTextMapPropagator(propagation.TraceContext{})
	if os.Getenv("OTEL_EXPORTER_OTLP_ENDPOINT") == "" && os.Getenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT") == "" {
		return func(context.Context) error { return nil }, nil
	}
	exp, err := otlptracehttp.New(ctx)
	if err != nil {
		return nil, err
	}
	res, err := resource.Merge(resource.Default(), resource.NewWithAttributes(semconv.SchemaURL,
		semconv.ServiceName(envOr("OTEL_SERVICE_NAME", "mikan-router")), semconv.ServiceVersion(version)))
	if err != nil {
		return nil, err
	}
	tp := sdktrace.NewTracerProvider(sdktrace.WithBatcher(exp), sdktrace.WithResource(res))
	otel.SetTracerProvider(tp)
	return tp.Shutdown, nil
}
