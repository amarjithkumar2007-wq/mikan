package proxy

import (
	"sync"
	"time"
)

// Breaker is a consecutive-failure circuit breaker for the student. While it is open every call goes straight to
// the upstream API; after the cooldown one trial call is let through (half-open), and its result closes or
// re-opens the breaker.
type Breaker struct {
	mu        sync.Mutex
	threshold int
	cooldown  time.Duration
	failures  int
	openUntil time.Time
	trial     bool // a half-open trial call is in flight
	now       func() time.Time
}

func NewBreaker(threshold int, cooldown time.Duration) *Breaker {
	return &Breaker{threshold: threshold, cooldown: cooldown, now: time.Now}
}

// Allow reports whether a call may go to the student now.
func (b *Breaker) Allow() bool {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.failures < b.threshold {
		return true
	}
	if b.now().Before(b.openUntil) || b.trial {
		return false
	}
	b.trial = true // half-open: exactly one trial call
	return true
}

// Success records a working student call and closes the breaker.
func (b *Breaker) Success() {
	b.mu.Lock()
	b.failures, b.trial = 0, false
	b.mu.Unlock()
}

// Failure records a failed student call; reaching the threshold (or failing the trial) opens the breaker.
func (b *Breaker) Failure() {
	b.mu.Lock()
	b.failures++
	if b.failures >= b.threshold {
		b.openUntil = b.now().Add(b.cooldown)
	}
	b.trial = false
	b.mu.Unlock()
}

// Open reports whether calls are currently being kept from the student (open or half-open).
func (b *Breaker) Open() bool {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.failures >= b.threshold
}
