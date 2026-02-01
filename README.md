# Lock-Free Progress Bar

A high-performance, lock-free progress bar for Rust applications that need to track progress across multiple threads without synchronization overhead.

## Features

- **Lock-free**: Uses atomic operations for zero-contention progress updates
- **Thread-safe**: Safely share progress tracking across any number of threads
- **Configurable**: Optional ETA display, CPU usage monitoring, and custom update intervals
- **Pretty output**: Colorful progress bar with spinner animation

## Installation

Add to your `Cargo.toml`:

```toml
[dependencies]
lockfree_progress_bar = "0.1"
```

## Quick Start

```rust
use lockfree_progress_bar::ProgressBar;

// Create and start a progress bar
let prog = ProgressBar::new(100)
    .with_eta()           // Show estimated time remaining
    .with_cpu_usage()     // Show CPU usage percentage
    .with_update_interval(100)  // Update display every 100ms
    .start();

// Update progress
for _ in 0..100 {
    prog.inc();  // Increment by 1
    // ... do work ...
}

// Finish and print final state
prog.done();
```

## Parallel Usage with Rayon

```rust
use lockfree_progress_bar::ProgressBar;
use rayon::prelude::*;

let items: Vec<i32> = (0..1000).collect();

let prog = ProgressBar::new(items.len() as u64)
    .with_eta()
    .with_cpu_usage()
    .start();

// Get a lightweight handle for the parallel iterator
let handle = prog.clone_handle();

let results: Vec<_> = items
    .par_iter()
    .map(|item| {
        handle.inc();  // Thread-safe increment
        item * 2
    })
    .collect();

prog.done();
```

## Async Usage with Tokio

```rust
use lockfree_progress_bar::ProgressBar;
use tokio::task::JoinSet;

#[tokio::main]
async fn main() {
    let prog = ProgressBar::new(1000)
        .with_eta()
        .with_cpu_usage()
        .start();

    let mut tasks = JoinSet::new();

    // Spawn 10 concurrent tasks
    for _ in 0..10 {
        let handle = prog.clone_handle();
        tasks.spawn(async move {
            for _ in 0..100 {
                // Do some async work...
                handle.inc();
            }
        });
    }

    // Wait for all tasks
    while tasks.join_next().await.is_some() {}

    prog.done();
}
```

## Builder Options

| Method                        | Description                              | Default                  |
| ----------------------------- | ---------------------------------------- | ------------------------ |
| `.with_eta()`               | Show estimated time remaining            | Off                      |
| `.with_cpu_usage()`         | Show system CPU usage percentage         | Off                      |
| `.disable_color()`          | Disable ANSI color output                | Off (i.e. color enabled) |
| `.with_bar_width(n)`        | Set the progress bar width in characters | 30                       |
| `.with_update_interval(ms)` | Set display refresh rate in milliseconds | 500ms                    |

## API Overview

### `ProgressBar`

- `ProgressBar::new(total)` - Create a new progress bar builder
- `.add(n)` - Add `n` to the progress counter (lock-free)
- `.inc()` - Increment progress by 1 (lock-free)
- `.set(n)` - Set progress to specific value
- `.current()` - Get current progress value
- `.clone_handle()` - Get a lightweight `ProgressHandle` for sharing across threads
- `.done()` - Finish and clean up

### `ProgressHandle`

A lightweight, cloneable handle for updating progress from worker threads.

- `.add(n)` - Add `n` to the progress counter (lock-free)
- `.inc()` - Increment progress by 1 (lock-free)

## Performance

All progress update operations (`add`, `inc`, `set`) use `Ordering::Relaxed` atomic operations, providing maximum performance with zero lock contention. The rendering happens in a separate thread at the configured interval, so progress updates never block on I/O.

## License

MIT
