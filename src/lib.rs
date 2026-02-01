//! # Lock-Free Progress Bar
//!
//! A high-performance, lock-free progress bar for Rust applications that need to track
//! progress across multiple threads without synchronization overhead.
//!
//! ## Features
//!
//! - **Lock-free**: Uses atomic operations for zero-contention progress updates
//! - **Thread-safe**: Safely share progress tracking across any number of threads
//! - **Configurable**: Optional ETA display, CPU usage monitoring, and custom update intervals
//! - **Pretty output**: Colorful progress bar with spinner animation
//!
//! ## Quick Start
//!
//! ```rust,no_run
//! use lockfree_progress_bar::ProgressBar;
//!
//! // Create and start a progress bar
//! let prog = ProgressBar::new(100)
//!     .with_eta()
//!     .with_cpu_usage()
//!     .with_update_interval(100)  // Update display every 100ms
//!     .start();
//!
//! // Update progress
//! for _ in 0..100 {
//!     prog.inc();  // Increment by 1
//!     // ... do work ...
//! }
//!
//! // Finish and print final state
//! prog.done();
//! ```
//!
//! ## Parallel Example with Rayon
//!
//! ```rust,no_run
//! use lockfree_progress_bar::ProgressBar;
//! use rayon::prelude::*;
//!
//! let items: Vec<i32> = (0..1000).collect();
//!
//! let prog = ProgressBar::new(items.len() as u64)
//!     .with_eta()
//!     .with_cpu_usage()
//!     .start();
//!
//! // Get a lightweight handle for the parallel iterator
//! let handle = prog.clone_handle();
//!
//! let results: Vec<_> = items
//!     .par_iter()
//!     .map(|item| {
//!         handle.inc();  // Thread-safe increment
//!         item * 2
//!     })
//!     .collect();
//!
//! prog.done();
//! ```
//!
//! ## Async Usage with Tokio
//!
//! ```rust,ignore
//! use lockfree_progress_bar::ProgressBar;
//! use tokio::task::JoinSet;
//!
//! #[tokio::main]
//! async fn main() {
//!     let prog = ProgressBar::new(1000)
//!         .with_eta()
//!         .with_cpu_usage()
//!         .start();
//!
//!     let mut tasks = JoinSet::new();
//!     // Spawn 10 concurrent tasks
//!     for _ in 0..10 {
//!         let handle = prog.clone_handle();
//!         tasks.spawn(async move {
//!             for _ in 0..100 {
//!                 // Do some async work...
//!                 handle.inc();
//!             }
//!         });
//!     }
//!     // Wait for all tasks
//!     while tasks.join_next().await.is_some() {}
//!
//!     prog.done();
//! }
//! ```

use log::warn;
use std::io::{Write, stdout};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};
use sysinfo::System;

const SPINNER: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
const SPINNER_DONE: &str = "✔";
const DEFAULT_BAR_WIDTH: usize = 30;
const MIN_UPDATE_INTERVAL_MS: u64 = 10;

/// Configuration options for the progress bar (lightweight, no heavy objects)
#[derive(Clone, Copy)]
struct ProgressConfig {
    show_eta: bool,
    show_cpu_usage: bool,
    show_color: bool,
    update_interval_ms: u64,
    bar_width: usize,
}

impl Default for ProgressConfig {
    fn default() -> Self {
        Self {
            show_eta: false,
            show_cpu_usage: false,
            show_color: true,
            update_interval_ms: 500, // 500ms default update interval
            bar_width: DEFAULT_BAR_WIDTH,
        }
    }
}

/// Shared state between the main thread(s) and the rendering thread
struct SharedState {
    counter: AtomicU64,
    total: u64,
    running: AtomicBool,
    spinner_index: AtomicUsize,
}

impl SharedState {
    fn new(total: u64) -> Self {
        Self {
            counter: AtomicU64::new(0),
            total,
            running: AtomicBool::new(false),
            spinner_index: AtomicUsize::new(0),
        }
    }
}

/// Builder for configuring a [`ProgressBar`] before starting it.
///
/// Created by calling [`ProgressBar::new()`]. Use the builder methods to configure
/// the progress bar, then call [`.start()`](ProgressBarBuilder::start) to begin tracking.
///
/// # Example
///
/// ```rust,no_run
/// use lockfree_progress_bar::ProgressBar;
///
/// let prog = ProgressBar::new(100)
///     .with_eta()           // Show estimated time remaining
///     .with_cpu_usage()     // Show CPU usage percentage
///     .with_update_interval(50)  // Refresh every 50ms
///     .start();
/// ```
pub struct ProgressBarBuilder {
    config: ProgressConfig,
    total: u64,
}

impl ProgressBarBuilder {
    /// Create a new builder with the specified total amount.
    fn new(total: u64) -> Self {
        Self {
            config: ProgressConfig::default(),
            total,
        }
    }

    /// Enable ETA display.
    ///
    /// When enabled, shows the estimated time remaining based on current progress rate.
    /// The ETA is calculated as: `(elapsed_time / progress_percent) * remaining_percent`
    ///
    /// # Example
    ///
    /// ```rust,no_run
    /// # use lockfree_progress_bar::ProgressBar;
    /// let prog = ProgressBar::new(100).with_eta().start();
    /// // Display: ━━━━━━━━━━╺━━━━━━━━━━━━━━━━━━━  33% ⠋  00h 02m 15s
    /// ```
    pub fn with_eta(mut self) -> Self {
        self.config.show_eta = true;
        self
    }

    /// Enable CPU usage display.
    ///
    /// When enabled, shows the current system-wide CPU usage percentage.
    /// This is useful for monitoring whether your parallel workload is
    /// effectively utilizing available CPU cores.
    ///
    /// # Note
    ///
    /// CPU monitoring adds minimal overhead as the `System` object is created
    /// only in the render thread and reused for all updates.
    ///
    /// # Example
    ///
    /// ```rust,no_run
    /// # use lockfree_progress_bar::ProgressBar;
    /// let prog = ProgressBar::new(100).with_cpu_usage().start();
    /// // Display: ━━━━━━━━━━╺━━━━━━━━━━━━━━━━━━━  33% ⠋  CPU: 87.5%
    /// ```
    pub fn with_cpu_usage(mut self) -> Self {
        self.config.show_cpu_usage = true;
        // check that interval is reasonable when CPU usage is enabled
        if self.config.update_interval_ms < 50 {
            warn!("Setting low update interval too low may cause erratic CPU usage readings.")
        }
        self
    }

    /// Disable ANSI color output in the progress bar.
    ///
    /// Useful when writing to logs or non-TTY outputs that don't support color.
    ///
    /// # Example
    ///
    /// ```rust,no_run
    /// # use lockfree_progress_bar::ProgressBar;
    /// let prog = ProgressBar::new(100).disable_color().start();
    /// # prog.done();
    /// ```
    pub fn disable_color(mut self) -> Self {
        self.config.show_color = false;
        self
    }

    /// Set the width of the progress bar in characters.
    ///
    /// **Default**: 30 characters
    ///
    /// # Arguments
    ///
    /// * `width` - The width of the progress bar. Minimum is 10 characters.
    ///
    /// # Example
    ///
    /// ```rust,no_run
    /// # use lockfree_progress_bar::ProgressBar;
    /// let prog = ProgressBar::new(100)
    ///     .with_bar_width(50)  // Wider progress bar
    ///     .start();
    /// # prog.done();
    /// ```
    pub fn with_bar_width(mut self, width: usize) -> Self {
        self.config.bar_width = width.max(10); // Minimum width of 10
        self
    }

    /// Set the display update interval in milliseconds.
    ///
    /// Controls how frequently the progress bar redraws. Lower values give
    /// smoother animation but use more CPU. Higher values are more efficient
    /// but may appear choppy.
    ///
    /// **Default**: 500ms
    ///
    /// # Recommendations
    ///
    /// - `50-100ms`: Smooth animation for short-running tasks
    /// - `200-500ms`: Good balance for most applications
    /// - `1000ms+`: Minimal overhead for long-running batch jobs
    ///
    /// # Note
    /// A very low update interval (e.g., <50ms) may cause erratic CPU usage readings if enabled.
    ///
    /// # Example
    ///
    /// ```rust,no_run
    /// # use lockfree_progress_bar::ProgressBar;
    /// let prog = ProgressBar::new(100)
    ///     .with_update_interval(100)  // Update every 100ms
    ///     .start();
    /// ```
    pub fn with_update_interval(mut self, interval_ms: u64) -> Self {
        let clamped_interval = interval_ms.max(MIN_UPDATE_INTERVAL_MS);
        self.config.update_interval_ms = clamped_interval;
        if self.config.show_cpu_usage && interval_ms < 50 {
            warn!("Setting update interval too low may cause erratic CPU usage readings.");
        }
        if interval_ms < MIN_UPDATE_INTERVAL_MS {
            warn!("Update interval clamped to {}ms.", MIN_UPDATE_INTERVAL_MS);
        }
        self
    }

    /// Start the progress bar and return a handle for updating progress.
    ///
    /// This spawns a background thread that handles rendering at the configured
    /// interval. The returned [`ProgressBar`] can be used to update progress
    /// and must be finished by calling [`.done()`](ProgressBar::done).
    ///
    /// # Note
    /// When `.start()` is called, the progress bar becomes active and ETA
    /// calculation begins. Wait to call `.start()` until you are ready to track progress.
    ///
    /// # Note 2
    /// Always call `.done()` on the returned `ProgressBar` to ensure proper cleanup
    ///
    /// # Example
    ///
    /// ```rust,no_run
    /// # use lockfree_progress_bar::ProgressBar;
    /// let prog = ProgressBar::new(100).start();
    /// // Progress bar is now active and rendering
    /// prog.done();  // Don't forget to call done()!
    /// ```
    pub fn start(self) -> ProgressBar {
        let state = Arc::new(SharedState::new(self.total));

        // Record start time
        let start = Instant::now();
        state.running.store(true, Ordering::SeqCst);

        // Spawn the rendering thread
        let render_state = Arc::clone(&state);
        let render_handle = thread::spawn(move || {
            render_loop(render_state, self.config, start);
        });

        ProgressBar {
            state,
            render_handle: Some(render_handle),
            config: self.config,
        }
    }
}

/// A lock-free progress bar that can be safely shared across threads.
///
/// This is the main type for tracking progress. Create one using [`ProgressBar::new()`],
/// configure it, then call `.start()` to begin.
///
/// # Thread Safety
///
/// All progress update methods (`add`, `inc`, `set`) are lock-free.
/// You can call them from any number of threads simultaneously
/// without any synchronization overhead.
///
/// # Usage Pattern
///
/// 1. Create with `ProgressBar::new(total)`
/// 2. Configure with `.with_eta()`, `.with_cpu_usage()`, etc.
/// 3. Start with `.start()`
/// 4. Update progress with `.inc()` or `.add(n)`
/// 5. Finish with `.done()`
///
/// # Example
///
/// ```rust,no_run
/// use lockfree_progress_bar::ProgressBar;
///
/// let prog = ProgressBar::new(100).with_eta().start();
///
/// for i in 0..100 {
///     // Do some work...
///     prog.inc();
/// }
///
/// prog.done();  // Always call done() to clean up
/// ```
pub struct ProgressBar {
    state: Arc<SharedState>,
    render_handle: Option<JoinHandle<()>>,
    config: ProgressConfig,
}

impl ProgressBar {
    /// Create a new progress bar builder with the specified total amount.
    ///
    /// Returns a [`ProgressBarBuilder`] that can be configured before starting.
    ///
    /// # Arguments
    ///
    /// * `total` - The total number of items/steps to track. Progress percentage
    ///   is calculated as `current / total * 100`.
    ///
    /// # Example
    ///
    /// ```rust,no_run
    /// use lockfree_progress_bar::ProgressBar;
    ///
    /// // Track 1000 items
    /// let prog = ProgressBar::new(1000).start();
    ///
    /// // Or with configuration
    /// let prog = ProgressBar::new(1000)
    ///     .with_eta()
    ///     .with_cpu_usage()
    ///     .with_update_interval(100)
    ///     .start();
    /// ```
    #[allow(clippy::new_ret_no_self)] // for builder pattern
    pub fn new(total: u64) -> ProgressBarBuilder {
        ProgressBarBuilder::new(total)
    }

    /// Increment the progress counter by the specified amount.
    ///
    /// This operation is uses `Ordering::Relaxed` for maximum
    /// performance. Safe to call from any thread.
    ///
    /// # Arguments
    ///
    /// * `amount` - The amount to add to the current progress.
    ///
    /// # Example
    ///
    /// ```rust,no_run
    /// # use lockfree_progress_bar::ProgressBar;
    /// let prog = ProgressBar::new(100).start();
    /// prog.add(10);  // Progress is now 10%
    /// prog.add(5);   // Progress is now 15%
    /// # prog.done();
    /// ```
    pub fn add(&self, amount: u64) {
        self.state.counter.fetch_add(amount, Ordering::Relaxed);
    }

    /// Increment the progress counter by 1.
    ///
    /// Convenience method equivalent to `add(1)`.
    ///
    /// # Example
    ///
    /// ```rust,no_run
    /// # use lockfree_progress_bar::ProgressBar;
    /// let prog = ProgressBar::new(100).start();
    /// for _ in 0..100 {
    ///     prog.inc();
    /// }
    /// # prog.done();
    /// ```
    pub fn inc(&self) {
        self.add(1);
    }

    /// Set the progress counter to a specific value.
    ///
    /// Unlike `add()`, this overwrites the current value. Useful when you know
    /// the absolute progress rather than incremental updates.
    ///
    /// # Arguments
    ///
    /// * `value` - The new progress value.
    ///
    /// # Example
    ///
    /// ```rust,no_run
    /// # use lockfree_progress_bar::ProgressBar;
    /// let prog = ProgressBar::new(100).start();
    /// prog.set(50);  // Jump to 50%
    /// # prog.done();
    /// ```
    pub fn set(&self, value: u64) {
        self.state.counter.store(value, Ordering::Relaxed);
    }

    /// Get the current progress value.
    ///
    /// # Returns
    ///
    /// The current progress counter value.
    ///
    /// # Example
    ///
    /// ```rust,no_run
    /// # use lockfree_progress_bar::ProgressBar;
    /// let prog = ProgressBar::new(100).start();
    /// prog.add(25);
    /// assert_eq!(prog.current(), 25);
    /// # prog.done();
    /// ```
    pub fn current(&self) -> u64 {
        self.state.counter.load(Ordering::Relaxed)
    }

    /// Get a lightweight handle for sharing progress updates across threads.
    ///
    /// Returns a [`ProgressHandle`] that can be cheaply cloned and sent to worker
    /// threads. This is the recommended way to share progress tracking in parallel
    /// applications.
    ///
    /// # Example with Rayon
    ///
    /// ```rust,no_run
    /// use lockfree_progress_bar::ProgressBar;
    /// use rayon::prelude::*;
    ///
    /// let prog = ProgressBar::new(1000).start();
    /// let handle = prog.clone_handle();
    ///
    /// (0..1000).into_par_iter().for_each(|_| {
    ///     handle.inc();  // Safe from any thread
    /// });
    ///
    /// prog.done();
    /// ```
    ///
    /// # Example with std::thread
    ///
    /// ```rust,no_run
    /// use lockfree_progress_bar::ProgressBar;
    /// use std::thread;
    ///
    /// let prog = ProgressBar::new(100).start();
    ///
    /// let handle = prog.clone_handle();
    /// let worker = thread::spawn(move || {
    ///     for _ in 0..100 {
    ///         handle.inc();
    ///     }
    /// });
    ///
    /// worker.join().unwrap();
    /// prog.done();
    /// ```
    pub fn clone_handle(&self) -> ProgressHandle {
        ProgressHandle {
            state: Arc::clone(&self.state),
        }
    }

    /// Mark the progress bar as finished and clean up resources.
    ///
    /// This method:
    /// 1. Sets progress to 100%
    /// 2. Stops the render thread
    /// 3. Prints the final "Done!" state with a checkmark
    ///
    /// **Important**: Always call `done()` when finished to ensure proper cleanup
    /// and display the completion state.
    ///
    /// # Example
    ///
    /// ```rust,no_run
    /// # use lockfree_progress_bar::ProgressBar;
    /// let prog = ProgressBar::new(100).start();
    /// // ... do work ...
    /// prog.done();  // Shows: ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 100% ✔ Done!
    /// ```
    pub fn done(mut self) {
        // Set to total and stop running
        self.state
            .counter
            .store(self.state.total, Ordering::Relaxed);
        self.state.running.store(false, Ordering::SeqCst);

        // Wait for render thread to finish
        if let Some(handle) = self.render_handle.take() {
            let _ = handle.join();
        }

        // Print final state
        print_final_bar(self.state.total, self.state.total, &self.config);
    }
}

impl Drop for ProgressBar {
    fn drop(&mut self) {
        if self.state.running.load(Ordering::SeqCst) {
            self.state.running.store(false, Ordering::SeqCst);
            if let Some(handle) = self.render_handle.take() {
                let _ = handle.join();
                println!();
            }
        }
    }
}

/// A lightweight, cloneable handle for updating progress from multiple threads.
///
/// Obtained by calling [`ProgressBar::clone_handle()`]. This handle contains only
/// an `Arc` reference to the shared atomic counter, making it very cheap to clone
/// and send across thread boundaries.
///
/// # Example
///
/// ```rust,no_run
/// use lockfree_progress_bar::ProgressBar;
/// use std::thread;
///
/// let prog = ProgressBar::new(400).start();
///
/// // Spawn 4 threads, each processing 100 items
/// let handles: Vec<_> = (0..4).map(|_| {
///     let handle = prog.clone_handle();  // Cheap clone
///     thread::spawn(move || {
///         for _ in 0..100 {
///             // ... work ...
///             handle.inc();
///         }
///     })
/// }).collect();
///
/// for h in handles {
///     h.join().unwrap();
/// }
/// prog.done();
/// ```
#[derive(Clone)]
pub struct ProgressHandle {
    state: Arc<SharedState>,
}

impl ProgressHandle {
    /// Increment the progress counter by the specified amount.
    ///
    /// # Arguments
    ///
    /// * `amount` - The amount to add to the current progress.
    pub fn add(&self, amount: u64) {
        self.state.counter.fetch_add(amount, Ordering::Relaxed);
    }

    /// Increment the progress counter by 1.
    ///
    /// Convenience method equivalent to `add(1)`.
    pub fn inc(&self) {
        self.add(1);
    }
}

/// The rendering loop that runs in a background thread
fn render_loop(state: Arc<SharedState>, config: ProgressConfig, start: Instant) {
    let interval = Duration::from_millis(config.update_interval_ms);

    // Create System object here if CPU tracking is enabled - it lives only in this thread
    let mut sys = if config.show_cpu_usage {
        let mut s = System::new();
        s.refresh_cpu_usage(); // Initial refresh to get baseline
        Some(s)
    } else {
        None
    };

    while state.running.load(Ordering::SeqCst) {
        let current = state.counter.load(Ordering::Relaxed);
        let total = state.total;
        let elapsed = start.elapsed();

        // Advance spinner
        let spinner_index = state.spinner_index.fetch_add(1, Ordering::Relaxed);
        let spinner_idx = spinner_index % SPINNER.len();
        render_bar(current, total, elapsed, spinner_idx, &config, &mut sys);

        thread::sleep(interval);
    }
}

/// Render the progress bar to stdout
fn render_bar(
    current: u64,
    total: u64,
    elapsed: Duration,
    spinner_idx: usize,
    config: &ProgressConfig,
    sys: &mut Option<System>,
) {
    if total == 0 {
        return;
    }

    let percent = if current <= total {
        current as f64 / total as f64
    } else {
        1.0
    };
    let bar_width = config.bar_width;
    let filled_width = ((percent * bar_width as f64) as usize).min(bar_width);

    let (color, color_reset, spinner_color, spinner_reset) = if config.show_color {
        let bar_color = match percent {
            p if p < 0.2 => "\x1b[31m", // Red
            p if p < 0.7 => "\x1b[33m", // Yellow
            _ => "\x1b[32m",            // Green
        };
        (bar_color, "\x1b[0m", "\x1b[36m", "\x1b[0m")
    } else {
        ("", "", "", "")
    };

    // Build the bar
    let bar = if filled_width == 0 {
        format!("{}{}", "╺", "━".repeat(bar_width - 1))
    } else if filled_width >= bar_width {
        format!("{}{}{}", color, "━".repeat(bar_width), color_reset)
    } else {
        format!(
            "{}{}{}╺{}",
            color,
            "━".repeat(filled_width),
            color_reset,
            "━".repeat(bar_width - filled_width - 1)
        )
    };

    let spinner = SPINNER[spinner_idx];

    // Build optional parts
    let eta_str = if config.show_eta {
        if current > 0 && percent < 1.0 {
            let estimated_total_secs = elapsed.as_secs_f64() / percent;
            let remaining_secs = estimated_total_secs - elapsed.as_secs_f64();
            format!(
                "  {}",
                format_duration(Duration::from_secs_f64(remaining_secs))
            )
        } else if current == 0 {
            " --h --m --s".to_string()
        } else {
            "".to_string()
        }
    } else {
        "".to_string()
    };

    let cpu_str = if let Some(s) = sys {
        format!("  CPU: {:>5.1}%", get_cpu_usage(s))
    } else {
        "".to_string()
    };

    print!(
        "\r{} {:>3.0}% {}{}{}{}{}",
        bar,
        percent * 100.0,
        spinner_color,
        spinner,
        spinner_reset,
        eta_str,
        cpu_str
    );
    let _ = stdout().flush();
}

/// Get the current CPU usage percentage (across all cores)
fn get_cpu_usage(sys: &mut System) -> f32 {
    sys.refresh_cpu_usage(); // Refreshing CPU usage.
    sys.cpus().iter().map(|cpu| cpu.cpu_usage()).sum::<f32>() / sys.cpus().len() as f32
}

/// Print the final completed state
fn print_final_bar(current: u64, total: u64, config: &ProgressConfig) {
    let percent = if total > 0 {
        current as f64 / total as f64
    } else {
        1.0
    };
    let (color, reset) = if config.show_color {
        ("\x1b[32m", "\x1b[0m")
    } else {
        ("", "")
    };
    let bar = format!("{}{}{}", color, "━".repeat(config.bar_width), reset);
    let done = if config.show_color {
        format!("{}{}{}", color, SPINNER_DONE, reset)
    } else {
        SPINNER_DONE.to_string()
    };

    print!(
        "\r{} {:>3.0}% {} Done!                       \n",
        bar,
        percent * 100.0,
        done
    );
    let _ = stdout().flush();
}

fn format_duration(duration: Duration) -> String {
    let secs = duration.as_secs();
    let hours = secs / 3600;
    let minutes = (secs % 3600) / 60;
    let seconds = secs % 60;
    format!("{:02}h {:02}m {:02}s", hours, minutes, seconds)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;
    use std::time::Duration;

    // ==================== ProgressConfig Tests ====================

    #[test]
    fn test_config_default() {
        let config = ProgressConfig::default();
        assert!(!config.show_eta);
        assert!(!config.show_cpu_usage);
        assert!(config.show_color);
        assert_eq!(config.update_interval_ms, 500);
        assert_eq!(config.bar_width, DEFAULT_BAR_WIDTH);
    }

    // ==================== SharedState Tests ====================

    #[test]
    fn test_shared_state_new() {
        let state = SharedState::new(100);
        assert_eq!(state.counter.load(Ordering::Relaxed), 0);
        assert_eq!(state.total, 100);
        assert!(!state.running.load(Ordering::SeqCst));
        assert_eq!(state.spinner_index.load(Ordering::Relaxed), 0);
    }

    // ==================== Builder Tests ====================

    #[test]
    fn test_builder_with_eta() {
        let builder = ProgressBarBuilder::new(100).with_eta();
        assert!(builder.config.show_eta);
    }

    #[test]
    fn test_builder_with_cpu_usage() {
        let builder = ProgressBarBuilder::new(100).with_cpu_usage();
        assert!(builder.config.show_cpu_usage);
    }

    #[test]
    fn test_builder_disable_color() {
        let builder = ProgressBarBuilder::new(100).disable_color();
        assert!(!builder.config.show_color);
    }

    #[test]
    fn test_builder_with_update_interval() {
        let builder = ProgressBarBuilder::new(100).with_update_interval(200);
        assert_eq!(builder.config.update_interval_ms, 200);
    }

    #[test]
    fn test_builder_update_interval_clamped() {
        // Interval below minimum should be clamped
        let builder = ProgressBarBuilder::new(100).with_update_interval(5);
        assert_eq!(builder.config.update_interval_ms, MIN_UPDATE_INTERVAL_MS);
    }

    #[test]
    fn test_builder_with_bar_width() {
        let builder = ProgressBarBuilder::new(100).with_bar_width(50);
        assert_eq!(builder.config.bar_width, 50);
    }

    #[test]
    fn test_builder_bar_width_minimum() {
        // Width below minimum should be clamped to 10
        let builder = ProgressBarBuilder::new(100).with_bar_width(5);
        assert_eq!(builder.config.bar_width, 10);
    }

    #[test]
    fn test_builder_chaining() {
        let builder = ProgressBarBuilder::new(1000)
            .with_eta()
            .with_cpu_usage()
            .disable_color()
            .with_update_interval(100)
            .with_bar_width(50);

        assert!(builder.config.show_eta);
        assert!(builder.config.show_cpu_usage);
        assert!(!builder.config.show_color);
        assert_eq!(builder.config.update_interval_ms, 100);
        assert_eq!(builder.config.bar_width, 50);
        assert_eq!(builder.total, 1000);
    }

    // ==================== ProgressBar Counter Tests ====================

    #[test]
    fn test_progress_bar_add() {
        let prog = ProgressBar::new(100).with_update_interval(50).start();
        prog.add(10);
        assert_eq!(prog.current(), 10);
        prog.add(5);
        assert_eq!(prog.current(), 15);
        prog.done();
    }

    #[test]
    fn test_progress_bar_inc() {
        let prog = ProgressBar::new(100).with_update_interval(50).start();
        prog.inc();
        assert_eq!(prog.current(), 1);
        prog.inc();
        assert_eq!(prog.current(), 2);
        prog.done();
    }

    #[test]
    fn test_progress_bar_set() {
        let prog = ProgressBar::new(100).with_update_interval(50).start();
        prog.set(50);
        assert_eq!(prog.current(), 50);
        prog.set(75);
        assert_eq!(prog.current(), 75);
        prog.done();
    }

    #[test]
    fn test_progress_bar_current() {
        let prog = ProgressBar::new(100).with_update_interval(50).start();
        assert_eq!(prog.current(), 0);
        prog.add(25);
        assert_eq!(prog.current(), 25);
        prog.done();
    }

    // ==================== ProgressHandle Tests ====================

    #[test]
    fn test_progress_handle_add() {
        let prog = ProgressBar::new(100).with_update_interval(50).start();
        let handle = prog.clone_handle();
        handle.add(10);
        assert_eq!(prog.current(), 10);
        prog.done();
    }

    #[test]
    fn test_progress_handle_inc() {
        let prog = ProgressBar::new(100).with_update_interval(50).start();
        let handle = prog.clone_handle();
        handle.inc();
        handle.inc();
        assert_eq!(prog.current(), 2);
        prog.done();
    }

    #[test]
    fn test_progress_handle_clone() {
        let prog = ProgressBar::new(100).with_update_interval(50).start();
        let handle1 = prog.clone_handle();
        let handle2 = handle1.clone();
        handle1.inc();
        handle2.inc();
        assert_eq!(prog.current(), 2);
        prog.done();
    }

    // ==================== Thread Safety Tests ====================

    #[test]
    fn test_concurrent_increments() {
        let prog = ProgressBar::new(1000).with_update_interval(50).start();
        let mut threads = vec![];

        // Spawn 10 threads, each incrementing 100 times
        for _ in 0..10 {
            let handle = prog.clone_handle();
            threads.push(thread::spawn(move || {
                for _ in 0..100 {
                    handle.inc();
                }
            }));
        }

        for t in threads {
            t.join().unwrap();
        }

        assert_eq!(prog.current(), 1000);
        prog.done();
    }

    #[test]
    fn test_concurrent_adds() {
        let prog = ProgressBar::new(500).with_update_interval(50).start();
        let mut threads = vec![];

        // Spawn 5 threads, each adding 20 ten times (= 100 each)
        for _ in 0..5 {
            let handle = prog.clone_handle();
            threads.push(thread::spawn(move || {
                for _ in 0..10 {
                    handle.add(20);
                }
            }));
        }

        for t in threads {
            t.join().unwrap();
        }

        assert_eq!(prog.current(), 1000); // Can exceed total
        prog.done();
    }

    // ==================== format_duration Tests ====================

    #[test]
    fn test_format_duration_seconds() {
        let d = Duration::from_secs(45);
        assert_eq!(format_duration(d), "00h 00m 45s");
    }

    #[test]
    fn test_format_duration_minutes() {
        let d = Duration::from_secs(125); // 2m 5s
        assert_eq!(format_duration(d), "00h 02m 05s");
    }

    #[test]
    fn test_format_duration_hours() {
        let d = Duration::from_secs(3661); // 1h 1m 1s
        assert_eq!(format_duration(d), "01h 01m 01s");
    }

    #[test]
    fn test_format_duration_large() {
        let d = Duration::from_secs(36000 + 1800 + 30); // 10h 30m 30s
        assert_eq!(format_duration(d), "10h 30m 30s");
    }

    #[test]
    fn test_format_duration_zero() {
        let d = Duration::from_secs(0);
        assert_eq!(format_duration(d), "00h 00m 00s");
    }

    // ==================== Edge Case Tests ====================

    #[test]
    fn test_progress_exceeds_total() {
        let prog = ProgressBar::new(10).with_update_interval(50).start();
        prog.add(20); // Exceeds total
        assert_eq!(prog.current(), 20);
        prog.done();
    }

    #[test]
    fn test_zero_total() {
        // Should not panic
        let prog = ProgressBar::new(0).with_update_interval(50).start();
        prog.inc();
        prog.done();
    }

    #[test]
    fn test_large_total() {
        let prog = ProgressBar::new(u64::MAX).with_update_interval(50).start();
        prog.add(1000);
        assert_eq!(prog.current(), 1000);
        prog.done();
    }

    // ==================== Drop Behavior Tests ====================

    #[test]
    fn test_drop_stops_render_thread() {
        {
            let prog = ProgressBar::new(100).with_update_interval(50).start();
            prog.inc();
            // Drop without calling done()
        }
        // Should not hang or panic
        thread::sleep(Duration::from_millis(100));
    }
}
