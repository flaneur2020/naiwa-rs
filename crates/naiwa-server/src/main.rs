//! `naiwa-rs`: Qwen3.8-Flash-Next GGUF edge inference server built directly on `candle-core`
//! and the 6-crate `naiwa-*` workspace (zero `mistral.rs` dependency).

mod app;

use std::sync::atomic::AtomicUsize;
#[cfg(feature = "cuda")]
use std::sync::atomic::Ordering;
use std::sync::Arc;

use anyhow::Result;
use clap::Parser;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;
use tracing_subscriber::EnvFilter;

use app::{run_remote_top, run_serve, Cli, Command, LogRingBuffer, LogRingLayer};

// Tensor ops allocate fresh output buffers constantly; mimalloc removes page-fault churn.
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[tokio::main]
async fn main() -> Result<()> {
    candle_core::utils::init_global_threadpool();

    #[cfg(feature = "cuda")]
    if naiwa_offload::stats::model_partition::enabled() {
        naiwa_models::set_boundary_probe(naiwa_offload::stats::model_partition::dispatch);
    }

    #[cfg(feature = "cuda")]
    if naiwa_offload::config::runtime().cpu_spin_us_raw.is_some() {
        naiwa_quant::install_task_dispatcher(Some(
            naiwa_offload::transport::spin_pool::dispatch,
        ));
    }

    // Live prompt chunk ceiling shared between `naiwa-offload::PrefillStreams` and `naiwa-runtime`.
    let prompt_ceiling = Arc::new(AtomicUsize::new(0));
    #[cfg(feature = "cuda")]
    {
        static SHARED_CEILING: std::sync::OnceLock<Arc<AtomicUsize>> = std::sync::OnceLock::new();
        let _ = SHARED_CEILING.set(Arc::clone(&prompt_ceiling));
        naiwa_offload::pipeline::prefill::set_prompt_step_publisher(|chunk| {
            if let Some(cell) = SHARED_CEILING.get() {
                cell.store(chunk, Ordering::Release);
            }
        });
    }

    let cli = Cli::parse();
    let suppress_stdout_logs = matches!(
        &cli.command,
        Command::Serve { server, .. } if server.tui
    ) || matches!(&cli.command, Command::Top { .. });
    let logs = init_tracing(cli.global.verbose, suppress_stdout_logs);

    match cli.command {
        Command::Serve {
            model,
            runtime,
            server,
        } => run_serve(model, runtime, server, cli.global, prompt_ceiling, logs).await,
        Command::Top { url, interval_ms } => run_remote_top(url, interval_ms).await,
    }
}

fn init_tracing(verbose: u8, tui_mode: bool) -> LogRingBuffer {
    // In `--tui` mode, echo startup logs to stderr until the alternate screen starts,
    // then mute stderr so logs only flow into the TUI's Engine Logs panel.
    let logs = LogRingBuffer::new(500, tui_mode);
    let level = match verbose {
        0 => "info",
        1 => "debug",
        _ => "trace",
    };
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| {
        EnvFilter::new(format!(
            "warn,naiwa_rs={level},naiwa_server={level},naiwa_offload={level},naiwa_models={level},naiwa_runtime={level}"
        ))
    });
    let ring_layer = LogRingLayer::new(logs.clone());
    if tui_mode {
        let _ = tracing_subscriber::registry()
            .with(filter)
            .with(ring_layer)
            .try_init();
    } else {
        let fmt_layer = tracing_subscriber::fmt::layer().with_target(false);
        let _ = tracing_subscriber::registry()
            .with(filter)
            .with(fmt_layer)
            .with(ring_layer)
            .try_init();
    }
    logs
}
