//! Application layer: CLI parsing, local GGUF model loading, Axum HTTP API, and server lifecycle.

pub mod args;
pub mod http;
pub mod load;
pub mod serve;
pub mod stats;
pub mod tool_call;
pub mod tui;

pub use args::{Cli, Command};
pub use serve::run_serve;
pub use stats::{LogRingBuffer, LogRingLayer};
pub use tui::run_remote_top;
