//! Shared live TUI dashboard powered by `ratatui` + `crossterm`.
//!
//! Runs in two modes using the exact same rendering pipeline:
//! - Embedded (`naiwa-rs serve --tui`): polls in-process `EngineMetrics`, `GpuMonitor`, and `LogRingBuffer`.
//! - Remote (`naiwa-rs top --url http://127.0.0.1:19981`): polls `GET /v1/stats` over HTTP/1.1.

use std::collections::VecDeque;
use std::io::{self, Stdout};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use crossterm::event::{self, Event, KeyCode, KeyEventKind, KeyModifiers};
use crossterm::execute;
use crossterm::terminal::{
    disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen,
};
use naiwa_runtime::EngineHandle;
use ratatui::backend::CrosstermBackend;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{
    Block, Borders, Cell, Gauge, Paragraph, Row, Sparkline, Table, Wrap,
};
use ratatui::{Frame, Terminal};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::sync::oneshot;

use crate::app::stats::{
    collect_server_stats, GpuMonitor, LogRingBuffer, ServerStatsSnapshot,
};

const HISTORY_LEN: usize = 60;

struct TerminalGuard {
    terminal: Terminal<CrosstermBackend<Stdout>>,
}

impl TerminalGuard {
    fn enter() -> Result<Self> {
        enable_raw_mode().context("failed to enable terminal raw mode (is stdout a TTY?)")?;
        let mut stdout = io::stdout();
        execute!(stdout, EnterAlternateScreen).context("failed to enter alternate screen")?;
        let backend = CrosstermBackend::new(stdout);
        let mut terminal = Terminal::new(backend).context("failed to initialize ratatui")?;
        terminal.clear()?;

        let prev_hook = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            let _ = disable_raw_mode();
            let _ = execute!(io::stdout(), LeaveAlternateScreen);
            prev_hook(info);
        }));

        Ok(Self { terminal })
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        let _ = disable_raw_mode();
        let _ = execute!(self.terminal.backend_mut(), LeaveAlternateScreen);
        let _ = self.terminal.show_cursor();
    }
}

struct DashboardState {
    mode_label: String,
    snapshot: ServerStatsSnapshot,
    connected: bool,
    last_error: Option<String>,
    paused: bool,
    expand_logs: bool,
    log_scroll: u16,
    tps_history: VecDeque<u64>,
    live_tps: f64,
    prev_live_tokens: Option<u64>,
    prev_sample_at: Option<Instant>,
    prev_moe: Option<(u64, u64, u64)>, // (hits, misses, staged)
    live_moe_hit_rate: Option<f64>,
}

impl DashboardState {
    fn new(mode_label: String) -> Self {
        Self {
            mode_label,
            snapshot: ServerStatsSnapshot::default(),
            connected: false,
            last_error: None,
            paused: false,
            expand_logs: false,
            log_scroll: 0,
            tps_history: VecDeque::from(vec![0u64; HISTORY_LEN]),
            live_tps: 0.0,
            prev_live_tokens: None,
            prev_sample_at: None,
            prev_moe: None,
            live_moe_hit_rate: None,
        }
    }

    fn clear_history(&mut self) {
        self.tps_history = VecDeque::from(vec![0u64; HISTORY_LEN]);
        self.live_tps = 0.0;
        self.prev_live_tokens = None;
        self.prev_sample_at = None;
        self.prev_moe = None;
        self.live_moe_hit_rate = None;
    }

    fn ingest(&mut self, snap: ServerStatsSnapshot) {
        let now = Instant::now();
        let mut inst_tps = 0.0;
        if let (Some(prev_tok), Some(prev_at)) = (self.prev_live_tokens, self.prev_sample_at) {
            let dt = now.duration_since(prev_at).as_secs_f64();
            if dt >= 0.05 && snap.engine.live_generated_tokens >= prev_tok {
                let dtok = snap.engine.live_generated_tokens - prev_tok;
                inst_tps = dtok as f64 / dt;
            }
        }
        // Smooth live_tps: prefer active decode sequence speed if instantaneous sample saw 0 tokens
        // between two multi-token DFlash2 verify bursts, otherwise exponential moving blend.
        if inst_tps > 0.0 {
            self.live_tps = if self.live_tps > 0.0 {
                0.55 * inst_tps + 0.45 * self.live_tps
            } else {
                inst_tps
            };
        } else if let Some(act) = snap
            .engine
            .active_requests
            .iter()
            .find(|a| a.phase == "decode" && a.live_tps > 0.0)
        {
            self.live_tps = act.live_tps;
        } else if snap.engine.requests_active == 0 {
            self.live_tps = 0.0;
        }

        if self.tps_history.len() >= HISTORY_LEN {
            self.tps_history.pop_front();
        }
        self.tps_history.push_back(self.live_tps.round() as u64);

        if snap.moe_cache.installed {
            let cur = (
                snap.moe_cache.hits,
                snap.moe_cache.misses,
                snap.moe_cache.staged,
            );
            if let Some(prev) = self.prev_moe {
                let dh = cur.0.saturating_sub(prev.0);
                let dm = cur.1.saturating_sub(prev.1);
                let ds = cur.2.saturating_sub(prev.2);
                let tot = dh + dm + ds;
                if tot > 0 {
                    self.live_moe_hit_rate = Some(dh as f64 / tot as f64);
                }
            }
            self.prev_moe = Some(cur);
        }

        self.prev_live_tokens = Some(snap.engine.live_generated_tokens);
        self.prev_sample_at = Some(now);
        self.snapshot = snap;
        self.connected = true;
        self.last_error = None;
    }

    fn mark_error(&mut self, err: String) {
        self.connected = false;
        self.last_error = Some(err);
    }
}

enum KeyAction {
    None,
    Quit,
    Reset,
}

fn handle_key(state: &mut DashboardState, code: KeyCode, mods: KeyModifiers) -> KeyAction {
    if code == KeyCode::Char('c') && mods.contains(KeyModifiers::CONTROL) {
        return KeyAction::Quit;
    }
    match code {
        KeyCode::Char('q') | KeyCode::Esc => KeyAction::Quit,
        KeyCode::Char('p') => {
            state.paused = !state.paused;
            KeyAction::None
        }
        KeyCode::Char('l') => {
            state.expand_logs = !state.expand_logs;
            state.log_scroll = 0;
            KeyAction::None
        }
        KeyCode::Char('r') => KeyAction::Reset,
        KeyCode::Up | KeyCode::Char('k') => {
            state.log_scroll = state.log_scroll.saturating_add(1);
            KeyAction::None
        }
        KeyCode::Down | KeyCode::Char('j') => {
            state.log_scroll = state.log_scroll.saturating_sub(1);
            KeyAction::None
        }
        _ => KeyAction::None,
    }
}

/// Run the embedded TUI alongside `naiwa-rs serve --tui`.
/// Triggers `shutdown_tx` when the user presses `q` or `Ctrl-C`.
pub fn run_embedded_tui(
    engine: EngineHandle,
    gpu: GpuMonitor,
    logs: LogRingBuffer,
    listen_addr: String,
    interval_ms: u64,
    shutdown_tx: oneshot::Sender<()>,
    external_stop: Arc<AtomicBool>,
) -> Result<()> {
    logs.mute_stderr();
    let mut guard = TerminalGuard::enter()?;
    let mut state = DashboardState::new("serve --tui".to_string());
    let tick = Duration::from_millis(interval_ms.clamp(100, 5000));
    let mut last_poll = Instant::now() - tick;

    while !external_stop.load(Ordering::Relaxed) {
        if !state.paused && last_poll.elapsed() >= tick {
            let snap = collect_server_stats(&engine, &gpu, &logs, &listen_addr, 200);
            state.ingest(snap);
            last_poll = Instant::now();
        }

        guard.terminal.draw(|f| render_dashboard(f, &state))?;

        let timeout = tick.saturating_sub(last_poll.elapsed()).min(Duration::from_millis(50));
        if event::poll(timeout)? {
            if let Event::Key(key) = event::read()? {
                if key.kind == KeyEventKind::Press {
                    match handle_key(&mut state, key.code, key.modifiers) {
                        KeyAction::Quit => break,
                        KeyAction::Reset => {
                            engine.metrics().reset_session_stats();
                            state.clear_history();
                            last_poll = Instant::now() - tick;
                        }
                        KeyAction::None => {}
                    }
                }
            }
        }
    }

    let _ = shutdown_tx.send(());
    Ok(())
}

/// Run the standalone attachable TUI client (`naiwa-rs top --url ...`).
pub async fn run_remote_top(url: String, interval_ms: u64) -> Result<()> {
    let base_url = url.trim_end_matches('/').to_string();
    let parsed = parse_http_url(&base_url)?;
    let tick = Duration::from_millis(interval_ms.clamp(100, 5000));

    let mut guard = TerminalGuard::enter()?;
    let mut state = DashboardState::new(format!("top {base_url}"));
    let mut last_poll = Instant::now() - tick;

    loop {
        if !state.paused && last_poll.elapsed() >= tick {
            match http_request_json::<ServerStatsSnapshot>(&parsed, "GET", "/v1/stats").await {
                Ok(snap) => state.ingest(snap),
                Err(e) => state.mark_error(e.to_string()),
            }
            last_poll = Instant::now();
        }

        guard.terminal.draw(|f| render_dashboard(f, &state))?;

        let timeout = Duration::from_millis(50);
        if event::poll(timeout)? {
            if let Event::Key(key) = event::read()? {
                if key.kind == KeyEventKind::Press {
                    match handle_key(&mut state, key.code, key.modifiers) {
                        KeyAction::Quit => break,
                        KeyAction::Reset => {
                            let _ =
                                http_request_json::<serde_json::Value>(&parsed, "POST", "/v1/stats/reset")
                                    .await;
                            state.clear_history();
                            last_poll = Instant::now() - tick;
                        }
                        KeyAction::None => {}
                    }
                }
            }
        }
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Rendering
// ---------------------------------------------------------------------------

fn render_dashboard(f: &mut Frame, state: &DashboardState) {
    let area = f.area();
    let log_constraint = if state.expand_logs {
        Constraint::Percentage(45)
    } else {
        Constraint::Length(6)
    };
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3), // Header
            Constraint::Length(9), // Throughput & GPU
            Constraint::Length(7), // Speculative & MoE/KV Cache
            Constraint::Min(6),    // Active + Recent Requests
            log_constraint,        // Logs
            Constraint::Length(1), // Footer help bar
        ])
        .split(area);

    render_header(f, rows[0], state);

    let top_cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(50), Constraint::Percentage(50)])
        .split(rows[1]);
    render_throughput_panel(f, top_cols[0], state);
    render_gpu_panel(f, top_cols[1], state);

    let mid_cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(50), Constraint::Percentage(50)])
        .split(rows[2]);
    render_spec_panel(f, mid_cols[0], state);
    render_cache_panel(f, mid_cols[1], state);

    render_requests_panel(f, rows[3], state);
    render_logs_panel(f, rows[4], state);
    render_footer(f, rows[5], state);
}

fn render_header(f: &mut Frame, area: Rect, state: &DashboardState) {
    let snap = &state.snapshot;
    let (status_label, status_color) = if !state.connected {
        ("✕ DISCONNECTED", Color::Red)
    } else if state.paused {
        ("⏸ PAUSED", Color::Yellow)
    } else if snap.engine.requests_active > 0 {
        ("● ACTIVE", Color::Green)
    } else {
        ("○ IDLE", Color::Cyan)
    };

    let model = if snap.model_id.is_empty() {
        "—"
    } else {
        snap.model_id.as_str()
    };
    let spec = if snap.engine.spec_mode.is_empty() {
        "—"
    } else {
        snap.engine.spec_mode.as_str()
    };
    let listen = if snap.listen_addr.is_empty() {
        "—"
    } else {
        snap.listen_addr.as_str()
    };

    let line = Line::from(vec![
        Span::styled(
            " NAIWA-RS ",
            Style::default()
                .fg(Color::Black)
                .bg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
        ),
        Span::raw(" "),
        Span::styled(
            status_label,
            Style::default()
                .fg(status_color)
                .add_modifier(Modifier::BOLD),
        ),
        Span::raw("  │  "),
        Span::styled("Model: ", Style::default().fg(Color::DarkGray)),
        Span::styled(model, Style::default().fg(Color::White).add_modifier(Modifier::BOLD)),
        Span::raw("  │  "),
        Span::styled("Spec: ", Style::default().fg(Color::DarkGray)),
        Span::styled(spec, Style::default().fg(Color::Magenta).add_modifier(Modifier::BOLD)),
        Span::raw("  │  "),
        Span::styled("Addr: ", Style::default().fg(Color::DarkGray)),
        Span::raw(listen),
        Span::raw("  │  "),
        Span::styled("Up: ", Style::default().fg(Color::DarkGray)),
        Span::raw(fmt_uptime(snap.engine.uptime_secs)),
    ]);

    let title = format!(" {} ", state.mode_label);
    let p = Paragraph::new(line).block(
        Block::default()
            .borders(Borders::ALL)
            .title(title)
            .border_style(Style::default().fg(Color::DarkGray)),
    );
    f.render_widget(p, area);
}

fn render_throughput_panel(f: &mut Frame, area: Rect, state: &DashboardState) {
    let block = Block::default()
        .borders(Borders::ALL)
        .title(" Throughput & Latency ")
        .border_style(Style::default().fg(Color::Cyan));
    let inner = block.inner(area);
    f.render_widget(block, area);

    let e = &state.snapshot.engine;
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(2), Constraint::Min(4)])
        .split(inner);

    let data: Vec<u64> = state.tps_history.iter().copied().collect();
    let spark_title = if state.live_tps > 0.0 {
        format!("Live Decode: {:.1} tok/s", state.live_tps)
    } else if e.last_decode_tps > 0.0 {
        format!("Live Decode: idle (last {:.1} tok/s)", e.last_decode_tps)
    } else {
        "Live Decode: idle".to_string()
    };
    let spark = Sparkline::default()
        .data(&data)
        .style(Style::default().fg(Color::Green));
    let top_row = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(46), Constraint::Percentage(54)])
        .split(chunks[0]);
    f.render_widget(
        Paragraph::new(Span::styled(
            spark_title,
            Style::default()
                .fg(Color::Green)
                .add_modifier(Modifier::BOLD),
        )),
        top_row[0],
    );
    f.render_widget(spark, top_row[1]);

    let lines = vec![
        Line::from(vec![
            Span::styled("TPOT:    ", Style::default().fg(Color::DarkGray)),
            Span::styled(
                fmt_ms_per_tok(e.last_tpot_ms),
                Style::default()
                    .fg(Color::Yellow)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::raw("  │  p50: "),
            Span::raw(fmt_ms_per_tok(e.p50_tpot_ms)),
            Span::raw("  │  Last: "),
            Span::raw(fmt_tps(e.last_decode_tps)),
        ]),
        Line::from(vec![
            Span::styled("TTFT:    ", Style::default().fg(Color::DarkGray)),
            Span::styled(
                fmt_ms(e.last_ttft_ms),
                Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD),
            ),
            Span::raw("  │  p50: "),
            Span::raw(fmt_ms(e.p50_ttft_ms)),
            Span::raw("  │  p95: "),
            Span::raw(fmt_ms(e.p95_ttft_ms)),
        ]),
        Line::from(vec![
            Span::styled("Prefill: ", Style::default().fg(Color::DarkGray)),
            Span::raw(fmt_tps(e.last_prefill_tps)),
            Span::raw("  │  Reqs: "),
            Span::styled(
                format!("{}", e.requests_active),
                Style::default().fg(Color::Green),
            ),
            Span::raw(format!(" active / {} queued / {} total", e.requests_queued, e.requests_total)),
        ]),
        Line::from(vec![
            Span::styled("Tokens:  ", Style::default().fg(Color::DarkGray)),
            Span::raw(format!(
                "{} prompt  │  {} generated",
                fmt_count(e.prompt_tokens_total),
                fmt_count(e.live_generated_tokens.max(e.completion_tokens_total))
            )),
        ]),
    ];
    f.render_widget(Paragraph::new(lines), chunks[1]);
}

fn render_gpu_panel(f: &mut Frame, area: Rect, state: &DashboardState) {
    let g = &state.snapshot.gpu;
    let title = if g.available {
        format!(" GPU #{}: {} ", g.device_index, g.name)
    } else {
        " GPU (NVML unavailable) ".to_string()
    };
    let block = Block::default()
        .borders(Borders::ALL)
        .title(title)
        .border_style(Style::default().fg(Color::Magenta));
    let inner = block.inner(area);
    f.render_widget(block, area);

    if !g.available {
        let msg = if let Some(err) = &state.last_error {
            format!("Disconnected: {err}")
        } else {
            "NVML telemetry unavailable (CPU mode or libnvidia-ml.so not found).".to_string()
        };
        f.render_widget(
            Paragraph::new(msg)
                .style(Style::default().fg(Color::DarkGray))
                .wrap(Wrap { trim: true }),
            inner,
        );
        return;
    }

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1),
            Constraint::Length(1),
            Constraint::Length(1),
            Constraint::Min(3),
        ])
        .split(inner);

    let vram_ratio = if g.vram_total_bytes > 0 {
        (g.vram_used_bytes as f64 / g.vram_total_bytes as f64).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let vram_color = if vram_ratio > 0.94 {
        Color::Red
    } else if vram_ratio > 0.85 {
        Color::Yellow
    } else {
        Color::Green
    };
    let proc_str = g
        .process_vram_bytes
        .map(|b| format!(" (proc {:.2}G)", b as f64 / 1073741824.0))
        .unwrap_or_default();
    let vram_label = format!(
        "VRAM {:.2}/{:.2} GiB ({:.0}%){proc_str}",
        g.vram_used_bytes as f64 / 1073741824.0,
        g.vram_total_bytes as f64 / 1073741824.0,
        vram_ratio * 100.0
    );
    f.render_widget(
        Gauge::default()
            .gauge_style(Style::default().fg(vram_color).bg(Color::DarkGray))
            .ratio(vram_ratio)
            .label(vram_label),
        chunks[0],
    );

    let util_ratio = (g.gpu_util_pct as f64 / 100.0).clamp(0.0, 1.0);
    f.render_widget(
        Gauge::default()
            .gauge_style(Style::default().fg(Color::Cyan).bg(Color::DarkGray))
            .ratio(util_ratio)
            .label(format!(
                "GPU Occupancy: {}%  │  Mem Ctrl: {}%",
                g.gpu_util_pct, g.mem_util_pct
            )),
        chunks[1],
    );

    let temp_color = if g.temperature_c >= 83 {
        Color::Red
    } else if g.temperature_c >= 70 {
        Color::Yellow
    } else {
        Color::Green
    };
    let power_str = match (g.power_w, g.power_limit_w) {
        (Some(p), Some(lim)) => format!("{p:.0}/{lim:.0} W"),
        (Some(p), None) => format!("{p:.0} W"),
        _ => "—".to_string(),
    };
    let fan_str = g
        .fan_pct
        .map(|v| format!("{v}%"))
        .unwrap_or_else(|| "—".to_string());
    let clk_str = match (g.sm_clock_mhz, g.mem_clock_mhz) {
        (Some(sm), Some(mem)) => format!("SM {sm} MHz │ Mem {mem} MHz"),
        (Some(sm), None) => format!("SM {sm} MHz"),
        _ => "—".to_string(),
    };
    let pcie_str = match (g.pcie_rx_kbps, g.pcie_tx_kbps) {
        (Some(rx), Some(tx)) => format!(
            "H2D(RX) {} │ D2H(TX) {}",
            fmt_kbps(rx),
            fmt_kbps(tx)
        ),
        _ => "—".to_string(),
    };

    let details = vec![
        Line::from(vec![
            Span::styled("Temp:  ", Style::default().fg(Color::DarkGray)),
            Span::styled(
                format!("{}°C", g.temperature_c),
                Style::default().fg(temp_color).add_modifier(Modifier::BOLD),
            ),
            Span::raw("  │  "),
            Span::styled("Power: ", Style::default().fg(Color::DarkGray)),
            Span::raw(power_str),
            Span::raw("  │  "),
            Span::styled("Fan: ", Style::default().fg(Color::DarkGray)),
            Span::raw(fan_str),
        ]),
        Line::from(vec![
            Span::styled("Clock: ", Style::default().fg(Color::DarkGray)),
            Span::raw(clk_str),
        ]),
        Line::from(vec![
            Span::styled("PCIe:  ", Style::default().fg(Color::DarkGray)),
            Span::raw(pcie_str),
        ]),
    ];
    f.render_widget(Paragraph::new(details), chunks[3]);
}

fn render_spec_panel(f: &mut Frame, area: Rect, state: &DashboardState) {
    let e = &state.snapshot.engine;
    let title = format!(" Speculative Decoding ({}) ", e.spec_mode);
    let block = Block::default()
        .borders(Borders::ALL)
        .title(title)
        .border_style(Style::default().fg(Color::Yellow));
    let inner = block.inner(area);
    f.render_widget(block, area);

    if e.spec_mode == "none" && e.spec_steps == 0 {
        f.render_widget(
            Paragraph::new("Speculative decoding disabled (pass --dflash-model or --mtp to enable).")
                .style(Style::default().fg(Color::DarkGray))
                .wrap(Wrap { trim: true }),
            inner,
        );
        return;
    }

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(1), Constraint::Min(3)])
        .split(inner);

    let acc_ratio = e.spec_accept_rate.clamp(0.0, 1.0);
    let acc_color = if acc_ratio >= 0.55 {
        Color::Green
    } else if acc_ratio >= 0.35 {
        Color::Yellow
    } else {
        Color::Red
    };
    f.render_widget(
        Gauge::default()
            .gauge_style(Style::default().fg(acc_color).bg(Color::DarkGray))
            .ratio(acc_ratio)
            .label(format!(
                "Draft Accept Rate: {:.1}%  │  Mean AL: {:.2} tok/step",
                acc_ratio * 100.0,
                e.spec_mean_accept_len
            )),
        chunks[0],
    );

    let lines = vec![
        Line::from(vec![
            Span::styled("Cycle Avg: ", Style::default().fg(Color::DarkGray)),
            Span::raw(format!(
                "Verify {}  │  Draft {}  │  Total {}",
                fmt_ms(e.spec_verify_ms_avg),
                fmt_ms(e.spec_draft_ms_avg),
                fmt_ms(e.spec_verify_ms_avg + e.spec_draft_ms_avg),
            )),
        ]),
        Line::from(vec![
            Span::styled("Counts:    ", Style::default().fg(Color::DarkGray)),
            Span::raw(format!(
                "{} accepted / {} drafted across {} verify steps",
                fmt_count(e.spec_accepted),
                fmt_count(e.spec_drafted),
                fmt_count(e.spec_steps),
            )),
        ]),
    ];
    f.render_widget(Paragraph::new(lines), chunks[1]);
}

fn render_cache_panel(f: &mut Frame, area: Rect, state: &DashboardState) {
    let block = Block::default()
        .borders(Borders::ALL)
        .title(" MoE Offload & KV Cache ")
        .border_style(Style::default().fg(Color::Blue));
    let inner = block.inner(area);
    f.render_widget(block, area);

    let e = &state.snapshot.engine;
    let m = &state.snapshot.moe_cache;
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1),
            Constraint::Length(1),
            Constraint::Min(2),
        ])
        .split(inner);

    // 1. MoE Expert Cache Hit Rate
    if m.installed {
        let rate = state.live_moe_hit_rate.unwrap_or(m.hit_rate).clamp(0.0, 1.0);
        let rate_color = if rate >= 0.70 {
            Color::Green
        } else if rate >= 0.45 {
            Color::Yellow
        } else {
            Color::Red
        };
        f.render_widget(
            Gauge::default()
                .gauge_style(Style::default().fg(rate_color).bg(Color::DarkGray))
                .ratio(rate)
                .label(format!(
                    "MoE GPU Hit: {:.1}% (cum {:.1}%)",
                    rate * 100.0,
                    m.hit_rate * 100.0
                )),
            chunks[0],
        );
    } else {
        f.render_widget(
            Paragraph::new("MoE Offload: inactive (full GPU weights or CPU mode)")
                .style(Style::default().fg(Color::DarkGray)),
            chunks[0],
        );
    }

    // 2. Paged KV Cache Usage
    let kv_ratio = if e.kv_blocks_total > 0 {
        (e.kv_blocks_used as f64 / e.kv_blocks_total as f64).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let kv_tokens_used = e.kv_blocks_used as usize * e.kv_block_size;
    let kv_tokens_total = e.kv_blocks_total as usize * e.kv_block_size;
    f.render_widget(
        Gauge::default()
            .gauge_style(Style::default().fg(Color::Blue).bg(Color::DarkGray))
            .ratio(kv_ratio)
            .label(format!(
                "KV Blocks: {}/{} ({}/{} tok, {:.1}%)",
                e.kv_blocks_used,
                e.kv_blocks_total,
                fmt_count(kv_tokens_used as u64),
                fmt_count(kv_tokens_total as u64),
                kv_ratio * 100.0
            )),
        chunks[1],
    );

    // 3. Miss Split + Prefix Cache + optional KV Offload
    let mut lines = Vec::new();
    if m.installed {
        let total_misses = m.misses + m.staged;
        let pcie_pct = if total_misses > 0 {
            100.0 * m.staged as f64 / total_misses as f64
        } else {
            0.0
        };
        let cpu_pct = if total_misses > 0 {
            100.0 * m.misses as f64 / total_misses as f64
        } else {
            0.0
        };
        let mut spans = vec![
            Span::styled("Miss Split: ", Style::default().fg(Color::DarkGray)),
            Span::raw(format!(
                "PCIe {pcie_pct:.0}% ({:.1} MiB) │ CPU {cpu_pct:.0}% │ Promos {}",
                m.pcie_bytes as f64 / (1024.0 * 1024.0),
                fmt_count(m.promotions),
            )),
        ];
        if m.result_stalls > 0 {
            spans.push(Span::styled(
                format!(" │ STALLS {}", m.result_stalls),
                Style::default().fg(Color::Red).add_modifier(Modifier::BOLD),
            ));
        }
        lines.push(Line::from(spans));
    }

    let pfx_total = e.prefix_cache_hits + e.prefix_cache_misses;
    let pfx_rate = if pfx_total > 0 {
        format!("{:.0}%", 100.0 * e.prefix_cache_hits as f64 / pfx_total as f64)
    } else {
        "—".to_string()
    };
    let mut pfx_line = format!(
        "Prefix Cache: {}/{} slots │ hits {} / {} ({pfx_rate})",
        e.prefix_cache_slots_used,
        e.prefix_cache_slots_total,
        e.prefix_cache_hits,
        pfx_total
    );
    if let Some(kvo) = &e.kv_offload {
        pfx_line.push_str(&format!(
            " │ KV-Offload {:.0}% hit ({:.1}M H2D)",
            kvo.hit_rate * 100.0,
            kvo.staged_bytes as f64 / (1024.0 * 1024.0),
        ));
    }
    lines.push(Line::from(Span::raw(pfx_line)));
    f.render_widget(Paragraph::new(lines), chunks[2]);
}

fn render_requests_panel(f: &mut Frame, area: Rect, state: &DashboardState) {
    let e = &state.snapshot.engine;
    let block = Block::default()
        .borders(Borders::ALL)
        .title(format!(
            " Requests (active: {}, recent: {}) ",
            e.active_requests.len(),
            e.recent_requests.len()
        ))
        .border_style(Style::default().fg(Color::DarkGray));

    let header = Row::new(vec![
        Cell::from("ID"),
        Cell::from("State"),
        Cell::from("Prompt (Cache)"),
        Cell::from("Gen"),
        Cell::from("TTFT"),
        Cell::from("TPOT"),
        Cell::from("Decode"),
        Cell::from("Accept / AL"),
    ])
    .style(
        Style::default()
            .fg(Color::Cyan)
            .add_modifier(Modifier::BOLD),
    );

    let mut rows: Vec<Row> = Vec::new();

    for act in &e.active_requests {
        let state_str = if act.phase == "prefill" {
            format!("PREFILL {}/{}", act.prompt_cursor, act.prompt_tokens)
        } else {
            "DECODE ●".to_string()
        };
        rows.push(
            Row::new(vec![
                Cell::from(format!("#{}", act.id)),
                Cell::from(Span::styled(
                    state_str,
                    Style::default()
                        .fg(Color::Green)
                        .add_modifier(Modifier::BOLD),
                )),
                Cell::from(format!("{}", act.prompt_tokens)),
                Cell::from(format!("{}/{}", act.generated_tokens, act.max_tokens)),
                Cell::from(fmt_ms(act.elapsed_ms)),
                Cell::from(if act.live_tps > 0.0 {
                    fmt_ms_per_tok(1000.0 / act.live_tps)
                } else {
                    "—".to_string()
                }),
                Cell::from(fmt_tps(act.live_tps)),
                Cell::from("live"),
            ])
            .style(Style::default().fg(Color::White)),
        );
    }

    for req in e.recent_requests.iter().rev() {
        let prompt_str = if req.cached_prompt_tokens > 0 {
            format!("{} ({})", req.prompt_tokens, req.cached_prompt_tokens)
        } else {
            format!("{}", req.prompt_tokens)
        };
        let spec_str = if req.spec_steps > 0 && req.spec_drafted > 0 {
            let rate = 100.0 * req.spec_accepted as f64 / req.spec_drafted as f64;
            let al = 1.0 + (req.spec_accepted as f64 / req.spec_steps as f64);
            format!("{rate:.0}% / {al:.2}")
        } else {
            "—".to_string()
        };
        rows.push(Row::new(vec![
            Cell::from(format!("#{}", req.id)),
            Cell::from(req.finish_reason.clone()),
            Cell::from(prompt_str),
            Cell::from(format!("{}", req.completion_tokens)),
            Cell::from(fmt_ms(req.ttft_ms)),
            Cell::from(fmt_ms_per_tok(req.tpot_ms)),
            Cell::from(fmt_tps(req.decode_tps)),
            Cell::from(spec_str),
        ]));
    }

    let table = Table::new(
        rows,
        [
            Constraint::Length(6),
            Constraint::Length(16),
            Constraint::Length(16),
            Constraint::Length(10),
            Constraint::Length(11),
            Constraint::Length(12),
            Constraint::Length(13),
            Constraint::Min(12),
        ],
    )
    .header(header)
    .block(block);
    f.render_widget(table, area);
}

fn render_logs_panel(f: &mut Frame, area: Rect, state: &DashboardState) {
    let title = if state.expand_logs {
        " Engine Logs (expanded — ↑/↓ scroll, l collapse) "
    } else {
        " Engine Logs (l expand) "
    };
    let block = Block::default()
        .borders(Borders::ALL)
        .title(title)
        .border_style(Style::default().fg(Color::DarkGray));
    let inner_height = area.height.saturating_sub(2) as usize;

    let logs = &state.snapshot.logs;
    let total = logs.len();
    let max_scroll = total.saturating_sub(inner_height);
    let scroll_from_bottom = (state.log_scroll as usize).min(max_scroll);
    let end = total.saturating_sub(scroll_from_bottom);
    let start = end.saturating_sub(inner_height);

    let mut lines: Vec<Line> = Vec::with_capacity(inner_height);
    if let Some(err) = &state.last_error {
        lines.push(Line::from(Span::styled(
            format!("CONNECTION ERROR: {err}"),
            Style::default().fg(Color::Red).add_modifier(Modifier::BOLD),
        )));
    }
    for raw in &logs[start..end] {
        let style = if raw.contains(" ERROR ") {
            Style::default().fg(Color::Red)
        } else if raw.contains("  WARN ") {
            Style::default().fg(Color::Yellow)
        } else if raw.contains(" DEBUG ") || raw.contains(" TRACE ") {
            Style::default().fg(Color::DarkGray)
        } else {
            Style::default().fg(Color::Gray)
        };
        lines.push(Line::from(Span::styled(raw.as_str(), style)));
    }

    let p = Paragraph::new(lines).block(block);
    f.render_widget(p, area);
}

fn render_footer(f: &mut Frame, area: Rect, state: &DashboardState) {
    let pause_hint = if state.paused { "[p] Resume" } else { "[p] Pause" };
    let line = Line::from(vec![
        Span::styled(" [q / Ctrl-C] ", Style::default().fg(Color::Yellow)),
        Span::raw("Quit  "),
        Span::styled("[l] ", Style::default().fg(Color::Yellow)),
        Span::raw("Toggle Logs  "),
        Span::styled("[↑/↓] ", Style::default().fg(Color::Yellow)),
        Span::raw("Scroll Logs  "),
        Span::styled(format!("{pause_hint}  "), Style::default().fg(Color::Yellow)),
        Span::styled("[r] ", Style::default().fg(Color::Yellow)),
        Span::raw("Reset Session Stats"),
    ]);
    f.render_widget(Paragraph::new(line), area);
}

// ---------------------------------------------------------------------------
// Formatting helpers
// ---------------------------------------------------------------------------

fn fmt_uptime(secs: f64) -> String {
    let s = secs.max(0.0) as u64;
    let h = s / 3600;
    let m = (s % 3600) / 60;
    let sec = s % 60;
    if h > 0 {
        format!("{h}h{m:02}m{sec:02}s")
    } else if m > 0 {
        format!("{m}m{sec:02}s")
    } else {
        format!("{sec}s")
    }
}

fn fmt_ms(ms: f64) -> String {
    if ms <= 0.0 || !ms.is_finite() {
        "—".to_string()
    } else if ms >= 1000.0 {
        format!("{:.2}s", ms / 1000.0)
    } else {
        format!("{ms:.1}ms")
    }
}

fn fmt_ms_per_tok(ms: f64) -> String {
    if ms <= 0.0 || !ms.is_finite() {
        "—".to_string()
    } else {
        format!("{ms:.2} ms/t")
    }
}

fn fmt_tps(tps: f64) -> String {
    if tps <= 0.0 || !tps.is_finite() {
        "—".to_string()
    } else {
        format!("{tps:.1} tok/s")
    }
}

fn fmt_count(n: u64) -> String {
    if n >= 1_000_000 {
        format!("{:.2}M", n as f64 / 1_000_000.0)
    } else if n >= 10_000 {
        format!("{:.1}k", n as f64 / 1_000.0)
    } else {
        n.to_string()
    }
}

fn fmt_kbps(kbps: u32) -> String {
    let mbps = kbps as f64 / 1024.0;
    if mbps >= 1024.0 {
        format!("{:.2} GB/s", mbps / 1024.0)
    } else {
        format!("{mbps:.0} MB/s")
    }
}

// ---------------------------------------------------------------------------
// Minimal zero-dependency async HTTP/1.1 JSON client for `naiwa-rs top`
// ---------------------------------------------------------------------------

struct ParsedHttpUrl {
    host_header: String,
    connect_addr: String,
    base_path: String,
}

fn parse_http_url(raw: &str) -> Result<ParsedHttpUrl> {
    let stripped = raw
        .strip_prefix("http://")
        .ok_or_else(|| anyhow::anyhow!("only http:// URLs are supported (got `{raw}`)"))?;
    let (authority, path) = match stripped.find('/') {
        Some(idx) => (&stripped[..idx], &stripped[idx..]),
        None => (stripped, ""),
    };
    if authority.is_empty() {
        bail!("missing host in URL `{raw}`");
    }
    let connect_addr = if authority.starts_with('[') {
        if authority.contains("]:") {
            authority.to_string()
        } else {
            format!("{authority}:80")
        }
    } else if authority.contains(':') {
        authority.to_string()
    } else {
        format!("{authority}:80")
    };
    Ok(ParsedHttpUrl {
        host_header: authority.to_string(),
        connect_addr,
        base_path: path.trim_end_matches('/').to_string(),
    })
}

async fn http_request_json<T: serde::de::DeserializeOwned>(
    target: &ParsedHttpUrl,
    method: &str,
    path: &str,
) -> Result<T> {
    let full_path = format!("{}{}", target.base_path, path);
    let mut stream = tokio::time::timeout(
        Duration::from_secs(2),
        TcpStream::connect(&target.connect_addr),
    )
    .await
    .context("connect timeout")?
    .with_context(|| format!("failed to connect to {}", target.connect_addr))?;

    let req = format!(
        "{method} {full_path} HTTP/1.1\r\nHost: {}\r\nConnection: close\r\nAccept: application/json\r\nContent-Length: 0\r\n\r\n",
        target.host_header
    );
    stream.write_all(req.as_bytes()).await?;

    let mut raw = Vec::with_capacity(8192);
    tokio::time::timeout(Duration::from_secs(2), stream.read_to_end(&mut raw))
        .await
        .context("read timeout")??;

    let split = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or_else(|| anyhow::anyhow!("malformed HTTP response"))?;
    let head = std::str::from_utf8(&raw[..split]).context("invalid UTF-8 headers")?;
    let status_line = head.lines().next().unwrap_or("");
    if !status_line.contains(" 200 ") {
        bail!("HTTP error: {status_line}");
    }
    let is_chunked = head
        .lines()
        .any(|l| l.to_ascii_lowercase().starts_with("transfer-encoding:") && l.to_ascii_lowercase().contains("chunked"));
    let body_bytes = &raw[split + 4..];
    let decoded = if is_chunked {
        decode_chunked_body(body_bytes)?
    } else {
        body_bytes.to_vec()
    };
    let parsed: T = serde_json::from_slice(&decoded).context("failed to parse JSON response")?;
    Ok(parsed)
}

fn decode_chunked_body(mut data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    loop {
        let Some(pos) = data.windows(2).position(|w| w == b"\r\n") else {
            break;
        };
        let size_str = std::str::from_utf8(&data[..pos])?
            .split(';')
            .next()
            .unwrap_or("")
            .trim();
        let size = usize::from_str_radix(size_str, 16)
            .with_context(|| format!("invalid chunk size `{size_str}`"))?;
        data = &data[pos + 2..];
        if size == 0 {
            break;
        }
        if data.len() < size {
            bail!("truncated chunked HTTP response");
        }
        out.extend_from_slice(&data[..size]);
        data = &data[size..];
        if data.starts_with(b"\r\n") {
            data = &data[2..];
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_http_url_handles_ipv4_ipv6_and_paths() {
        let u = parse_http_url("http://127.0.0.1:19981").unwrap();
        assert_eq!(u.connect_addr, "127.0.0.1:19981");
        assert_eq!(u.base_path, "");

        let u2 = parse_http_url("http://localhost/prefix/").unwrap();
        assert_eq!(u2.connect_addr, "localhost:80");
        assert_eq!(u2.base_path, "/prefix");

        let u3 = parse_http_url("http://[::1]:19981").unwrap();
        assert_eq!(u3.connect_addr, "[::1]:19981");

        assert!(parse_http_url("https://example.com").is_err());
    }

    #[test]
    fn decode_chunked_reassembles_chunks() {
        let raw = b"5\r\n{\"a\":\r\n2\r\n1}\r\n0\r\n\r\n";
        assert_eq!(decode_chunked_body(raw).unwrap(), b"{\"a\":1}");
    }

    #[test]
    fn dashboard_renders_cleanly_with_populated_and_empty_snapshots() {
        use naiwa_runtime::{ActiveRequestMetric, RequestMetric};
        use ratatui::backend::TestBackend;

        let backend = TestBackend::new(120, 40);
        let mut terminal = Terminal::new(backend).unwrap();

        let mut state = DashboardState::new("serve --tui".to_string());
        terminal.draw(|f| render_dashboard(f, &state)).unwrap();

        let mut snap = ServerStatsSnapshot {
            model_id: "qwen4-35b-a3b".to_string(),
            max_model_len: 32768,
            listen_addr: "127.0.0.1:19981".to_string(),
            pid: 4242,
            timestamp_unix_ms: 1_700_000_000_000,
            logs: vec![
                "16:20:01  INFO Server listening on http://127.0.0.1:19981".to_string(),
                "16:20:05  WARN example warning".to_string(),
            ],
            ..ServerStatsSnapshot::default()
        };
        snap.engine.uptime_secs = 125.0;
        snap.engine.spec_mode = "dflash2 (b=6)".to_string();
        snap.engine.requests_total = 4;
        snap.engine.requests_active = 1;
        snap.engine.live_generated_tokens = 1024;
        snap.engine.kv_blocks_used = 32;
        snap.engine.kv_blocks_total = 1024;
        snap.engine.kv_block_size = 32;
        snap.engine.spec_steps = 100;
        snap.engine.spec_drafted = 500;
        snap.engine.spec_accepted = 320;
        snap.engine.spec_accept_rate = 0.64;
        snap.engine.spec_mean_accept_len = 4.20;
        snap.engine.spec_verify_ms_avg = 15.8;
        snap.engine.spec_draft_ms_avg = 1.45;
        snap.engine.last_ttft_ms = 52.8;
        snap.engine.last_tpot_ms = 4.16;
        snap.engine.last_decode_tps = 240.4;
        snap.engine.p50_tpot_ms = 4.20;
        snap.engine.active_requests.push(ActiveRequestMetric {
            id: 4,
            phase: "decode".to_string(),
            prompt_tokens: 175,
            prompt_cursor: 175,
            generated_tokens: 120,
            max_tokens: 256,
            elapsed_ms: 560.0,
            live_tps: 238.5,
        });
        snap.engine.recent_requests.push(RequestMetric {
            id: 3,
            prompt_tokens: 175,
            cached_prompt_tokens: 175,
            completion_tokens: 256,
            ttft_ms: 52.8,
            tpot_ms: 4.16,
            decode_tps: 240.6,
            prefill_tps: 0.0,
            total_ms: 1113.0,
            spec_steps: 61,
            spec_drafted: 305,
            spec_accepted: 194,
            finish_reason: "length".to_string(),
            finished_at_unix_ms: 1_700_000_000_000,
        });
        snap.moe_cache.installed = true;
        snap.moe_cache.hits = 7800;
        snap.moe_cache.misses = 1100;
        snap.moe_cache.staged = 1100;
        snap.moe_cache.hit_rate = 0.78;
        snap.moe_cache.pcie_bytes = 420 * 1024 * 1024;
        snap.gpu.available = true;
        snap.gpu.name = "NVIDIA GeForce RTX 4070".to_string();
        snap.gpu.vram_used_bytes = 11 * 1024 * 1024 * 1024;
        snap.gpu.vram_total_bytes = 12 * 1024 * 1024 * 1024;
        snap.gpu.gpu_util_pct = 91;
        snap.gpu.mem_util_pct = 76;
        snap.gpu.temperature_c = 64;
        snap.gpu.power_w = Some(168.0);
        snap.gpu.power_limit_w = Some(200.0);
        snap.gpu.sm_clock_mhz = Some(2610);
        snap.gpu.pcie_rx_kbps = Some(6_400_000);
        snap.gpu.pcie_tx_kbps = Some(120_000);

        state.ingest(snap);
        terminal.draw(|f| render_dashboard(f, &state)).unwrap();

        let buf = terminal.backend().buffer().clone();
        let rendered: String = buf.content.iter().map(|c| c.symbol()).collect();
        assert!(rendered.contains("NAIWA-RS"));
        assert!(rendered.contains("RTX 4070"));
        assert!(rendered.contains("dflash2 (b=6)"));
        assert!(rendered.contains("64.0%"));
        assert!(rendered.contains("MoE GPU Hit"));
    }
}
