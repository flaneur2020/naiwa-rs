//! Lightweight OpenAI- and Anthropic-compatible Axum HTTP server.
//!
//! Endpoints:
//! - `GET  /health`
//! - `GET  /metrics`
//! - `GET  /v1/models`
//! - `POST /v1/completions`        (non-streaming + SSE streaming)
//! - `POST /v1/chat/completions`   (non-streaming + SSE streaming)
//! - `POST /v1/messages`           (Anthropic Messages API, non-streaming + SSE streaming)

use std::collections::VecDeque;
use std::convert::Infallible;
use std::sync::Arc;

use axum::{
    extract::State,
    http::{header, StatusCode},
    response::{
        sse::{Event, KeepAlive, Sse},
        IntoResponse, Response,
    },
    routing::{get, post},
    Json, Router,
};
use futures::stream;
use naiwa_runtime::{
    ChatMessage, EngineHandle, FinishReason, GenerationRequest, SamplingParams, StreamEvent,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::sync::mpsc;
use uuid::Uuid;

use crate::app::stats::{collect_server_stats, GpuMonitor, LogRingBuffer};
use crate::app::tool_call::{
    ChatOutputParser, ParsedChunk, ParsedToolCall, ThinkSplitter, ToolSchemas,
};

#[derive(Clone)]
pub struct AppState {
    pub engine: EngineHandle,
    pub enable_metrics: bool,
    pub gpu: GpuMonitor,
    pub logs: LogRingBuffer,
    pub listen_addr: String,
}

pub fn build_router(state: AppState) -> Router {
    let mut router = Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(list_models))
        .route("/v1/stats", get(server_stats))
        .route("/v1/stats/reset", post(reset_server_stats))
        .route("/v1/completions", post(completions))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/messages", post(anthropic_messages));
    if state.enable_metrics {
        router = router.route("/metrics", get(metrics));
    }
    router.with_state(Arc::new(state))
}

async fn health() -> impl IntoResponse {
    (StatusCode::OK, Json(json!({ "status": "ok" })))
}

async fn server_stats(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let snap = collect_server_stats(
        &state.engine,
        &state.gpu,
        &state.logs,
        &state.listen_addr,
        120,
    );
    (StatusCode::OK, Json(snap))
}

async fn reset_server_stats(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    state.engine.metrics().reset_session_stats();
    (StatusCode::OK, Json(json!({ "status": "reset" })))
}

async fn metrics(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let body = state.engine.metrics().render_prometheus();
    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, "text/plain; version=0.0.4; charset=utf-8")],
        body,
    )
}

async fn list_models(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let now = unix_now();
    Json(json!({
        "object": "list",
        "data": [{
            "id": state.engine.model_id(),
            "object": "model",
            "created": now,
            "owned_by": "naiwa-rs",
            "max_model_len": state.engine.max_model_len(),
        }]
    }))
}

// ---------------------------------------------------------------------------
// OpenAI /v1/completions
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct CompletionRequest {
    #[allow(dead_code)]
    model: Option<String>,
    prompt: Value,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stop: Option<Value>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    stream_options: Option<StreamOptions>,
    #[serde(default)]
    ignore_eos: bool,
}

#[derive(Deserialize, Default)]
struct StreamOptions {
    #[serde(default)]
    include_usage: bool,
}

async fn completions(
    State(state): State<Arc<AppState>>,
    Json(req): Json<CompletionRequest>,
) -> Response {
    let prompt_str = match extract_prompt_text(&req.prompt) {
        Ok(s) => s,
        Err(msg) => return error_response(StatusCode::BAD_REQUEST, &msg),
    };
    let prompt_tokens = match state.engine.tokenizer().encode(&prompt_str, true) {
        Ok(ids) => ids,
        Err(e) => return error_response(StatusCode::BAD_REQUEST, &format!("tokenize failed: {e}")),
    };
    let sampling = SamplingParams {
        temperature: req.temperature.unwrap_or(0.0),
        top_p: req.top_p.unwrap_or(1.0),
        top_k: req.top_k.unwrap_or(0),
        seed: req.seed,
        max_tokens: req.max_tokens.unwrap_or(256),
        stop: parse_stop_list(req.stop.as_ref()),
        stop_token_ids: Vec::new(),
        ignore_eos: req.ignore_eos,
    };

    let rx = match state.engine.generate(GenerationRequest {
        prompt_tokens,
        sampling,
    }) {
        Ok(rx) => rx,
        Err(e) => return error_response(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
    };

    let id = format!("cmpl-{}", Uuid::new_v4().simple());
    let created = unix_now();
    let model = state.engine.model_id().to_string();

    if req.stream {
        let include_usage = req.stream_options.as_ref().is_some_and(|o| o.include_usage);
        return sse_completions_stream(rx, id, created, model, include_usage);
    }

    match collect_all(rx).await {
        Ok(done) => Json(json!({
            "id": id,
            "object": "text_completion",
            "created": created,
            "model": model,
            "choices": [{
                "index": 0,
                "text": done.text,
                "logprobs": Value::Null,
                "finish_reason": done.finish_reason.as_openai_str(),
            }],
            "usage": {
                "prompt_tokens": done.prompt_tokens,
                "completion_tokens": done.completion_tokens,
                "total_tokens": done.prompt_tokens + done.completion_tokens,
            }
        }))
        .into_response(),
        Err(msg) => error_response(StatusCode::INTERNAL_SERVER_ERROR, &msg),
    }
}

fn sse_completions_stream(
    rx: mpsc::UnboundedReceiver<StreamEvent>,
    id: String,
    created: u64,
    model: String,
    include_usage: bool,
) -> Response {
    struct Ctx {
        rx: mpsc::UnboundedReceiver<StreamEvent>,
        id: String,
        created: u64,
        model: String,
        include_usage: bool,
        finished: bool,
        sent_done_marker: bool,
    }
    let ctx = Ctx {
        rx,
        id,
        created,
        model,
        include_usage,
        finished: false,
        sent_done_marker: false,
    };
    let s = stream::unfold(ctx, |mut c| async move {
        if c.sent_done_marker {
            return None;
        }
        if c.finished {
            c.sent_done_marker = true;
            return Some((Ok::<Event, Infallible>(Event::default().data("[DONE]")), c));
        }
        match c.rx.recv().await {
            Some(StreamEvent::Token { text, .. }) => {
                let payload = json!({
                    "id": c.id,
                    "object": "text_completion",
                    "created": c.created,
                    "model": c.model,
                    "choices": [{
                        "index": 0,
                        "text": text,
                        "logprobs": Value::Null,
                        "finish_reason": Value::Null,
                    }]
                });
                Some((Ok(Event::default().data(payload.to_string())), c))
            }
            Some(StreamEvent::Done {
                finish_reason,
                prompt_tokens,
                completion_tokens,
                ..
            }) => {
                c.finished = true;
                let mut payload = json!({
                    "id": c.id,
                    "object": "text_completion",
                    "created": c.created,
                    "model": c.model,
                    "choices": [{
                        "index": 0,
                        "text": "",
                        "logprobs": Value::Null,
                        "finish_reason": finish_reason.as_openai_str(),
                    }]
                });
                if c.include_usage {
                    payload["usage"] = json!({
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": prompt_tokens + completion_tokens,
                    });
                }
                Some((Ok(Event::default().data(payload.to_string())), c))
            }
            Some(StreamEvent::Error(e)) => {
                c.sent_done_marker = true;
                let payload = json!({ "error": { "message": e, "type": "server_error" } });
                Some((Ok(Event::default().data(payload.to_string())), c))
            }
            None => {
                c.sent_done_marker = true;
                Some((Ok(Event::default().data("[DONE]")), c))
            }
        }
    });
    Sse::new(s).keep_alive(KeepAlive::default()).into_response()
}

// ---------------------------------------------------------------------------
// OpenAI /v1/chat/completions
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct ChatCompletionRequest {
    #[allow(dead_code)]
    model: Option<String>,
    messages: Vec<ChatMessage>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    max_completion_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stop: Option<Value>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    stream_options: Option<StreamOptions>,
    #[serde(default)]
    tools: Option<Value>,
    #[serde(default)]
    enable_thinking: Option<bool>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    chat_template_kwargs: Option<Value>,
    #[serde(default)]
    ignore_eos: bool,
}

async fn chat_completions(
    State(state): State<Arc<AppState>>,
    Json(req): Json<ChatCompletionRequest>,
) -> Response {
    let enable_thinking = req.enable_thinking.or_else(|| {
        req.chat_template_kwargs
            .as_ref()
            .and_then(|v| v.get("enable_thinking"))
            .and_then(Value::as_bool)
    });
    let reasoning_effort = req.reasoning_effort.as_deref().or_else(|| {
        req.chat_template_kwargs.as_ref().and_then(|v| {
            v.get("reasoning_effort")
                .or_else(|| v.get("effort"))
                .and_then(Value::as_str)
        })
    });

    let rendered = match state.engine.tokenizer().apply_chat_template(
        &req.messages,
        true,
        enable_thinking,
        reasoning_effort,
        req.tools.as_ref(),
    ) {
        Ok(s) => s,
        Err(e) => {
            return error_response(
                StatusCode::BAD_REQUEST,
                &format!("chat_template error: {e}"),
            )
        }
    };

    let prompt_tokens = match state.engine.tokenizer().encode(&rendered, false) {
        Ok(ids) => ids,
        Err(e) => return error_response(StatusCode::BAD_REQUEST, &format!("tokenize failed: {e}")),
    };

    let sampling = SamplingParams {
        temperature: req.temperature.unwrap_or(0.0),
        top_p: req.top_p.unwrap_or(1.0),
        top_k: req.top_k.unwrap_or(0),
        seed: req.seed,
        max_tokens: req.max_completion_tokens.or(req.max_tokens).unwrap_or(512),
        stop: parse_stop_list(req.stop.as_ref()),
        stop_token_ids: Vec::new(),
        ignore_eos: req.ignore_eos,
    };

    let rx = match state.engine.generate(GenerationRequest {
        prompt_tokens,
        sampling,
    }) {
        Ok(rx) => rx,
        Err(e) => return error_response(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
    };

    let id = format!("chatcmpl-{}", Uuid::new_v4().simple());
    let created = unix_now();
    let model = state.engine.model_id().to_string();

    let starts_in_thinking = rendered.trim_end().ends_with("<think>");
    let think_end_id = state.engine.tokenizer().think_end_token_id();
    let think_start_id = state.engine.tokenizer().think_start_token_id();
    let tool_call_start_id = state.engine.tokenizer().tool_call_start_token_id();
    let tool_call_end_id = state.engine.tokenizer().tool_call_end_token_id();
    let (schemas, tools_enabled) = ToolSchemas::from_request_tools(req.tools.as_ref());
    let parser = ChatOutputParser::new(
        ThinkSplitter::new(starts_in_thinking, think_start_id, think_end_id),
        tool_call_start_id,
        tool_call_end_id,
        tools_enabled,
        schemas,
    );

    if req.stream {
        let include_usage = req.stream_options.as_ref().is_some_and(|o| o.include_usage);
        return sse_chat_stream(rx, id, created, model, include_usage, parser);
    }

    match collect_all_with_parser(rx, parser).await {
        Ok(done) => {
            let has_tools = !done.tool_calls.is_empty();
            let content_val = if done.text.is_empty() && has_tools {
                Value::Null
            } else {
                json!(done.text)
            };
            let mut message = json!({
                "role": "assistant",
                "content": content_val,
            });
            if let Some(reasoning) = done.reasoning {
                message["reasoning_content"] = json!(reasoning);
            }
            if has_tools {
                let tc_json: Vec<Value> = done
                    .tool_calls
                    .iter()
                    .map(|tc| {
                        json!({
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": tc.arguments,
                            }
                        })
                    })
                    .collect();
                message["tool_calls"] = Value::Array(tc_json);
            }
            let finish_reason = if has_tools && done.finish_reason == FinishReason::Stop {
                "tool_calls"
            } else {
                done.finish_reason.as_openai_str()
            };
            Json(json!({
                "id": id,
                "object": "chat.completion",
                "created": created,
                "model": model,
                "choices": [{
                    "index": 0,
                    "message": message,
                    "finish_reason": finish_reason,
                }],
                "usage": {
                    "prompt_tokens": done.prompt_tokens,
                    "completion_tokens": done.completion_tokens,
                    "total_tokens": done.prompt_tokens + done.completion_tokens,
                }
            }))
            .into_response()
        }
        Err(msg) => error_response(StatusCode::INTERNAL_SERVER_ERROR, &msg),
    }
}

fn sse_chat_stream(
    rx: mpsc::UnboundedReceiver<StreamEvent>,
    id: String,
    created: u64,
    model: String,
    include_usage: bool,
    parser: ChatOutputParser,
) -> Response {
    struct Ctx {
        rx: mpsc::UnboundedReceiver<StreamEvent>,
        id: String,
        created: u64,
        model: String,
        include_usage: bool,
        parser: ChatOutputParser,
        sent_role: bool,
        next_tool_index: usize,
        pending: VecDeque<String>,
        finished: bool,
        sent_done_marker: bool,
    }
    impl Ctx {
        fn enqueue_chunk(&mut self, parsed: ParsedChunk) {
            if !parsed.reasoning.is_empty() || !parsed.content.is_empty() {
                let mut delta = serde_json::Map::new();
                if !self.sent_role {
                    self.sent_role = true;
                    delta.insert("role".to_string(), json!("assistant"));
                }
                if !parsed.reasoning.is_empty() {
                    delta.insert("reasoning_content".to_string(), json!(parsed.reasoning));
                }
                if !parsed.content.is_empty() {
                    delta.insert("content".to_string(), json!(parsed.content));
                }
                let payload = json!({
                    "id": self.id,
                    "object": "chat.completion.chunk",
                    "created": self.created,
                    "model": self.model,
                    "choices": [{
                        "index": 0,
                        "delta": Value::Object(delta),
                        "finish_reason": Value::Null,
                    }]
                });
                self.pending.push_back(payload.to_string());
            }
            if !parsed.tool_calls.is_empty() {
                let mut delta = serde_json::Map::new();
                if !self.sent_role {
                    self.sent_role = true;
                    delta.insert("role".to_string(), json!("assistant"));
                }
                let tc_deltas: Vec<Value> = parsed
                    .tool_calls
                    .into_iter()
                    .map(|tc| {
                        let idx = self.next_tool_index;
                        self.next_tool_index += 1;
                        json!({
                            "index": idx,
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": tc.arguments,
                            }
                        })
                    })
                    .collect();
                delta.insert("tool_calls".to_string(), Value::Array(tc_deltas));
                let payload = json!({
                    "id": self.id,
                    "object": "chat.completion.chunk",
                    "created": self.created,
                    "model": self.model,
                    "choices": [{
                        "index": 0,
                        "delta": Value::Object(delta),
                        "finish_reason": Value::Null,
                    }]
                });
                self.pending.push_back(payload.to_string());
            }
        }
    }
    let ctx = Ctx {
        rx,
        id,
        created,
        model,
        include_usage,
        parser,
        sent_role: false,
        next_tool_index: 0,
        pending: VecDeque::new(),
        finished: false,
        sent_done_marker: false,
    };
    let s = stream::unfold(ctx, |mut c| async move {
        if let Some(data) = c.pending.pop_front() {
            return Some((Ok::<Event, Infallible>(Event::default().data(data)), c));
        }
        if c.sent_done_marker {
            return None;
        }
        if c.finished {
            c.sent_done_marker = true;
            return Some((Ok(Event::default().data("[DONE]")), c));
        }
        loop {
            match c.rx.recv().await {
                Some(StreamEvent::Token { id, text }) => {
                    let parsed = c.parser.push(id, &text);
                    if parsed.is_empty() {
                        continue;
                    }
                    c.enqueue_chunk(parsed);
                    if let Some(data) = c.pending.pop_front() {
                        return Some((Ok(Event::default().data(data)), c));
                    }
                }
                Some(StreamEvent::Done {
                    finish_reason,
                    prompt_tokens,
                    completion_tokens,
                    ..
                }) => {
                    let tail = c.parser.finish(finish_reason == FinishReason::Stop);
                    c.enqueue_chunk(tail);
                    let oa_finish =
                        if c.next_tool_index > 0 && finish_reason == FinishReason::Stop {
                            "tool_calls"
                        } else {
                            finish_reason.as_openai_str()
                        };
                    let mut payload = json!({
                        "id": c.id,
                        "object": "chat.completion.chunk",
                        "created": c.created,
                        "model": c.model,
                        "choices": [{
                            "index": 0,
                            "delta": {},
                            "finish_reason": oa_finish,
                        }]
                    });
                    if c.include_usage {
                        payload["usage"] = json!({
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": completion_tokens,
                            "total_tokens": prompt_tokens + completion_tokens,
                        });
                    }
                    c.pending.push_back(payload.to_string());
                    c.finished = true;
                    let data = c.pending.pop_front().unwrap();
                    return Some((Ok(Event::default().data(data)), c));
                }
                Some(StreamEvent::Error(e)) => {
                    c.sent_done_marker = true;
                    let payload = json!({ "error": { "message": e, "type": "server_error" } });
                    return Some((Ok(Event::default().data(payload.to_string())), c));
                }
                None => {
                    c.sent_done_marker = true;
                    return Some((Ok(Event::default().data("[DONE]")), c));
                }
            }
        }
    });
    Sse::new(s).keep_alive(KeepAlive::default()).into_response()
}

// ---------------------------------------------------------------------------
// Anthropic /v1/messages
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct AnthropicMessageRequest {
    #[allow(dead_code)]
    model: Option<String>,
    messages: Vec<ChatMessage>,
    #[serde(default)]
    system: Option<Value>,
    max_tokens: usize,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    stop_sequences: Option<Vec<String>>,
    #[serde(default)]
    stream: bool,
}

async fn anthropic_messages(
    State(state): State<Arc<AppState>>,
    Json(req): Json<AnthropicMessageRequest>,
) -> Response {
    let mut messages = Vec::with_capacity(req.messages.len() + 1);
    if let Some(sys) = req.system {
        messages.push(ChatMessage {
            role: "system".to_string(),
            content: sys,
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        });
    }
    messages.extend(req.messages);

    let rendered = match state
        .engine
        .tokenizer()
        .apply_chat_template(&messages, true, None, None, None)
    {
        Ok(s) => s,
        Err(e) => {
            return error_response(
                StatusCode::BAD_REQUEST,
                &format!("chat_template error: {e}"),
            )
        }
    };
    let prompt_tokens = match state.engine.tokenizer().encode(&rendered, false) {
        Ok(ids) => ids,
        Err(e) => return error_response(StatusCode::BAD_REQUEST, &format!("tokenize failed: {e}")),
    };
    let prompt_len = prompt_tokens.len();

    let sampling = SamplingParams {
        temperature: req.temperature.unwrap_or(0.0),
        top_p: req.top_p.unwrap_or(1.0),
        top_k: req.top_k.unwrap_or(0),
        seed: None,
        max_tokens: req.max_tokens,
        stop: req.stop_sequences.unwrap_or_default(),
        stop_token_ids: Vec::new(),
        ignore_eos: false,
    };

    let rx = match state.engine.generate(GenerationRequest {
        prompt_tokens,
        sampling,
    }) {
        Ok(rx) => rx,
        Err(e) => return error_response(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
    };

    let id = format!("msg_{}", Uuid::new_v4().simple());
    let model = state.engine.model_id().to_string();

    if req.stream {
        return sse_anthropic_stream(rx, id, model, prompt_len);
    }

    match collect_all(rx).await {
        Ok(done) => Json(json!({
            "id": id,
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": [{
                "type": "text",
                "text": done.text,
            }],
            "stop_reason": done.finish_reason.as_anthropic_str(),
            "stop_sequence": Value::Null,
            "usage": {
                "input_tokens": done.prompt_tokens,
                "output_tokens": done.completion_tokens,
            }
        }))
        .into_response(),
        Err(msg) => error_response(StatusCode::INTERNAL_SERVER_ERROR, &msg),
    }
}

fn sse_anthropic_stream(
    rx: mpsc::UnboundedReceiver<StreamEvent>,
    id: String,
    model: String,
    prompt_tokens: usize,
) -> Response {
    struct Ctx {
        rx: mpsc::UnboundedReceiver<StreamEvent>,
        id: String,
        model: String,
        prompt_tokens: usize,
        stage: u8, // 0=send start, 1=send block_start, 2=streaming, 3=send delta, 4=send stop, 5=done
        finish_reason: FinishReason,
        completion_tokens: usize,
    }
    let ctx = Ctx {
        rx,
        id,
        model,
        prompt_tokens,
        stage: 0,
        finish_reason: FinishReason::Stop,
        completion_tokens: 0,
    };
    let s = stream::unfold(ctx, |mut c| async move {
        match c.stage {
            0 => {
                c.stage = 1;
                let data = json!({
                    "type": "message_start",
                    "message": {
                        "id": c.id,
                        "type": "message",
                        "role": "assistant",
                        "model": c.model,
                        "content": [],
                        "stop_reason": Value::Null,
                        "usage": { "input_tokens": c.prompt_tokens, "output_tokens": 0 }
                    }
                });
                Some((
                    Ok::<Event, Infallible>(Event::default().event("message_start").data(data.to_string())),
                    c,
                ))
            }
            1 => {
                c.stage = 2;
                let data = json!({
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": { "type": "text", "text": "" }
                });
                Some((
                    Ok(Event::default()
                        .event("content_block_start")
                        .data(data.to_string())),
                    c,
                ))
            }
            2 => match c.rx.recv().await {
                Some(StreamEvent::Token { text, .. }) => {
                    let data = json!({
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": { "type": "text_delta", "text": text }
                    });
                    Some((
                        Ok(Event::default()
                            .event("content_block_delta")
                            .data(data.to_string())),
                        c,
                    ))
                }
                Some(StreamEvent::Done {
                    finish_reason,
                    completion_tokens,
                    ..
                }) => {
                    c.finish_reason = finish_reason;
                    c.completion_tokens = completion_tokens;
                    c.stage = 3;
                    let data = json!({ "type": "content_block_stop", "index": 0 });
                    Some((
                        Ok(Event::default()
                            .event("content_block_stop")
                            .data(data.to_string())),
                        c,
                    ))
                }
                Some(StreamEvent::Error(e)) => {
                    c.stage = 5;
                    let data = json!({ "type": "error", "error": { "type": "api_error", "message": e } });
                    Some((
                        Ok(Event::default().event("error").data(data.to_string())),
                        c,
                    ))
                }
                None => None,
            },
            3 => {
                c.stage = 4;
                let data = json!({
                    "type": "message_delta",
                    "delta": { "stop_reason": c.finish_reason.as_anthropic_str(), "stop_sequence": Value::Null },
                    "usage": { "output_tokens": c.completion_tokens }
                });
                Some((
                    Ok(Event::default().event("message_delta").data(data.to_string())),
                    c,
                ))
            }
            4 => {
                c.stage = 5;
                let data = json!({ "type": "message_stop" });
                Some((
                    Ok(Event::default().event("message_stop").data(data.to_string())),
                    c,
                ))
            }
            _ => None,
        }
    });
    Sse::new(s).keep_alive(KeepAlive::default()).into_response()
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

struct Collected {
    text: String,
    reasoning: Option<String>,
    tool_calls: Vec<ParsedToolCall>,
    finish_reason: FinishReason,
    prompt_tokens: usize,
    completion_tokens: usize,
}

async fn collect_all(rx: mpsc::UnboundedReceiver<StreamEvent>) -> Result<Collected, String> {
    collect_all_with_parser(
        rx,
        ChatOutputParser::new(
            ThinkSplitter::new(false, None, None),
            None,
            None,
            false,
            ToolSchemas::default(),
        ),
    )
    .await
}

async fn collect_all_with_parser(
    mut rx: mpsc::UnboundedReceiver<StreamEvent>,
    mut parser: ChatOutputParser,
) -> Result<Collected, String> {
    let mut text = String::new();
    let mut reasoning = String::new();
    let mut tool_calls = Vec::new();
    while let Some(ev) = rx.recv().await {
        match ev {
            StreamEvent::Token { id, text: t } => {
                let chunk = parser.push(id, &t);
                reasoning.push_str(&chunk.reasoning);
                text.push_str(&chunk.content);
                tool_calls.extend(chunk.tool_calls);
            }
            StreamEvent::Done {
                finish_reason,
                prompt_tokens,
                completion_tokens,
                ..
            } => {
                let tail = parser.finish(finish_reason == FinishReason::Stop);
                reasoning.push_str(&tail.reasoning);
                text.push_str(&tail.content);
                tool_calls.extend(tail.tool_calls);
                let reasoning = (!reasoning.is_empty()).then_some(reasoning);
                return Ok(Collected {
                    text,
                    reasoning,
                    tool_calls,
                    finish_reason,
                    prompt_tokens,
                    completion_tokens,
                });
            }
            StreamEvent::Error(e) => return Err(e),
        }
    }
    Err("engine stream closed unexpectedly".to_string())
}

fn extract_prompt_text(val: &Value) -> Result<String, String> {
    match val {
        Value::String(s) => Ok(s.clone()),
        Value::Array(arr) => {
            if let Some(Value::String(first)) = arr.first() {
                Ok(first.clone())
            } else {
                Err("prompt array must contain a string".to_string())
            }
        }
        _ => Err("prompt must be a string".to_string()),
    }
}

fn parse_stop_list(val: Option<&Value>) -> Vec<String> {
    match val {
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|v| v.as_str().map(ToOwned::to_owned))
            .collect(),
        _ => Vec::new(),
    }
}

#[derive(Serialize)]
struct ErrorBody<'a> {
    error: ErrorDetail<'a>,
}

#[derive(Serialize)]
struct ErrorDetail<'a> {
    message: &'a str,
    #[serde(rename = "type")]
    kind: &'a str,
}

fn error_response(status: StatusCode, message: &str) -> Response {
    (
        status,
        Json(ErrorBody {
            error: ErrorDetail {
                message,
                kind: "invalid_request_error",
            },
        }),
    )
        .into_response()
}

fn unix_now() -> u64 {
    chrono::Utc::now().timestamp().max(0) as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn sse_chat_stream_emits_openai_tool_calls_and_finish_reason() {
        let tools_val = json!([{
            "type": "function",
            "function": {
                "name": "bash",
                "parameters": {
                    "type": "object",
                    "properties": { "command": { "type": "string" } }
                }
            }
        }]);
        let (schemas, enabled) = ToolSchemas::from_request_tools(Some(&tools_val));
        let parser = ChatOutputParser::new(
            ThinkSplitter::new(true, Some(100), Some(101)),
            Some(200),
            Some(201),
            enabled,
            schemas,
        );
        let (tx, rx) = mpsc::unbounded_channel();
        for ev in [
            StreamEvent::Token {
                id: 1,
                text: "Thinking".to_string(),
            },
            StreamEvent::Token {
                id: 101,
                text: String::new(),
            },
            StreamEvent::Token {
                id: 2,
                text: "Let me check.".to_string(),
            },
            StreamEvent::Token {
                id: 200,
                text: String::new(),
            },
            StreamEvent::Token {
                id: 3,
                text: "\n<function=bash>\n<parameter=command>\nls -la\n</parameter>\n</function>\n"
                    .to_string(),
            },
            StreamEvent::Token {
                id: 201,
                text: String::new(),
            },
            StreamEvent::Done {
                finish_reason: FinishReason::Stop,
                prompt_tokens: 10,
                completion_tokens: 20,
                ttft_ms: 1.0,
                total_ms: 2.0,
            },
        ] {
            tx.send(ev).unwrap();
        }
        drop(tx);

        let resp = sse_chat_stream(
            rx,
            "chatcmpl-test".to_string(),
            0,
            "naiwa".to_string(),
            true,
            parser,
        );
        let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let body = String::from_utf8(bytes.to_vec()).unwrap();
        let data_lines: Vec<&str> = body
            .lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .collect();
        assert_eq!(data_lines.last().copied(), Some("[DONE]"));

        let mut chunks = Vec::new();
        for line in &data_lines[..data_lines.len() - 1] {
            chunks.push(serde_json::from_str::<Value>(line).unwrap());
        }
        assert!(chunks.iter().any(|c| {
            c["choices"][0]["delta"]["reasoning_content"] == "Thinking"
        }));
        assert!(chunks.iter().any(|c| {
            c["choices"][0]["delta"]["content"] == "Let me check."
        }));
        let tc_chunk = chunks
            .iter()
            .find(|c| c["choices"][0]["delta"]["tool_calls"].is_array())
            .expect("expected tool_calls delta chunk");
        assert_eq!(tc_chunk["choices"][0]["delta"]["tool_calls"][0]["index"], 0);
        assert_eq!(
            tc_chunk["choices"][0]["delta"]["tool_calls"][0]["function"]["name"],
            "bash"
        );
        let args: Value = serde_json::from_str(
            tc_chunk["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(args, json!({ "command": "ls -la" }));

        let final_chunk = chunks.last().unwrap();
        assert_eq!(final_chunk["choices"][0]["finish_reason"], "tool_calls");
        assert_eq!(final_chunk["usage"]["total_tokens"], 30);
    }

    #[tokio::test]
    async fn collect_all_with_parser_captures_tool_calls() {
        let tools_val = json!([{
            "type": "function",
            "function": {
                "name": "read",
                "parameters": {
                    "type": "object",
                    "properties": { "path": { "type": "string" } }
                }
            }
        }]);
        let (schemas, enabled) = ToolSchemas::from_request_tools(Some(&tools_val));
        let parser = ChatOutputParser::new(
            ThinkSplitter::new(false, None, None),
            Some(200),
            Some(201),
            enabled,
            schemas,
        );
        let (tx, rx) = mpsc::unbounded_channel();
        tx.send(StreamEvent::Token {
            id: 200,
            text: String::new(),
        })
        .unwrap();
        tx.send(StreamEvent::Token {
            id: 1,
            text: "\n<function=read>\n<parameter=path>\nCargo.toml\n</parameter>\n</function>\n"
                .to_string(),
        })
        .unwrap();
        tx.send(StreamEvent::Token {
            id: 201,
            text: String::new(),
        })
        .unwrap();
        tx.send(StreamEvent::Done {
            finish_reason: FinishReason::Stop,
            prompt_tokens: 5,
            completion_tokens: 8,
            ttft_ms: 1.0,
            total_ms: 2.0,
        })
        .unwrap();
        drop(tx);

        let collected = collect_all_with_parser(rx, parser).await.unwrap();
        assert!(collected.text.is_empty());
        assert_eq!(collected.tool_calls.len(), 1);
        assert_eq!(collected.tool_calls[0].name, "read");
        assert_eq!(collected.tool_calls[0].arguments, "{\"path\":\"Cargo.toml\"}");
    }
}
