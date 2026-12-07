//! GGUF BPE tokenizer construction, incremental UTF-8 streaming decoder, and Jinja2 chat templates.

use std::collections::HashSet;
use std::path::Path;

use anyhow::{bail, Context, Result};
use candle_core::quantized::gguf_file::Value;
use minijinja::{Environment, Value as JinjaValue};
use naiwa_quant::GgufArchive;
use serde::{Deserialize, Serialize};
use tokenizers::{
    decoders::byte_level::ByteLevel as ByteLevelDecoder,
    models::bpe::{BpeBuilder, Vocab},
    normalizers::NFC,
    pre_tokenizers::{
        byte_level::ByteLevel as ByteLevelPre,
        sequence::Sequence,
        split::{Split, SplitPattern},
        PreTokenizerWrapper,
    },
    processors::byte_level::ByteLevel as ByteLevelPost,
    AddedToken, ModelWrapper, SplitDelimiterBehavior, Tokenizer,
};

const GPT2_REGEX: &str =
    "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)";
const LLAMA3_REGEX: &str = "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
const QWEN2_REGEX: &str = "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
const QWEN35_REGEX: &str = "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

/// One chat message passed to `apply_chat_template`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: serde_json::Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
}

/// Tokenizer + stop-token set + Jinja2 chat template loaded directly from a GGUF archive.
pub struct GgufTokenizer {
    tokenizer: Tokenizer,
    bos_token_id: Option<u32>,
    eos_token_id: u32,
    add_bos_token: bool,
    stop_token_ids: HashSet<u32>,
    chat_template: Option<String>,
}

impl GgufTokenizer {
    /// Build tokenizer directly from GGUF metadata (or override with an external `tokenizer.json`
    /// and/or explicit Jinja chat template).
    pub fn from_gguf(
        archive: &GgufArchive,
        external_tokenizer: Option<&Path>,
        chat_template_override: Option<&Path>,
    ) -> Result<Self> {
        let tokenizer = if let Some(path) = external_tokenizer {
            Tokenizer::from_file(path)
                .map_err(|e| anyhow::anyhow!("failed to load tokenizer {}: {e}", path.display()))?
        } else {
            build_bpe_from_gguf(archive)?
        };

        let eos_token_id = meta_u32(archive, "tokenizer.ggml.eos_token_id")
            .context("GGUF missing `tokenizer.ggml.eos_token_id`")?;
        let bos_token_id = meta_u32(archive, "tokenizer.ggml.bos_token_id");
        let add_bos_token = match archive.metadata_value("tokenizer.ggml.add_bos_token") {
            Some(Value::Bool(b)) => *b,
            _ => false,
        };

        let mut stop_token_ids = HashSet::new();
        stop_token_ids.insert(eos_token_id);
        // Also add common Qwen EOS / turn-end special tokens if present in vocabulary
        for tok in ["<|im_end|>", "<|endoftext|>", "<|eot_id|>"] {
            if let Some(id) = tokenizer.token_to_id(tok) {
                stop_token_ids.insert(id);
            }
        }

        let chat_template = if let Some(path) = chat_template_override {
            let raw = std::fs::read_to_string(path)
                .with_context(|| format!("failed to read chat template {}", path.display()))?;
            // Accept either raw .jinja or tokenizer_config.json with `chat_template` field
            if path.extension().and_then(|s| s.to_str()) == Some("json") {
                let v: serde_json::Value = serde_json::from_str(&raw)?;
                v.get("chat_template")
                    .and_then(|c| c.as_str())
                    .map(ToOwned::to_owned)
            } else {
                Some(raw)
            }
        } else {
            match archive.metadata_value("tokenizer.chat_template") {
                Some(Value::String(s)) if !s.is_empty() => Some(s.clone()),
                _ => None,
            }
        };

        tracing::info!(
            vocab_size = tokenizer.get_vocab_size(true),
            eos_token_id,
            stop_tokens = stop_token_ids.len(),
            has_chat_template = chat_template.is_some(),
            "Initialized GGUF tokenizer"
        );

        Ok(Self {
            tokenizer,
            bos_token_id,
            eos_token_id,
            add_bos_token,
            stop_token_ids,
            chat_template,
        })
    }

    pub fn eos_token_id(&self) -> u32 {
        self.eos_token_id
    }

    pub fn bos_token_id(&self) -> Option<u32> {
        self.bos_token_id
    }

    pub fn is_stop_token(&self, id: u32) -> bool {
        self.stop_token_ids.contains(&id)
    }

    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.tokenizer.token_to_id(token)
    }

    pub fn think_end_token_id(&self) -> Option<u32> {
        self.token_to_id("</think>")
    }

    pub fn think_start_token_id(&self) -> Option<u32> {
        self.token_to_id("<think>")
    }

    pub fn tool_call_start_token_id(&self) -> Option<u32> {
        self.token_to_id("<tool_call>")
    }

    pub fn tool_call_end_token_id(&self) -> Option<u32> {
        self.token_to_id("</tool_call>")
    }

    /// Encode text to token IDs (`add_special_tokens` controls BOS prepending when configured).
    pub fn encode(&self, text: &str, add_bos_if_configured: bool) -> Result<Vec<u32>> {
        let enc = self
            .tokenizer
            .encode(text, false)
            .map_err(anyhow::Error::msg)?;
        let mut ids = enc.get_ids().to_vec();
        if add_bos_if_configured && self.add_bos_token {
            if let Some(bos) = self.bos_token_id {
                if ids.first().copied() != Some(bos) {
                    ids.insert(0, bos);
                }
            }
        }
        Ok(ids)
    }

    /// Decode a full sequence of token IDs to UTF-8 text.
    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String> {
        self.tokenizer
            .decode(ids, skip_special_tokens)
            .map_err(anyhow::Error::msg)
    }

    /// Render chat messages using the GGUF's Jinja2 `chat_template` (or ChatML fallback).
    pub fn apply_chat_template(
        &self,
        messages: &[ChatMessage],
        add_generation_prompt: bool,
        enable_thinking: Option<bool>,
        reasoning_effort: Option<&str>,
        tools: Option<&serde_json::Value>,
    ) -> Result<String> {
        let Some(template_src) = self.chat_template.as_deref() else {
            return Ok(render_chatml_fallback(messages, add_generation_prompt));
        };
        let bos_token = self
            .bos_token_id
            .and_then(|id| self.tokenizer.id_to_token(id));
        let eos_token = self.tokenizer.id_to_token(self.eos_token_id);
        render_jinja_chat_template(
            template_src,
            messages,
            add_generation_prompt,
            enable_thinking,
            reasoning_effort,
            tools,
            bos_token.as_deref(),
            eos_token.as_deref(),
        )
    }
}

/// Incremental UTF-8 safe streaming token decoder (prevents emitting `\u{FFFD}` across split multi-byte UTF-8).
#[derive(Default)]
pub struct StreamDecoder {
    tokens: Vec<u32>,
    emitted_bytes: usize,
}

impl StreamDecoder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Push a newly generated token and return any complete UTF-8 delta text ready to stream.
    pub fn push(&mut self, tokenizer: &GgufTokenizer, token_id: u32) -> Result<String> {
        self.tokens.push(token_id);
        let full = tokenizer.decode(&self.tokens, true)?;
        if full.len() <= self.emitted_bytes {
            return Ok(String::new());
        }
        let tail = &full[self.emitted_bytes..];
        // Hold back trailing replacement char (incomplete multi-byte UTF-8 sequence)
        if tail.ends_with('\u{FFFD}') {
            let safe_len = tail.trim_end_matches('\u{FFFD}').len();
            if safe_len == 0 {
                return Ok(String::new());
            }
            let out = tail[..safe_len].to_string();
            self.emitted_bytes += safe_len;
            return Ok(out);
        }
        let out = tail.to_string();
        self.emitted_bytes = full.len();
        Ok(out)
    }

    /// Flush any remaining buffered bytes at end of generation.
    pub fn flush(&mut self, tokenizer: &GgufTokenizer) -> Result<String> {
        let full = tokenizer.decode(&self.tokens, true)?;
        if full.len() <= self.emitted_bytes {
            return Ok(String::new());
        }
        let out = full[self.emitted_bytes..].to_string();
        self.emitted_bytes = full.len();
        Ok(out)
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn render_jinja_chat_template(
    template_src: &str,
    messages: &[ChatMessage],
    add_generation_prompt: bool,
    enable_thinking: Option<bool>,
    reasoning_effort: Option<&str>,
    tools: Option<&serde_json::Value>,
    bos_token: Option<&str>,
    eos_token: Option<&str>,
) -> Result<String> {
    let cleaned = strip_generation_tags(template_src);
    let mut env = Environment::new();
    env.set_unknown_method_callback(minijinja_unknown_method);
    env.add_function(
        "raise_exception",
        |msg: String| -> Result<String, minijinja::Error> {
            Err(minijinja::Error::new(
                minijinja::ErrorKind::InvalidOperation,
                msg,
            ))
        },
    );
    env.add_filter("tojson", |val: JinjaValue| -> Result<String, minijinja::Error> {
        serde_json::to_string(&val).map_err(|e| {
            minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, e.to_string())
        })
    });
    env.add_template("chat", &cleaned)
        .context("failed to compile GGUF chat_template")?;
    let tmpl = env.get_template("chat")?;

    let normalized_messages = normalize_tool_call_arguments(messages);
    let mut ctx = serde_json::Map::new();
    ctx.insert(
        "messages".to_string(),
        serde_json::to_value(&normalized_messages)?,
    );
    ctx.insert(
        "add_generation_prompt".to_string(),
        serde_json::Value::Bool(add_generation_prompt),
    );
    if let Some(et) = enable_thinking {
        ctx.insert("enable_thinking".to_string(), serde_json::Value::Bool(et));
    }
    if let Some(effort) = reasoning_effort {
        // Qwen4 templates accept ('xhigh', 'high', 'low', 'off'); normalize legacy "none" -> "off".
        let normalized = if effort == "none" && cleaned.contains("'xhigh'") {
            "off"
        } else {
            effort
        };
        ctx.insert(
            "reasoning_effort".to_string(),
            serde_json::Value::String(normalized.to_string()),
        );
    }
    if let Some(t) = tools {
        ctx.insert("tools".to_string(), t.clone());
    }
    if let Some(tok) = bos_token {
        ctx.insert("bos_token".to_string(), serde_json::Value::String(tok.to_string()));
    }
    if let Some(tok) = eos_token {
        ctx.insert("eos_token".to_string(), serde_json::Value::String(tok.to_string()));
    }

    let rendered = tmpl
        .render(JinjaValue::from_serialize(&serde_json::Value::Object(ctx)))
        .context("failed to render chat_template")?;
    Ok(rendered)
}

/// OpenAI clients serialize `tool_calls[].function.arguments` as a JSON string, while Qwen4/HF
/// Jinja chat templates require a mapping/dict (`arguments is mapping`). Parse JSON-object strings
/// into maps before passing messages to the template.
fn normalize_tool_call_arguments(messages: &[ChatMessage]) -> Vec<ChatMessage> {
    messages
        .iter()
        .map(|msg| {
            let Some(serde_json::Value::Array(calls)) = &msg.tool_calls else {
                return msg.clone();
            };
            let normalized_calls = calls
                .iter()
                .map(|call| {
                    let mut call = call.clone();
                    let target = if call.get("function").is_some_and(|f| f.is_object()) {
                        call.get_mut("function")
                    } else if call.is_object() {
                        Some(&mut call)
                    } else {
                        None
                    };
                    if let Some(serde_json::Value::Object(obj)) = target {
                        if let Some(serde_json::Value::String(raw_args)) = obj.get("arguments") {
                            let trimmed = raw_args.trim();
                            if trimmed.is_empty() {
                                obj.insert(
                                    "arguments".to_string(),
                                    serde_json::Value::Object(serde_json::Map::new()),
                                );
                            } else if let Ok(serde_json::Value::Object(parsed)) =
                                serde_json::from_str::<serde_json::Value>(trimmed)
                            {
                                obj.insert(
                                    "arguments".to_string(),
                                    serde_json::Value::Object(parsed),
                                );
                            }
                        }
                    }
                    call
                })
                .collect();
            let mut out = msg.clone();
            out.tool_calls = Some(serde_json::Value::Array(normalized_calls));
            out
        })
        .collect()
}

/// Strip HuggingFace-specific `{% generation %}` / `{% endgeneration %}` loss-mask markers,
/// which standard Jinja2 / minijinja does not define as built-in block tags.
fn strip_generation_tags(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let mut rest = src;
    while let Some(start) = rest.find("{%") {
        let Some(end_rel) = rest[start..].find("%}") else {
            break;
        };
        let tag_end = start + end_rel + 2;
        let inner = rest[start + 2..start + end_rel]
            .trim_matches(|c: char| c.is_whitespace() || c == '-');
        if inner == "generation" || inner == "endgeneration" {
            let prefix = &rest[..start];
            let trim_left = rest[start + 2..].starts_with('-');
            let trim_right = rest[..start + end_rel].ends_with('-');
            out.push_str(if trim_left { prefix.trim_end() } else { prefix });
            rest = &rest[tag_end..];
            if trim_right {
                rest = rest.trim_start();
            }
        } else {
            out.push_str(&rest[..tag_end]);
            rest = &rest[tag_end..];
        }
    }
    out.push_str(rest);
    out
}

fn minijinja_unknown_method(
    _state: &minijinja::State<'_, '_>,
    value: &JinjaValue,
    method: &str,
    args: &[JinjaValue],
) -> std::result::Result<JinjaValue, minijinja::Error> {
    if value.kind() == minijinja::value::ValueKind::Map {
        match method {
            "get" => {
                let Some(key) = args.first() else {
                    return Err(minijinja::Error::new(
                        minijinja::ErrorKind::MissingArgument,
                        "dict.get() requires a key",
                    ));
                };
                let default = args.get(1).cloned().unwrap_or(JinjaValue::from(()));
                return match value.get_item(key) {
                    Ok(v) if !v.is_undefined() => Ok(v),
                    _ => Ok(default),
                };
            }
            "keys" => {
                let keys: Vec<JinjaValue> = value
                    .try_iter()
                    .map_err(|_| minijinja::Error::from(minijinja::ErrorKind::UnknownMethod))?
                    .collect();
                return Ok(JinjaValue::from(keys));
            }
            "values" => {
                let vals: Vec<JinjaValue> = value
                    .try_iter()
                    .map_err(|_| minijinja::Error::from(minijinja::ErrorKind::UnknownMethod))?
                    .filter_map(|k| value.get_item(&k).ok())
                    .collect();
                return Ok(JinjaValue::from(vals));
            }
            "items" => {
                let pairs: Vec<JinjaValue> = value
                    .try_iter()
                    .map_err(|_| minijinja::Error::from(minijinja::ErrorKind::UnknownMethod))?
                    .filter_map(|k| value.get_item(&k).ok().map(|v| JinjaValue::from(vec![k, v])))
                    .collect();
                return Ok(JinjaValue::from(pairs));
            }
            _ => {}
        }
    }
    if let Some(s) = value.as_str() {
        match method {
            "strip" => {
                let chars = args.first().and_then(|a| a.as_str());
                let res = match chars {
                    Some(c) => s.trim_matches(|ch| c.contains(ch)),
                    None => s.trim(),
                };
                return Ok(JinjaValue::from(res));
            }
            "lstrip" => {
                let chars = args.first().and_then(|a| a.as_str());
                let res = match chars {
                    Some(c) => s.trim_start_matches(|ch| c.contains(ch)),
                    None => s.trim_start(),
                };
                return Ok(JinjaValue::from(res));
            }
            "rstrip" => {
                let chars = args.first().and_then(|a| a.as_str());
                let res = match chars {
                    Some(c) => s.trim_end_matches(|ch| c.contains(ch)),
                    None => s.trim_end(),
                };
                return Ok(JinjaValue::from(res));
            }
            "startswith" => {
                if let Some(p) = args.first().and_then(|a| a.as_str()) {
                    return Ok(JinjaValue::from(s.starts_with(p)));
                }
            }
            "endswith" => {
                if let Some(p) = args.first().and_then(|a| a.as_str()) {
                    return Ok(JinjaValue::from(s.ends_with(p)));
                }
            }
            "split" => {
                let sep = args.first().and_then(|a| a.as_str());
                let parts: Vec<String> = match sep {
                    Some(sp) => s.split(sp).map(ToOwned::to_owned).collect(),
                    None => s.split_whitespace().map(ToOwned::to_owned).collect(),
                };
                return Ok(JinjaValue::from(parts));
            }
            "replace" => {
                if let (Some(old), Some(new)) = (
                    args.first().and_then(|a| a.as_str()),
                    args.get(1).and_then(|a| a.as_str()),
                ) {
                    return Ok(JinjaValue::from(s.replace(old, new)));
                }
            }
            "lower" => return Ok(JinjaValue::from(s.to_lowercase())),
            "upper" => return Ok(JinjaValue::from(s.to_uppercase())),
            _ => {}
        }
    }
    Err(minijinja::Error::from(minijinja::ErrorKind::UnknownMethod))
}

fn render_chatml_fallback(messages: &[ChatMessage], add_generation_prompt: bool) -> String {
    let mut out = String::new();
    for m in messages {
        out.push_str("<|im_start|>");
        out.push_str(&m.role);
        out.push('\n');
        match &m.content {
            serde_json::Value::String(s) => out.push_str(s),
            serde_json::Value::Array(arr) => {
                for item in arr {
                    if let Some(t) = item.get("text").and_then(|v| v.as_str()) {
                        out.push_str(t);
                    }
                }
            }
            _ => {}
        }
        out.push_str("<|im_end|>\n");
    }
    if add_generation_prompt {
        out.push_str("<|im_start|>assistant\n");
    }
    out
}

fn build_bpe_from_gguf(archive: &GgufArchive) -> Result<Tokenizer> {
    let model = match archive.metadata_value("tokenizer.ggml.model") {
        Some(Value::String(s)) => s.as_str(),
        _ => bail!("GGUF missing `tokenizer.ggml.model`"),
    };
    if model != "gpt2" {
        bail!("unsupported GGUF tokenizer model `{model}` (expected `gpt2` BPE)");
    }

    let tokens: Vec<String> = match archive.metadata_value("tokenizer.ggml.tokens") {
        Some(Value::Array(arr)) => arr
            .iter()
            .map(|v| match v {
                Value::String(s) => Ok(s.clone()),
                _ => bail!("non-string entry in `tokenizer.ggml.tokens`"),
            })
            .collect::<Result<_>>()?,
        _ => bail!("GGUF missing `tokenizer.ggml.tokens`"),
    };
    let merges: Vec<(String, String)> = match archive.metadata_value("tokenizer.ggml.merges") {
        Some(Value::Array(arr)) => arr
            .iter()
            .map(|v| match v {
                Value::String(s) => {
                    let (a, b) = s
                        .split_once(' ')
                        .with_context(|| format!("invalid BPE merge `{s}`"))?;
                    Ok((a.to_string(), b.to_string()))
                }
                _ => bail!("non-string entry in `tokenizer.ggml.merges`"),
            })
            .collect::<Result<_>>()?,
        _ => bail!("GGUF missing `tokenizer.ggml.merges`"),
    };
    let pre = match archive.metadata_value("tokenizer.ggml.pre") {
        Some(Value::String(s)) => s.as_str(),
        _ => bail!("GGUF missing `tokenizer.ggml.pre`"),
    };
    let (regex, ignore_merges, use_nfc) = match pre {
        "qwen35" | "qwen4" => (QWEN35_REGEX, false, true),
        "qwen2" | "deepseek-r1-qwen" | "hunyuan" => (QWEN2_REGEX, false, false),
        "llama3" | "llama-v3" | "llama-bpe" => (LLAMA3_REGEX, true, false),
        "gpt-2" | "phi-2" => (GPT2_REGEX, false, false),
        other => bail!("unsupported GGUF BPE pre-tokenizer `{other}`"),
    };

    let vocab: Vocab = tokens
        .iter()
        .enumerate()
        .map(|(i, t)| (t.clone(), i as u32))
        .collect();
    let mut builder = BpeBuilder::new()
        .vocab_and_merges(vocab, merges)
        .ignore_merges(ignore_merges);
    if let Some(unk_id) = meta_u32(archive, "tokenizer.ggml.unknown_token_id") {
        if let Some(unk) = tokens.get(unk_id as usize) {
            builder = builder.unk_token(unk.clone());
        }
    }
    let bpe = builder.build().map_err(anyhow::Error::msg)?;
    let mut tok = Tokenizer::new(ModelWrapper::BPE(bpe));
    if use_nfc {
        let _ = tok.with_normalizer(Some(NFC));
    }
    let split = Split::new(
        SplitPattern::Regex(regex.to_string()),
        SplitDelimiterBehavior::Isolated,
        false,
    )
    .map_err(anyhow::Error::msg)?;
    tok.with_pre_tokenizer(Some(Sequence::new(vec![
        PreTokenizerWrapper::Split(split),
        PreTokenizerWrapper::ByteLevel(ByteLevelPre::new(false, false, false)),
    ])));
    tok.with_decoder(Some(ByteLevelDecoder::new(false, false, false)));
    tok.with_post_processor(Some(ByteLevelPost::new(false, false, false)));

    let mut specials = Vec::new();
    if let Some(Value::Array(types)) = archive.metadata_value("tokenizer.ggml.token_type") {
        if types.len() == tokens.len() {
            for (i, ty) in types.iter().enumerate() {
                let t = ty.to_i32().unwrap_or(1);
                if t != 1 && t != 6 {
                    specials.push(AddedToken::from(tokens[i].clone(), true));
                }
            }
        }
    }
    for key in [
        "tokenizer.ggml.bos_token_id",
        "tokenizer.ggml.eos_token_id",
        "tokenizer.ggml.unknown_token_id",
    ] {
        if let Some(id) = meta_u32(archive, key) {
            if let Some(s) = tokens.get(id as usize) {
                specials.push(AddedToken::from(s.clone(), true));
            }
        }
    }
    if !specials.is_empty() {
        let _ = tok.add_special_tokens(specials);
    }
    Ok(tok)
}

fn meta_u32(archive: &GgufArchive, key: &str) -> Option<u32> {
    match archive.metadata_value(key)? {
        Value::U8(v) => Some(u32::from(*v)),
        Value::U16(v) => Some(u32::from(*v)),
        Value::U32(v) => Some(*v),
        Value::U64(v) => u32::try_from(*v).ok(),
        Value::I32(v) if *v >= 0 => Some(*v as u32),
        Value::I64(v) if *v >= 0 => u32::try_from(*v).ok(),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen4_chat_template_renders_efforts_and_strips_generation_tags() {
        let tmpl_path = Path::new("/home/yazhou/code/strata/terminal/tests/data/qwen4/chat_template.jinja");
        let Ok(tmpl) = std::fs::read_to_string(tmpl_path) else {
            return;
        };
        let msgs = vec![ChatMessage {
            role: "user".into(),
            content: serde_json::Value::String("Hello!".into()),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        }];
        let rendered_off = render_jinja_chat_template(
            &tmpl,
            &msgs,
            true,
            Some(false),
            Some("none"),
            None,
            None,
            Some("<|im_end|>"),
        )
        .unwrap();
        assert_eq!(
            rendered_off,
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n\
             <|im_start|>user\nHello!<|im_end|>\n\
             <|im_start|>assistant\n<think></think>"
        );

        let rendered_high = render_jinja_chat_template(
            &tmpl,
            &msgs,
            true,
            None,
            Some("low"),
            None,
            None,
            Some("<|im_end|>"),
        )
        .unwrap();
        assert_eq!(
            rendered_high,
            "<|im_start|>system\nReasoning effort is set to low.<|im_end|>\n\
             <|im_start|>user\nHello!<|im_end|>\n\
             <|im_start|>assistant\n<think>"
        );
    }

    #[test]
    fn qwen4_chat_template_normalizes_openai_tool_call_arguments() {
        let tmpl_path =
            Path::new("/home/yazhou/code/strata/terminal/tests/data/qwen4/chat_template.jinja");
        let Ok(tmpl) = std::fs::read_to_string(tmpl_path) else {
            return;
        };
        let tools = serde_json::json!([{
            "type": "function",
            "function": {
                "name": "bash",
                "description": "Run shell command",
                "parameters": {
                    "type": "object",
                    "properties": { "command": { "type": "string" } },
                    "required": ["command"]
                }
            }
        }]);
        let msgs = vec![
            ChatMessage {
                role: "user".into(),
                content: serde_json::Value::String("list files".into()),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            },
            ChatMessage {
                role: "assistant".into(),
                content: serde_json::Value::Null,
                tool_calls: Some(serde_json::json!([{
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "bash",
                        "arguments": "{\"command\":\"ls -la\"}"
                    }
                }])),
                tool_call_id: None,
                reasoning_content: Some("Need to list files.".into()),
            },
            ChatMessage {
                role: "tool".into(),
                content: serde_json::Value::String("Cargo.toml".into()),
                tool_calls: None,
                tool_call_id: Some("call_1".into()),
                reasoning_content: None,
            },
        ];
        let rendered = render_jinja_chat_template(
            &tmpl,
            &msgs,
            true,
            Some(false),
            Some("none"),
            Some(&tools),
            None,
            Some("<|im_end|>"),
        )
        .unwrap();
        assert!(rendered.contains("<tool_call>\n<function=bash>\n<parameter=command>\nls -la\n</parameter>\n</function>\n</tool_call>"));
        assert!(rendered.contains("<|im_start|>tool\nCargo.toml\n<|im_end|>"));
    }
}
