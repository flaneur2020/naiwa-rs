//! Qwen `<tool_call>` / `<function=...>` stream & non-stream parser for OpenAI Chat Completions.

use std::collections::HashMap;

use serde_json::{Map, Value};
use uuid::Uuid;

const TOOL_CALL_OPEN: &str = "<tool_call>";
const TOOL_CALL_CLOSE: &str = "</tool_call>";
const FUNCTION_OPEN_PREFIX: &str = "<function=";
const FUNCTION_CLOSE: &str = "</function>";
const PARAMETER_OPEN_PREFIX: &str = "<parameter=";
const PARAMETER_CLOSE: &str = "</parameter>";

/// Parsed OpenAI function tool call emitted by the model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

/// Per-tool, per-parameter JSON schema type lookup extracted from `ChatCompletionRequest.tools`.
#[derive(Debug, Clone, Default)]
pub struct ToolSchemas {
    params: HashMap<String, HashMap<String, String>>,
}

impl ToolSchemas {
    pub fn from_request_tools(tools: Option<&Value>) -> (Self, bool) {
        let Some(Value::Array(list)) = tools else {
            return (Self::default(), false);
        };
        if list.is_empty() {
            return (Self::default(), false);
        }
        let mut params = HashMap::new();
        for tool in list {
            let func = tool.get("function").unwrap_or(tool);
            let Some(name) = func.get("name").and_then(Value::as_str) else {
                continue;
            };
            let mut prop_types = HashMap::new();
            if let Some(props) = func
                .get("parameters")
                .and_then(|p| p.get("properties"))
                .and_then(Value::as_object)
            {
                for (prop_name, prop_schema) in props {
                    if let Some(ty) = prop_schema.get("type").and_then(Value::as_str) {
                        prop_types.insert(prop_name.clone(), ty.to_string());
                    }
                }
            }
            params.insert(name.to_string(), prop_types);
        }
        (Self { params }, true)
    }

    fn param_type(&self, fn_name: &str, param_name: &str) -> Option<&str> {
        self.params
            .get(fn_name)
            .and_then(|m| m.get(param_name))
            .map(String::as_str)
    }
}

/// Splits `<think>...</think>` reasoning spans from assistant content by token ID or tag text.
pub struct ThinkSplitter {
    in_thinking: bool,
    think_start_id: Option<u32>,
    think_end_id: Option<u32>,
}

impl ThinkSplitter {
    pub fn new(in_thinking: bool, think_start_id: Option<u32>, think_end_id: Option<u32>) -> Self {
        Self {
            in_thinking,
            think_start_id,
            think_end_id,
        }
    }

    pub fn push(&mut self, token_id: u32, text: &str) -> (String, String) {
        if self.think_start_id == Some(token_id) {
            self.in_thinking = true;
            return (String::new(), String::new());
        }
        if self.think_end_id == Some(token_id) {
            self.in_thinking = false;
            return (String::new(), String::new());
        }
        if self.in_thinking {
            if let Some((before, after)) = text.split_once("</think>") {
                self.in_thinking = false;
                return (before.to_string(), after.to_string());
            }
            return (text.to_string(), String::new());
        }
        if let Some((before, after)) = text.split_once("<think>") {
            self.in_thinking = true;
            if let Some((r, c)) = after.split_once("</think>") {
                self.in_thinking = false;
                return (r.to_string(), format!("{before}{c}"));
            }
            return (after.to_string(), before.to_string());
        }
        (String::new(), text.to_string())
    }
}

/// Combined streaming parser: separates `<think>...</think>` into `reasoning_content` and parses
/// Qwen `<tool_call>` / `<function=...>` spans in non-thinking output into OpenAI `tool_calls`.
pub struct ChatOutputParser {
    think: ThinkSplitter,
    tool_call_start_id: Option<u32>,
    tool_call_end_id: Option<u32>,
    tools_enabled: bool,
    schemas: ToolSchemas,
    state: ToolParseState,
}

enum ToolParseState {
    Normal { buf: String },
    InToolCall { buf: String, bare_function: bool },
}

#[derive(Debug, Default)]
pub struct ParsedChunk {
    pub reasoning: String,
    pub content: String,
    pub tool_calls: Vec<ParsedToolCall>,
}

impl ParsedChunk {
    pub fn is_empty(&self) -> bool {
        self.reasoning.is_empty() && self.content.is_empty() && self.tool_calls.is_empty()
    }
}

impl ChatOutputParser {
    pub fn new(
        think: ThinkSplitter,
        tool_call_start_id: Option<u32>,
        tool_call_end_id: Option<u32>,
        tools_enabled: bool,
        schemas: ToolSchemas,
    ) -> Self {
        Self {
            think,
            tool_call_start_id,
            tool_call_end_id,
            tools_enabled,
            schemas,
            state: ToolParseState::Normal { buf: String::new() },
        }
    }

    pub fn push(&mut self, token_id: u32, text: &str) -> ParsedChunk {
        let mut out = ParsedChunk::default();
        let (reasoning, content) = self.think.push(token_id, text);
        out.reasoning = reasoning;

        if self.think.in_thinking {
            return out;
        }

        if !self.tools_enabled {
            out.content = content;
            return out;
        }

        if self.tool_call_start_id == Some(token_id) && !content.contains(TOOL_CALL_OPEN) {
            self.feed_tool_text(TOOL_CALL_OPEN, &mut out);
        }
        if !content.is_empty() {
            self.feed_tool_text(&content, &mut out);
        }
        if self.tool_call_end_id == Some(token_id) && !content.contains(TOOL_CALL_CLOSE) {
            self.feed_tool_text(TOOL_CALL_CLOSE, &mut out);
        }

        out
    }

    pub fn finish(&mut self, graceful_stop: bool) -> ParsedChunk {
        let mut out = ParsedChunk::default();
        if !self.tools_enabled {
            return out;
        }
        let state = std::mem::replace(
            &mut self.state,
            ToolParseState::Normal { buf: String::new() },
        );
        match state {
            ToolParseState::Normal { buf } => {
                out.content = buf;
            }
            ToolParseState::InToolCall { buf, bare_function } => {
                if graceful_stop && buf.contains(FUNCTION_CLOSE) {
                    let parsed = parse_tool_call_inner(&buf, &self.schemas);
                    if !parsed.is_empty() {
                        out.tool_calls = parsed;
                        return out;
                    }
                }
                if bare_function {
                    out.content = buf;
                } else {
                    out.content = format!("{TOOL_CALL_OPEN}{buf}");
                }
            }
        }
        out
    }

    fn feed_tool_text(&mut self, input: &str, out: &mut ParsedChunk) {
        match &mut self.state {
            ToolParseState::Normal { buf } => buf.push_str(input),
            ToolParseState::InToolCall { buf, .. } => buf.push_str(input),
        }

        loop {
            match &mut self.state {
                ToolParseState::Normal { buf } => {
                    let next_tc = buf.find(TOOL_CALL_OPEN);
                    let next_fn = buf.find(FUNCTION_OPEN_PREFIX);
                    match (next_tc, next_fn) {
                        (Some(tc_idx), Some(fn_idx)) if tc_idx <= fn_idx => {
                            out.content.push_str(&buf[..tc_idx]);
                            let rest = buf[tc_idx + TOOL_CALL_OPEN.len()..].to_string();
                            self.state = ToolParseState::InToolCall {
                                buf: rest,
                                bare_function: false,
                            };
                        }
                        (Some(tc_idx), None) => {
                            out.content.push_str(&buf[..tc_idx]);
                            let rest = buf[tc_idx + TOOL_CALL_OPEN.len()..].to_string();
                            self.state = ToolParseState::InToolCall {
                                buf: rest,
                                bare_function: false,
                            };
                        }
                        (_, Some(fn_idx)) => {
                            out.content.push_str(&buf[..fn_idx]);
                            let rest = buf[fn_idx..].to_string();
                            self.state = ToolParseState::InToolCall {
                                buf: rest,
                                bare_function: true,
                            };
                        }
                        (None, None) => {
                            let hold = partial_tag_suffix_len(buf);
                            let flush_len = buf.len() - hold;
                            if flush_len > 0 {
                                out.content.push_str(&buf[..flush_len]);
                                buf.drain(..flush_len);
                            }
                            break;
                        }
                    }
                }
                ToolParseState::InToolCall { buf, bare_function } => {
                    if *bare_function {
                        if let Some(end_idx) = buf.find(FUNCTION_CLOSE) {
                            let block_end = end_idx + FUNCTION_CLOSE.len();
                            let inner = &buf[..block_end];
                            let parsed = parse_tool_call_inner(inner, &self.schemas);
                            if parsed.is_empty() {
                                out.content.push_str(inner);
                            } else {
                                out.tool_calls.extend(parsed);
                            }
                            let rest = buf[block_end..].to_string();
                            self.state = ToolParseState::Normal { buf: rest };
                        } else {
                            break;
                        }
                    } else if let Some(end_idx) = buf.find(TOOL_CALL_CLOSE) {
                        let inner = &buf[..end_idx];
                        let parsed = parse_tool_call_inner(inner, &self.schemas);
                        if parsed.is_empty() {
                            out.content.push_str(TOOL_CALL_OPEN);
                            out.content.push_str(inner);
                            out.content.push_str(TOOL_CALL_CLOSE);
                        } else {
                            out.tool_calls.extend(parsed);
                        }
                        let rest = buf[end_idx + TOOL_CALL_CLOSE.len()..].to_string();
                        self.state = ToolParseState::Normal { buf: rest };
                    } else {
                        break;
                    }
                }
            }
        }
    }
}

/// Returns byte length of the longest trailing suffix of `s` that is a strict prefix of
/// `<tool_call>` or `<function=`.
fn partial_tag_suffix_len(s: &str) -> usize {
    let max_prefix = TOOL_CALL_OPEN.len().max(FUNCTION_OPEN_PREFIX.len()) - 1;
    let mut start = s.len().saturating_sub(max_prefix);
    while start < s.len() && !s.is_char_boundary(start) {
        start += 1;
    }
    let tail = &s[start..];
    for (rel, _) in tail.match_indices('<') {
        let cand = &tail[rel..];
        if TOOL_CALL_OPEN.starts_with(cand) || FUNCTION_OPEN_PREFIX.starts_with(cand) {
            return cand.len();
        }
    }
    0
}

/// Parse one `<tool_call>...</tool_call>` body (either `<function=...>` XML or Qwen JSON).
fn parse_tool_call_inner(inner: &str, schemas: &ToolSchemas) -> Vec<ParsedToolCall> {
    if inner.contains(FUNCTION_OPEN_PREFIX) {
        let calls = parse_qwen_xml_functions(inner, schemas);
        if !calls.is_empty() {
            return calls;
        }
    }
    if let Some(call) = parse_qwen_json_tool_call(inner) {
        return vec![call];
    }
    Vec::new()
}

fn parse_qwen_xml_functions(inner: &str, schemas: &ToolSchemas) -> Vec<ParsedToolCall> {
    let mut out = Vec::new();
    let mut rest = inner;
    while let Some(fn_start) = rest.find(FUNCTION_OPEN_PREFIX) {
        let after_prefix = &rest[fn_start + FUNCTION_OPEN_PREFIX.len()..];
        let Some(name_end) = after_prefix.find('>') else {
            break;
        };
        let fn_name = after_prefix[..name_end].trim();
        let body_and_after = &after_prefix[name_end + 1..];

        let Some(fn_close_idx) = find_closing_function_tag(body_and_after) else {
            break;
        };
        let fn_body = &body_and_after[..fn_close_idx];
        if !fn_name.is_empty() {
            let args = parse_xml_parameters(fn_body, fn_name, schemas);
            let arguments = serde_json::to_string(&Value::Object(args))
                .unwrap_or_else(|_| "{}".to_string());
            out.push(ParsedToolCall {
                id: next_tool_call_id(),
                name: fn_name.to_string(),
                arguments,
            });
        }
        rest = &body_and_after[fn_close_idx + FUNCTION_CLOSE.len()..];
    }
    out
}

/// Find the `</function>` tag ending the current function block. Prefer a closing tag followed
/// only by whitespace or the next `<function=`, so literal `</function>` inside parameter text
/// does not prematurely terminate the block.
fn find_closing_function_tag(s: &str) -> Option<usize> {
    let mut search_from = 0;
    let mut fallback = None;
    while let Some(rel) = s[search_from..].find(FUNCTION_CLOSE) {
        let idx = search_from + rel;
        if fallback.is_none() {
            fallback = Some(idx);
        }
        let after = s[idx + FUNCTION_CLOSE.len()..].trim_start();
        if after.is_empty() || after.starts_with(FUNCTION_OPEN_PREFIX) {
            return Some(idx);
        }
        search_from = idx + FUNCTION_CLOSE.len();
    }
    fallback
}

fn parse_xml_parameters(fn_body: &str, fn_name: &str, schemas: &ToolSchemas) -> Map<String, Value> {
    let mut args = Map::new();
    let mut rest = fn_body;
    while let Some(p_start) = rest.find(PARAMETER_OPEN_PREFIX) {
        let after_prefix = &rest[p_start + PARAMETER_OPEN_PREFIX.len()..];
        let Some(name_end) = after_prefix.find('>') else {
            break;
        };
        let param_name = after_prefix[..name_end].trim();
        let val_and_after = &after_prefix[name_end + 1..];
        let Some(close_idx) = find_closing_parameter_tag(val_and_after) else {
            break;
        };
        let raw_val = strip_single_newline_wrap(&val_and_after[..close_idx]);
        if !param_name.is_empty() {
            let coerced = coerce_param_value(raw_val, schemas.param_type(fn_name, param_name));
            args.insert(param_name.to_string(), coerced);
        }
        rest = &val_and_after[close_idx + PARAMETER_CLOSE.len()..];
    }
    args
}

/// Find `</parameter>` followed by whitespace + `<parameter=` or end of function body, so
/// literal `</parameter>` inside code/text payloads does not split a parameter early.
fn find_closing_parameter_tag(s: &str) -> Option<usize> {
    let mut search_from = 0;
    let mut fallback = None;
    while let Some(rel) = s[search_from..].find(PARAMETER_CLOSE) {
        let idx = search_from + rel;
        if fallback.is_none() {
            fallback = Some(idx);
        }
        let after = s[idx + PARAMETER_CLOSE.len()..].trim_start();
        if after.is_empty() || after.starts_with(PARAMETER_OPEN_PREFIX) {
            return Some(idx);
        }
        search_from = idx + PARAMETER_CLOSE.len();
    }
    fallback
}

fn strip_single_newline_wrap(s: &str) -> &str {
    let s = s
        .strip_prefix("\r\n")
        .or_else(|| s.strip_prefix('\n'))
        .unwrap_or(s);
    s.strip_suffix("\r\n")
        .or_else(|| s.strip_suffix('\n'))
        .unwrap_or(s)
}

fn coerce_param_value(raw: &str, expected_type: Option<&str>) -> Value {
    match expected_type {
        Some("string") => Value::String(raw.to_string()),
        Some("integer") | Some("number") | Some("boolean") | Some("array") | Some("object") => {
            serde_json::from_str::<Value>(raw.trim())
                .unwrap_or_else(|_| Value::String(raw.to_string()))
        }
        Some("null") => {
            if raw.trim() == "null" {
                Value::Null
            } else {
                Value::String(raw.to_string())
            }
        }
        _ => {
            let trimmed = raw.trim();
            if trimmed == "true"
                || trimmed == "false"
                || trimmed == "null"
                || trimmed.starts_with('{')
                || trimmed.starts_with('[')
                || trimmed.parse::<f64>().is_ok()
            {
                serde_json::from_str::<Value>(trimmed)
                    .unwrap_or_else(|_| Value::String(raw.to_string()))
            } else {
                Value::String(raw.to_string())
            }
        }
    }
}

fn parse_qwen_json_tool_call(inner: &str) -> Option<ParsedToolCall> {
    let trimmed = inner.trim();
    let v: Value = serde_json::from_str(trimmed).ok()?;
    let name = v.get("name").and_then(Value::as_str)?.trim();
    if name.is_empty() {
        return None;
    }
    let arguments = match v.get("arguments") {
        Some(Value::String(s)) => s.clone(),
        Some(other) => serde_json::to_string(other).unwrap_or_else(|_| "{}".to_string()),
        None => "{}".to_string(),
    };
    Some(ParsedToolCall {
        id: next_tool_call_id(),
        name: name.to_string(),
        arguments,
    })
}

fn next_tool_call_id() -> String {
    let hex = Uuid::new_v4().simple().to_string();
    format!("call_{}", &hex[..24])
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn bash_and_read_tools() -> Value {
        json!([
            {
                "type": "function",
                "function": {
                    "name": "bash",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "command": { "type": "string" },
                            "timeout": { "type": "number" }
                        }
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "read",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": { "type": "string" },
                            "offset": { "type": "integer" },
                            "limit": { "type": "integer" }
                        }
                    }
                }
            }
        ])
    }

    #[test]
    fn parses_streaming_special_token_tool_call_after_think() {
        let tools_val = bash_and_read_tools();
        let (schemas, enabled) = ToolSchemas::from_request_tools(Some(&tools_val));
        let mut parser = ChatOutputParser::new(
            ThinkSplitter::new(true, Some(100), Some(101)),
            Some(200),
            Some(201),
            enabled,
            schemas,
        );

        let tokens: Vec<(u32, &str)> = vec![
            (1, "Let me check <function=fake> inside think."),
            (101, ""),
            (2, "I'll start "),
            (3, "by exploring."),
            (200, ""), // <tool_call> special token decoded with skip_special_tokens=true -> ""
            (4, "\n<function=bash>\n<parameter=command>\n"),
            (5, "find . -name \"*.rs\"\n"),
            (6, "</parameter>\n<parameter=timeout>\n30\n</parameter>\n</function>\n"),
            (201, ""), // </tool_call> special token -> ""
        ];

        let mut reasoning = String::new();
        let mut content = String::new();
        let mut tool_calls = Vec::new();
        for (id, text) in tokens {
            let chunk = parser.push(id, text);
            reasoning.push_str(&chunk.reasoning);
            content.push_str(&chunk.content);
            tool_calls.extend(chunk.tool_calls);
        }
        let tail = parser.finish(true);
        content.push_str(&tail.content);
        tool_calls.extend(tail.tool_calls);

        assert_eq!(reasoning, "Let me check <function=fake> inside think.");
        assert_eq!(content, "I'll start by exploring.");
        assert_eq!(tool_calls.len(), 1);
        assert_eq!(tool_calls[0].name, "bash");
        let parsed_args: Value = serde_json::from_str(&tool_calls[0].arguments).unwrap();
        assert_eq!(
            parsed_args,
            json!({ "command": "find . -name \"*.rs\"", "timeout": 30 })
        );
    }

    #[test]
    fn parses_split_tag_tokens_and_bare_function_calls() {
        let tools_val = bash_and_read_tools();
        let (schemas, enabled) = ToolSchemas::from_request_tools(Some(&tools_val));
        let mut parser =
            ChatOutputParser::new(ThinkSplitter::new(false, None, None), None, None, enabled, schemas);

        let parts = [
            "a < b ",
            "<",
            "func",
            "tion=read>\n<parameter=path>\n123\n</parameter>\n",
            "<parameter=offset>\n10\n</parameter>\n</function>",
            "\nDone?",
        ];
        let mut content = String::new();
        let mut tool_calls = Vec::new();
        for p in parts {
            let chunk = parser.push(0, p);
            content.push_str(&chunk.content);
            tool_calls.extend(chunk.tool_calls);
        }
        let tail = parser.finish(true);
        content.push_str(&tail.content);
        tool_calls.extend(tail.tool_calls);

        assert_eq!(content, "a < b \nDone?");
        assert_eq!(tool_calls.len(), 1);
        assert_eq!(tool_calls[0].name, "read");
        let args: Value = serde_json::from_str(&tool_calls[0].arguments).unwrap();
        // Schema says path is "string", so "123" must remain a string while offset becomes integer 10.
        assert_eq!(args, json!({ "path": "123", "offset": 10 }));
    }

    #[test]
    fn handles_literal_closing_tags_inside_parameter_payload() {
        let tools_val = bash_and_read_tools();
        let (schemas, enabled) = ToolSchemas::from_request_tools(Some(&tools_val));
        let mut parser =
            ChatOutputParser::new(ThinkSplitter::new(false, None, None), None, None, enabled, schemas);

        let text = "<tool_call>\n<function=bash>\n<parameter=command>\necho \"</parameter></function>\"\n</parameter>\n</function>\n</tool_call>";
        let c = parser.push(0, text);
        let tail = parser.finish(true);
        assert!(c.content.is_empty());
        assert!(tail.content.is_empty());
        assert_eq!(c.tool_calls.len(), 1);
        let args: Value = serde_json::from_str(&c.tool_calls[0].arguments).unwrap();
        assert_eq!(
            args,
            json!({ "command": "echo \"</parameter></function>\"" })
        );
    }

    #[test]
    fn parses_qwen_json_tool_call_and_multiple_calls() {
        let tools_val = bash_and_read_tools();
        let (schemas, enabled) = ToolSchemas::from_request_tools(Some(&tools_val));
        let mut parser =
            ChatOutputParser::new(ThinkSplitter::new(false, None, None), None, None, enabled, schemas);

        let text = "<tool_call>{\"name\": \"bash\", \"arguments\": {\"command\": \"pwd\"}}</tool_call>\n\
                    <tool_call>\n<function=read>\n<parameter=path>\nCargo.toml\n</parameter>\n</function>\n</tool_call>";
        let c = parser.push(0, text);
        let tail = parser.finish(true);
        assert_eq!(c.content, "\n");
        assert!(tail.content.is_empty());
        assert_eq!(c.tool_calls.len(), 2);
        assert_eq!(c.tool_calls[0].name, "bash");
        assert_eq!(c.tool_calls[1].name, "read");
    }

    #[test]
    fn flushes_truncated_tool_call_as_content_on_length_finish() {
        let tools_val = bash_and_read_tools();
        let (schemas, enabled) = ToolSchemas::from_request_tools(Some(&tools_val));
        let mut parser = ChatOutputParser::new(
            ThinkSplitter::new(false, None, None),
            Some(200),
            Some(201),
            enabled,
            schemas,
        );

        let c1 = parser.push(200, "");
        assert!(c1.content.is_empty());
        let c2 = parser.push(1, "<function=bash>\n<parameter=command>\nls");
        assert!(c2.content.is_empty());

        let tail = parser.finish(false);
        assert!(tail.tool_calls.is_empty());
        assert_eq!(tail.content, "<tool_call><function=bash>\n<parameter=command>\nls");
    }
}
