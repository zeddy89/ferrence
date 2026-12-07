use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::HashMap;

#[derive(Debug, Clone, Deserialize)]
pub struct IncomingToolCall {
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub arguments: Option<Value>,
    #[serde(default)]
    pub function: Option<IncomingFunctionCall>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct IncomingFunctionCall {
    pub name: String,
    #[serde(default)]
    pub arguments: Option<Value>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: Option<Value>,
    #[serde(default)]
    pub reasoning_content: Option<Value>,
    #[serde(default)]
    pub reasoning: Option<Value>,
    #[serde(default)]
    pub tool_calls: Option<Vec<IncomingToolCall>>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct OutgoingToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub function: OutgoingFunctionCall,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct OutgoingFunctionCall {
    pub name: String,
    pub arguments: String,
}

/// Maps `tool_name -> (param_name -> json_schema_type)` for schema-aware XML parameter coercion.
pub type ToolSchemas = HashMap<String, HashMap<String, String>>;

pub fn extract_tool_schemas(tools: &[Value]) -> ToolSchemas {
    let mut schemas = ToolSchemas::new();
    for t in tools {
        let f = t.get("function").unwrap_or(t);
        let Some(name) = f.get("name").and_then(|v| v.as_str()) else { continue };
        let mut param_types = HashMap::new();
        if let Some(props) = f
            .get("parameters")
            .and_then(|p| p.get("properties"))
            .and_then(|p| p.as_object())
        {
            for (k, v) in props {
                if let Some(ty) = v.get("type").and_then(|s| s.as_str()) {
                    param_types.insert(k.clone(), ty.to_string());
                } else if let Some(arr) = v.get("type").and_then(|s| s.as_array()) {
                    if let Some(ty) = arr.iter().filter_map(|x| x.as_str()).find(|&s| s != "null") {
                        param_types.insert(k.clone(), ty.to_string());
                    }
                }
            }
        }
        schemas.insert(name.to_string(), param_types);
    }
    schemas
}

pub const IMAGE_PLACEHOLDER_PREFIX: &str = "\u{E000}FERRENCE_IMG_";
pub const IMAGE_PLACEHOLDER_SUFFIX: &str = "\u{E001}";

#[derive(Debug, Clone, PartialEq)]
pub enum PromptPart {
    Text(String),
    Image(usize),
}

/// Split a rendered prompt containing `IMAGE_PLACEHOLDER_PREFIX<idx>IMAGE_PLACEHOLDER_SUFFIX`
/// into ordered text and image segments.
pub fn split_multimodal_prompt(prompt: &str) -> Vec<PromptPart> {
    let mut parts = Vec::new();
    let mut rest = prompt;
    while let Some(start) = rest.find(IMAGE_PLACEHOLDER_PREFIX) {
        if start > 0 {
            parts.push(PromptPart::Text(rest[..start].to_string()));
        }
        let after_prefix = &rest[start + IMAGE_PLACEHOLDER_PREFIX.len()..];
        if let Some(end) = after_prefix.find(IMAGE_PLACEHOLDER_SUFFIX) {
            if let Ok(idx) = after_prefix[..end].parse::<usize>() {
                parts.push(PromptPart::Image(idx));
            }
            rest = &after_prefix[end + IMAGE_PLACEHOLDER_SUFFIX.len()..];
        } else {
            parts.push(PromptPart::Text(rest[start..].to_string()));
            rest = "";
            break;
        }
    }
    if !rest.is_empty() {
        parts.push(PromptPart::Text(rest.to_string()));
    }
    parts
}

fn extract_image_url_from_obj(obj: &Map<String, Value>) -> Option<String> {
    // OpenAI style: {"type":"image_url","image_url":{"url":"data:..."}} or {"image_url":"data:..."}
    if let Some(iu) = obj.get("image_url") {
        if let Some(u) = iu.as_str() {
            return Some(u.to_string());
        }
        if let Some(u) = iu.get("url").and_then(|v| v.as_str()) {
            return Some(u.to_string());
        }
    }
    // Anthropic style: {"type":"image","source":{"type":"base64","media_type":"image/png","data":"..."}}
    if let Some(src) = obj.get("source").and_then(|v| v.as_object()) {
        if let Some(data) = src.get("data").and_then(|v| v.as_str()) {
            let media = src
                .get("media_type")
                .and_then(|v| v.as_str())
                .unwrap_or("image/png");
            if data.starts_with("data:") {
                return Some(data.to_string());
            }
            return Some(format!("data:{media};base64,{data}"));
        }
        if let Some(u) = src.get("url").and_then(|v| v.as_str()) {
            return Some(u.to_string());
        }
    }
    // Direct url/data fields on {"type":"image", ...}
    if let Some(u) = obj.get("url").and_then(|v| v.as_str()) {
        return Some(u.to_string());
    }
    if let Some(d) = obj.get("data").and_then(|v| v.as_str()) {
        return Some(d.to_string());
    }
    None
}

fn render_content_value(content: Option<&Value>, images: &mut Vec<String>) -> String {
    match content {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(arr)) => {
            let mut out = String::new();
            for item in arr {
                if let Some(s) = item.as_str() {
                    out.push_str(s);
                } else if let Some(obj) = item.as_object() {
                    match obj.get("type").and_then(|t| t.as_str()) {
                        Some("text") | Some("input_text") | None => {
                            if let Some(t) = obj.get("text").and_then(|x| x.as_str()) {
                                out.push_str(t);
                            }
                        }
                        Some("image") | Some("image_url") | Some("input_image") => {
                            if let Some(url) = extract_image_url_from_obj(obj) {
                                let idx = images.len();
                                images.push(url);
                                out.push_str("<|vision_start|>");
                                out.push_str(IMAGE_PLACEHOLDER_PREFIX);
                                out.push_str(&idx.to_string());
                                out.push_str(IMAGE_PLACEHOLDER_SUFFIX);
                                out.push_str("<|vision_end|>");
                            } else {
                                out.push_str("<|vision_start|><|image_pad|><|vision_end|>");
                            }
                        }
                        Some("video") | Some("video_url") => {
                            out.push_str("<|vision_start|><|video_pad|><|vision_end|>");
                        }
                        Some("audio") | Some("audio_url") => {
                            out.push_str("<|audio_start|><|audio_pad|><|audio_end|>");
                        }
                        _ => {}
                    }
                }
            }
            out
        }
        Some(other) => other.to_string(),
    }
}

fn render_reasoning_value(reasoning: Option<&Value>) -> String {
    match reasoning {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(arr)) => {
            let mut out = String::new();
            for item in arr {
                if let Some(s) = item.as_str() {
                    out.push_str(s);
                } else if let Some(t) = item.get("text").and_then(|x| x.as_str()) {
                    out.push_str(t);
                } else {
                    out.push_str(&item.to_string());
                }
            }
            out
        }
        Some(other) => other.to_string(),
    }
}

fn render_tools_block(tools: &[Value], tool_choice: Option<&Value>) -> String {
    let mut out = String::from(
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
    );
    for tool in tools {
        let normalized = if tool.get("type").and_then(|v| v.as_str()) == Some("function")
            && tool.get("function").is_some()
        {
            tool.clone()
        } else if let Some(f) = tool.get("function") {
            serde_json::json!({"type": "function", "function": f})
        } else {
            serde_json::json!({"type": "function", "function": tool})
        };
        out.push_str(&serde_json::to_string(&normalized).unwrap_or_default());
        out.push('\n');
    }
    out.push_str(
        "</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>",
    );
    if let Some(tc) = tool_choice {
        if tc.as_str() == Some("required") {
            out.push_str("\n\nYou MUST call at least one of the provided functions in your response.");
        } else if let Some(fn_name) = tc
            .get("function")
            .and_then(|f| f.get("name"))
            .and_then(|n| n.as_str())
        {
            out.push_str(&format!(
                "\n\nYou MUST call the function `{fn_name}` in your response."
            ));
        }
    }
    out
}

fn render_tool_calls_xml(calls: &[IncomingToolCall]) -> String {
    let mut out = String::new();
    for tc in calls {
        let (name, args_val) = if let Some(ref f) = tc.function {
            (f.name.as_str(), f.arguments.as_ref())
        } else {
            (tc.name.as_deref().unwrap_or(""), tc.arguments.as_ref())
        };
        out.push_str("<tool_call>\n<function=");
        out.push_str(name);
        out.push_str(">\n");
        let parsed_obj: Option<Map<String, Value>> = match args_val {
            Some(Value::Object(m)) => Some(m.clone()),
            Some(Value::String(s)) => serde_json::from_str::<Value>(s)
                .ok()
                .and_then(|v| v.as_object().cloned()),
            _ => None,
        };
        if let Some(map) = parsed_obj {
            for (k, v) in map {
                out.push_str("<parameter=");
                out.push_str(&k);
                out.push_str(">\n");
                match v {
                    Value::String(s) => out.push_str(&s),
                    other => out.push_str(&other.to_string()),
                }
                out.push_str("\n</parameter>\n");
            }
        }
        out.push_str("</function>\n</tool_call>");
    }
    out
}

/// Reorder consecutive `role: "tool"` messages to match the preceding assistant's `tool_calls[].id`
/// order (matching official Qwen4 GGUF Jinja chat_template).
fn reorder_tool_messages(messages: &[ChatMessage]) -> Vec<ChatMessage> {
    let mut out: Vec<ChatMessage> = Vec::with_capacity(messages.len());
    let mut call_ids: Vec<String> = Vec::new();
    let mut pending: Vec<(Option<usize>, ChatMessage)> = Vec::new();
    let mut unresolved = false;

    let flush_pending = |pending: &mut Vec<(Option<usize>, ChatMessage)>,
                         unresolved: &mut bool,
                         out: &mut Vec<ChatMessage>| {
        if !*unresolved {
            pending.sort_by_key(|(pos, _)| pos.unwrap_or(usize::MAX));
        }
        for (_, m) in pending.drain(..) {
            out.push(m);
        }
        *unresolved = false;
    };

    for msg in messages {
        if msg.role != "tool" {
            flush_pending(&mut pending, &mut unresolved, &mut out);
            if msg.role == "assistant" {
                call_ids.clear();
                if let Some(ref tcs) = msg.tool_calls {
                    for tc in tcs {
                        if let Some(ref id) = tc.id {
                            call_ids.push(id.clone());
                        }
                    }
                }
            }
            out.push(msg.clone());
        } else {
            let pos = msg
                .tool_call_id
                .as_deref()
                .and_then(|cid| call_ids.iter().position(|x| x == cid));
            if pos.is_none() {
                unresolved = true;
            }
            pending.push((pos, msg.clone()));
        }
    }
    flush_pending(&mut pending, &mut unresolved, &mut out);
    out
}

pub fn resolve_reasoning_effort(
    enable_thinking: Option<bool>,
    reasoning_effort: Option<&str>,
) -> &'static str {
    if enable_thinking == Some(false) {
        return "off";
    }
    match reasoning_effort.map(|s| s.to_ascii_lowercase()).as_deref() {
        Some("off") | Some("none") => "off",
        Some("low") => "low",
        Some("medium") | Some("high") => "high",
        Some("xhigh") => "xhigh",
        _ => "low",
    }
}

/// Exact Qwen4 GGUF Jinja chat & tool prompt renderer.
/// Returns `(prompt_string, thinking_open)` where `thinking_open == true` means
/// the prompt ends with `<think>` and generation starts inside reasoning!
pub fn render_qwen4_chat(
    messages: &[ChatMessage],
    tools: Option<&[Value]>,
    tool_choice: Option<&Value>,
    enable_thinking: Option<bool>,
    reasoning_effort: Option<&str>,
) -> (String, bool) {
    let (p, t, _) = render_qwen4_chat_multimodal(messages, tools, tool_choice, enable_thinking, reasoning_effort);
    (p, t)
}

pub fn render_qwen4_chat_multimodal(
    messages: &[ChatMessage],
    tools: Option<&[Value]>,
    tool_choice: Option<&Value>,
    enable_thinking: Option<bool>,
    reasoning_effort: Option<&str>,
) -> (String, bool, Vec<String>) {
    let mut images: Vec<String> = Vec::new();
    let effort = resolve_reasoning_effort(enable_thinking, reasoning_effort);
    let tools_active = tools
        .filter(|t| !t.is_empty())
        .filter(|_| tool_choice.and_then(|v| v.as_str()) != Some("none"));

    let mut out = String::new();
    // 1. Official Qwen4 leading control + tools system turn
    out.push_str("<|im_start|>system\nReasoning effort is set to ");
    out.push_str(effort);
    out.push('.');
    if let Some(ts) = tools_active {
        out.push_str("\n\n");
        out.push_str(&render_tools_block(ts, tool_choice));
    }
    out.push_str("<|im_end|>\n");

    // 2. Reorder consecutive tool outputs and render each turn verbatim
    let ordered = reorder_tool_messages(messages);
    for msg in &ordered {
        let role = if msg.role == "developer" {
            "system"
        } else {
            msg.role.as_str()
        };
        match role {
            "system" | "user" => {
                out.push_str("<|im_start|>");
                out.push_str(role);
                out.push('\n');
                out.push_str(&render_content_value(msg.content.as_ref(), &mut images));
                out.push_str("<|im_end|>\n");
            }
            "assistant" => {
                let reasoning = if msg.reasoning_content.is_some() {
                    render_reasoning_value(msg.reasoning_content.as_ref())
                } else if msg.reasoning.is_some() {
                    render_reasoning_value(msg.reasoning.as_ref())
                } else {
                    String::new()
                };
                let content = render_content_value(msg.content.as_ref(), &mut images);
                out.push_str("<|im_start|>assistant\n<think>");
                out.push_str(reasoning.trim());
                out.push_str("</think>");
                out.push_str(content.trim());
                if let Some(ref tcs) = msg.tool_calls {
                    if !tcs.is_empty() {
                        out.push_str(&render_tool_calls_xml(tcs));
                    }
                }
                out.push_str("<|im_end|>\n");
            }
            "tool" => {
                out.push_str("<|im_start|>tool\n");
                out.push_str(&render_content_value(msg.content.as_ref(), &mut images));
                out.push_str("\n<|im_end|>\n");
            }
            other => {
                out.push_str("<|im_start|>");
                out.push_str(other);
                out.push('\n');
                out.push_str(&render_content_value(msg.content.as_ref(), &mut images));
                out.push_str("<|im_end|>\n");
            }
        }
    }

    // 3. Generation prompt
    out.push_str("<|im_start|>assistant\n<think>");
    let thinking_open = if effort == "off" {
        out.push_str("</think>");
        false
    } else {
        true
    };
    (out, thinking_open, images)
}

fn coerce_param_value(raw: &str, expected_type: Option<&str>) -> Value {
    // Strip at most ONE leading newline and ONE trailing newline (Qwen4 XML format wraps value in \n...\n),
    // preserving internal newlines and indentation for code edits!
    let mut s = raw;
    if let Some(rest) = s.strip_prefix('\n') {
        s = rest;
    } else if let Some(rest) = s.strip_prefix("\r\n") {
        s = rest;
    }
    if let Some(rest) = s.strip_suffix('\n') {
        s = rest;
    }
    if let Some(rest) = s.strip_suffix('\r') {
        s = rest;
    }

    match expected_type {
        Some("string") => Value::String(s.to_string()),
        Some("integer") => {
            if let Ok(n) = s.trim().parse::<i64>() {
                Value::Number(n.into())
            } else {
                Value::String(s.to_string())
            }
        }
        Some("number") => {
            if let Ok(n) = s.trim().parse::<i64>() {
                Value::Number(n.into())
            } else if let Ok(f) = s.trim().parse::<f64>() {
                serde_json::Number::from_f64(f)
                    .map(Value::Number)
                    .unwrap_or_else(|| Value::String(s.to_string()))
            } else {
                Value::String(s.to_string())
            }
        }
        Some("boolean") => match s.trim() {
            "true" | "True" => Value::Bool(true),
            "false" | "False" => Value::Bool(false),
            _ => Value::String(s.to_string()),
        },
        Some("array") | Some("object") => {
            serde_json::from_str::<Value>(s.trim()).unwrap_or_else(|_| Value::String(s.to_string()))
        }
        _ => {
            let trimmed = s.trim();
            if trimmed == "true" {
                Value::Bool(true)
            } else if trimmed == "false" {
                Value::Bool(false)
            } else if trimmed == "null" {
                Value::Null
            } else if (trimmed.starts_with('{') && trimmed.ends_with('}'))
                || (trimmed.starts_with('[') && trimmed.ends_with(']'))
            {
                serde_json::from_str::<Value>(trimmed)
                    .unwrap_or_else(|_| Value::String(s.to_string()))
            } else if let Ok(n) = trimmed.parse::<i64>() {
                Value::Number(n.into())
            } else {
                Value::String(s.to_string())
            }
        }
    }
}

/// Parse the inner body of a `<tool_call>...</tool_call>` block (supports both Qwen4 XML and JSON fallback).
pub fn parse_tool_call_body(
    body: &str,
    schemas: &ToolSchemas,
    id: String,
) -> Option<OutgoingToolCall> {
    let trimmed = body.trim();
    if trimmed.is_empty() {
        return None;
    }

    // 1. Primary Qwen4 XML format: <function=NAME> ... <parameter=K>V</parameter> ... </function>
    if let Some(fn_start) = trimmed.find("<function=") {
        let after_eq = &trimmed[fn_start + "<function=".len()..];
        let gt = after_eq.find('>')?;
        let fn_name = after_eq[..gt].trim().to_string();
        if fn_name.is_empty() {
            return None;
        }
        let inner = &after_eq[gt + 1..];
        let fn_body = if let Some(end_fn) = inner.rfind("</function>") {
            &inner[..end_fn]
        } else {
            inner
        };

        let param_schema = schemas.get(&fn_name);
        let mut args = Map::new();
        let mut cursor = fn_body;
        while let Some(p_start) = cursor.find("<parameter=") {
            let after_p = &cursor[p_start + "<parameter=".len()..];
            let Some(p_gt) = after_p.find('>') else { break };
            let p_name = after_p[..p_gt].trim().to_string();
            let val_rest = &after_p[p_gt + 1..];
            let (raw_val, next_cursor) = if let Some(p_end) = val_rest.find("</parameter>") {
                (&val_rest[..p_end], &val_rest[p_end + "</parameter>".len()..])
            } else {
                (val_rest, "")
            };
            let exp_ty = param_schema.and_then(|m| m.get(&p_name)).map(|s| s.as_str());
            args.insert(p_name, coerce_param_value(raw_val, exp_ty));
            cursor = next_cursor;
        }

        let arguments = serde_json::to_string(&Value::Object(args)).unwrap_or_else(|_| "{}".into());
        return Some(OutgoingToolCall {
            id,
            kind: "function".into(),
            function: OutgoingFunctionCall { name: fn_name, arguments },
        });
    }

    // 2. JSON fallback: {"name": "...", "arguments": {...}}
    if trimmed.starts_with('{') {
        if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
            if let Some(name) = v.get("name").and_then(|n| n.as_str()) {
                let arguments = match v.get("arguments") {
                    Some(Value::String(s)) => s.clone(),
                    Some(other) => other.to_string(),
                    None => "{}".into(),
                };
                return Some(OutgoingToolCall {
                    id,
                    kind: "function".into(),
                    function: OutgoingFunctionCall {
                        name: name.to_string(),
                        arguments,
                    },
                });
            }
        }
    }
    None
}

/// Return the longest suffix length of `buf` that is a proper prefix of `tag`.
fn partial_tag_suffix_len(buf: &str, tag: &str) -> usize {
    let max_k = buf.len().min(tag.len().saturating_sub(1));
    for k in (1..=max_k).rev() {
        if buf.is_char_boundary(buf.len() - k) && buf.ends_with(&tag[..k]) {
            return k;
        }
    }
    0
}

#[derive(Debug, Clone, PartialEq)]
pub enum StreamEvent {
    Reasoning(String),
    Content(String),
    ToolCall { index: usize, call: OutgoingToolCall },
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum ParseState {
    InThink,
    InContent,
    InToolCall,
}

/// Streaming & non-streaming parser for Qwen4 `<think>...</think>` + `<tool_call>...</tool_call>`.
pub struct Qwen4OutputParser {
    state: ParseState,
    buf: String,
    schemas: ToolSchemas,
    id_prefix: String,
    next_tc_index: usize,
    emitted_content_any: bool,
    pub reasoning_full: String,
    pub content_full: String,
    pub tool_calls: Vec<OutgoingToolCall>,
}

impl Qwen4OutputParser {
    pub fn is_thinking(&self) -> bool {
        matches!(self.state, ParseState::InThink)
    }

    pub fn new(thinking_open: bool, schemas: ToolSchemas, id_prefix: String) -> Self {
        Self {
            state: if thinking_open {
                ParseState::InThink
            } else {
                ParseState::InContent
            },
            buf: String::new(),
            schemas,
            id_prefix,
            next_tc_index: 0,
            emitted_content_any: false,
            reasoning_full: String::new(),
            content_full: String::new(),
            tool_calls: Vec::new(),
        }
    }

    pub fn push(&mut self, piece: &str) -> Vec<StreamEvent> {
        self.buf.push_str(piece);
        let mut events = Vec::new();
        self.drain(&mut events, false);
        events
    }

    pub fn finish(&mut self) -> Vec<StreamEvent> {
        let mut events = Vec::new();
        self.drain(&mut events, true);
        events
    }

    fn emit_reasoning(&mut self, s: &str, events: &mut Vec<StreamEvent>) {
        if s.is_empty() {
            return;
        }
        self.reasoning_full.push_str(s);
        events.push(StreamEvent::Reasoning(s.to_string()));
    }

    fn emit_content(&mut self, s: &str, events: &mut Vec<StreamEvent>) {
        if s.is_empty() {
            return;
        }
        let slice = if !self.emitted_content_any {
            let trimmed = s.trim_start_matches('\n');
            if trimmed.is_empty() {
                return;
            }
            self.emitted_content_any = true;
            trimmed
        } else {
            s
        };
        self.content_full.push_str(slice);
        events.push(StreamEvent::Content(slice.to_string()));
    }

    fn drain(&mut self, events: &mut Vec<StreamEvent>, eof: bool) {
        const END_THINK: &str = "</think>";
        const OPEN_TC: &str = "<tool_call>";
        const CLOSE_TC: &str = "</tool_call>";

        loop {
            match self.state {
                ParseState::InThink => {
                    if let Some(idx) = self.buf.find(END_THINK) {
                        let before = self.buf[..idx].to_string();
                        self.buf.drain(..idx + END_THINK.len());
                        self.emit_reasoning(&before, events);
                        self.state = ParseState::InContent;
                        continue;
                    }
                    if eof {
                        let rest = std::mem::take(&mut self.buf);
                        self.emit_reasoning(&rest, events);
                        break;
                    }
                    let hold = partial_tag_suffix_len(&self.buf, END_THINK);
                    let emit_len = self.buf.len() - hold;
                    if emit_len > 0 {
                        let chunk = self.buf[..emit_len].to_string();
                        self.buf.drain(..emit_len);
                        self.emit_reasoning(&chunk, events);
                    }
                    break;
                }
                ParseState::InContent => {
                    if let Some(idx) = self.buf.find(OPEN_TC) {
                        let before = self.buf[..idx].to_string();
                        self.buf.drain(..idx + OPEN_TC.len());
                        // Avoid emitting stray whitespace-only chunks right before a tool call
                        let before_clean = if !self.emitted_content_any {
                            before.trim().to_string()
                        } else {
                            before
                        };
                        self.emit_content(&before_clean, events);
                        self.state = ParseState::InToolCall;
                        continue;
                    }
                    if eof {
                        let rest = std::mem::take(&mut self.buf);
                        let clean = if !self.emitted_content_any && !self.tool_calls.is_empty() {
                            rest.trim().to_string()
                        } else {
                            rest
                        };
                        self.emit_content(&clean, events);
                        break;
                    }
                    // If we haven't emitted content yet and buf is only whitespace, wait to see if <tool_call> follows!
                    if !self.emitted_content_any && self.buf.chars().all(|c| c.is_whitespace()) {
                        break;
                    }
                    let hold = partial_tag_suffix_len(&self.buf, OPEN_TC);
                    let emit_len = self.buf.len() - hold;
                    if emit_len > 0 {
                        let chunk = self.buf[..emit_len].to_string();
                        self.buf.drain(..emit_len);
                        self.emit_content(&chunk, events);
                    }
                    break;
                }
                ParseState::InToolCall => {
                    if let Some(idx) = self.buf.find(CLOSE_TC) {
                        let body = self.buf[..idx].to_string();
                        self.buf.drain(..idx + CLOSE_TC.len());
                        let tc_id = format!("call_{}_{}", self.id_prefix, self.next_tc_index);
                        if let Some(tc) = parse_tool_call_body(&body, &self.schemas, tc_id) {
                            let index = self.next_tc_index;
                            self.next_tc_index += 1;
                            self.tool_calls.push(tc.clone());
                            events.push(StreamEvent::ToolCall { index, call: tc });
                        } else {
                            // Unparseable tool_call fallback -> emit raw content so nothing is lost
                            self.emit_content(&format!("<tool_call>{body}</tool_call>"), events);
                        }
                        self.state = ParseState::InContent;
                        continue;
                    }
                    if eof {
                        let body = std::mem::take(&mut self.buf);
                        let tc_id = format!("call_{}_{}", self.id_prefix, self.next_tc_index);
                        if let Some(tc) = parse_tool_call_body(&body, &self.schemas, tc_id) {
                            let index = self.next_tc_index;
                            self.next_tc_index += 1;
                            self.tool_calls.push(tc.clone());
                            events.push(StreamEvent::ToolCall { index, call: tc });
                        } else if !body.trim().is_empty() {
                            self.emit_content(&format!("<tool_call>{body}"), events);
                        }
                    }
                    break;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn test_render_qwen4_chat_with_tools_and_history() {
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "limit": {"type": "integer"}
                    },
                    "required": ["path"]
                }
            }
        })];
        let msgs = vec![
            ChatMessage {
                role: "developer".into(),
                content: Some(json!("You are OpenCode.")),
                reasoning_content: None,
                reasoning: None,
                tool_calls: None,
                tool_call_id: None,
            },
            ChatMessage {
                role: "user".into(),
                content: Some(json!("Inspect main.rs")),
                reasoning_content: None,
                reasoning: None,
                tool_calls: None,
                tool_call_id: None,
            },
            ChatMessage {
                role: "assistant".into(),
                content: Some(json!("")),
                reasoning_content: None,
                reasoning: None,
                tool_calls: Some(vec![IncomingToolCall {
                    id: Some("call_1".into()),
                    name: None,
                    arguments: None,
                    function: Some(IncomingFunctionCall {
                        name: "read_file".into(),
                        arguments: Some(json!("{\"path\":\"src/main.rs\",\"limit\":50}")),
                    }),
                }]),
                tool_call_id: None,
            },
            ChatMessage {
                role: "tool".into(),
                content: Some(json!("fn main() {}")),
                reasoning_content: None,
                reasoning: None,
                tool_calls: None,
                tool_call_id: Some("call_1".into()),
            },
        ];

        let (prompt, thinking_open) = render_qwen4_chat(&msgs, Some(&tools), None, Some(true), None);
        assert!(thinking_open);
        assert!(prompt.starts_with("<|im_start|>system\nReasoning effort is set to low.\n\n# Tools\n"));
        assert!(prompt.contains("<|im_start|>system\nYou are OpenCode.<|im_end|>\n"));
        assert!(prompt.contains("<|im_start|>assistant\n<think></think><tool_call>\n<function=read_file>\n"));
        assert!(prompt.contains("<parameter=path>\nsrc/main.rs\n</parameter>\n"));
        assert!(prompt.contains("<parameter=limit>\n50\n</parameter>\n"));
        assert!(prompt.contains("<|im_start|>tool\nfn main() {}\n<|im_end|>\n"));
        assert!(prompt.ends_with("<|im_start|>assistant\n<think>"));
    }

    #[test]
    fn test_incremental_stream_parser_think_and_parallel_tools() {
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "edit_file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "line": {"type": "integer"},
                        "dry_run": {"type": "boolean"},
                        "code": {"type": "string"}
                    }
                }
            }
        })];
        let schemas = extract_tool_schemas(&tools);
        let full = concat!(
            "Let me check the file.</think>\n",
            "<tool_call>\n<function=edit_file>\n",
            "<parameter=path>\nfoo.rs\n</parameter>\n",
            "<parameter=line>\n42\n</parameter>\n",
            "<parameter=dry_run>\nfalse\n</parameter>\n",
            "<parameter=code>\nfn a() {\n    1 + 2\n}\n</parameter>\n",
            "</function>\n</tool_call>\n",
            "<tool_call>\n<function=edit_file>\n<parameter=path>\nbar.rs\n</parameter>\n</function>\n</tool_call>"
        );

        // Feed 3 bytes at a time to stress tag boundary splitting!
        let mut p = Qwen4OutputParser::new(true, schemas, "t1".into());
        let mut evs = Vec::new();
        for chunk in full.as_bytes().chunks(3) {
            evs.extend(p.push(std::str::from_utf8(chunk).unwrap()));
        }
        evs.extend(p.finish());

        assert_eq!(p.reasoning_full, "Let me check the file.");
        assert_eq!(p.content_full, "");
        assert_eq!(p.tool_calls.len(), 2);
        assert_eq!(p.tool_calls[0].function.name, "edit_file");
        let a0: Value = serde_json::from_str(&p.tool_calls[0].function.arguments).unwrap();
        assert_eq!(a0["path"], json!("foo.rs"));
        assert_eq!(a0["line"], json!(42));
        assert_eq!(a0["dry_run"], json!(false));
        assert_eq!(a0["code"], json!("fn a() {\n    1 + 2\n}"));
        assert_eq!(p.tool_calls[1].function.name, "edit_file");
        let a1: Value = serde_json::from_str(&p.tool_calls[1].function.arguments).unwrap();
        assert_eq!(a1["path"], json!("bar.rs"));
        assert!(evs.iter().any(|e| matches!(e, StreamEvent::ToolCall { index: 1, .. })));
    }

    #[test]
    fn test_multimodal_image_url_extraction_and_split() {
        let msgs = vec![ChatMessage {
            role: "user".into(),
            content: Some(serde_json::json!([
                {"type": "text", "text": "Compare "},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                {"type": "text", "text": " and "},
                {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "BBBB"}},
                {"type": "text", "text": "."}
            ])),
            reasoning_content: None,
            reasoning: None,
            tool_calls: None,
            tool_call_id: None,
        }];
        let (prompt, _, imgs) = render_qwen4_chat_multimodal(&msgs, None, None, Some(false), None);
        assert_eq!(imgs.len(), 2);
        assert_eq!(imgs[0], "data:image/png;base64,AAAA");
        assert_eq!(imgs[1], "data:image/jpeg;base64,BBBB");
        let parts = split_multimodal_prompt(&prompt);
        let img_indices: Vec<usize> = parts.iter().filter_map(|p| match p {
            PromptPart::Image(i) => Some(*i),
            _ => None,
        }).collect();
        assert_eq!(img_indices, vec![0, 1]);
        assert!(prompt.contains("<|vision_start|>") && prompt.contains("<|vision_end|>"));
    }
}
