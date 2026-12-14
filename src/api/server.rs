//! Ollama- and OpenAI-compatible HTTP API server.
//!
//! Ollama API:
//! - POST /api/generate, /api/chat — generation (NDJSON streaming by default)
//! - POST /api/embed, /api/embeddings — embeddings
//! - POST /api/show, /api/pull, /api/copy · DELETE /api/delete — model management
//! - GET /api/tags, /api/ps, /api/version
//!
//! OpenAI API:
//! - POST /v1/chat/completions, /v1/completions (SSE streaming on request)
//! - POST /v1/embeddings
//! - GET /v1/models, /v1/models/{id}
//!
//! Also GET /health and /metrics.
//!
//! Every connection gets its own thread, so cheap endpoints stay responsive
//! while a generation runs. Generations themselves are serialized: they share
//! one model session, which also lets a follow-up request reuse the KV cache of
//! the conversation prefix it has in common with the previous one.

use crate::api::metrics::MetricsCollector;
use crate::api::openai::{ChatMessage, Role};
use crate::inference::chat_template::apply_chat_template;
use crate::inference::engine::{Engine, Session};
use crate::inference::transformer::{self, FinishReason, InferenceConfig, StreamingGenerator};
use anyhow::{Context, Result};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};
use tracing::{error, info, warn};

/// Largest request body accepted.
const MAX_BODY_BYTES: usize = 32 * 1024 * 1024;
/// Largest request head (request line + headers) accepted.
const MAX_HEAD_BYTES: usize = 64 * 1024;
/// Connections handled at once; more are refused with 503.
const MAX_CONNECTIONS: usize = 64;
const READ_TIMEOUT: Duration = Duration::from_secs(30);
const WRITE_TIMEOUT: Duration = Duration::from_secs(60);

/// Server configuration
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub model_path: PathBuf,
    pub memory_budget: usize,
    /// LoRA adapters applied to the model (all at `lora_scale`)
    pub lora: Vec<PathBuf>,
    pub lora_scale: f32,
}

struct State {
    engine: Engine,
    model_name: String,
    model_path: PathBuf,
    /// The one generation session; holding the lock serializes generations.
    session: Mutex<Session>,
    metrics: MetricsCollector,
    memory_budget: usize,
    connections: AtomicUsize,
}

impl State {
    /// Lock the session. A panic in an earlier request may have left it
    /// half-updated, so a poisoned session is replaced by a fresh one.
    fn session(&self) -> MutexGuard<'_, Session> {
        match self.session.lock() {
            Ok(g) => g,
            Err(poisoned) => {
                let mut g = poisoned.into_inner();
                *g = self.engine.new_session();
                self.session.clear_poison();
                g
            }
        }
    }
}

/// The API server
pub struct ApiServer {
    config: ServerConfig,
}

static SHUTDOWN: AtomicBool = AtomicBool::new(false);

extern "C" fn on_signal(_sig: libc::c_int) {
    // Only async-signal-safe work here: set a flag.
    SHUTDOWN.store(true, Ordering::SeqCst);
}

impl ApiServer {
    pub fn new(config: ServerConfig) -> Self {
        Self { config }
    }

    /// Start listening and handling requests
    pub fn run(&self) -> Result<()> {
        info!("Loading model: {}", self.config.model_path.display());
        let adapters = self
            .config
            .lora
            .iter()
            .map(|p| crate::inference::lora::LoraAdapter::load(p, self.config.lora_scale))
            .collect::<Result<Vec<_>>>()?;
        let engine = Engine::open_with_lora(
            &self.config.model_path,
            self.config.memory_budget,
            &adapters,
        )?;
        let model_name = self
            .config
            .model_path
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "unknown".to_string());

        let addr = format!("{}:{}", self.config.host, self.config.port);
        let listener =
            TcpListener::bind(&addr).with_context(|| format!("cannot listen on {}", addr))?;
        info!("ssd-llm API server listening on http://{}", addr);
        info!("Ollama API: /api/generate /api/chat /api/embed /api/tags /api/show /api/ps");
        info!("OpenAI API: /v1/chat/completions /v1/completions /v1/embeddings /v1/models");

        let session = Mutex::new(engine.new_session());
        let state = Arc::new(State {
            engine,
            model_name,
            model_path: self.config.model_path.clone(),
            session,
            metrics: MetricsCollector::new(),
            memory_budget: self.config.memory_budget,
            connections: AtomicUsize::new(0),
        });

        // SAFETY: the handler only stores to an atomic.
        unsafe {
            libc::signal(libc::SIGINT, on_signal as *const () as libc::sighandler_t);
            libc::signal(libc::SIGTERM, on_signal as *const () as libc::sighandler_t);
        }
        listener.set_nonblocking(true)?;
        info!("Server ready. Press Ctrl+C to stop.");

        while !SHUTDOWN.load(Ordering::SeqCst) {
            match listener.accept() {
                Ok((stream, _addr)) => {
                    let state = Arc::clone(&state);
                    if state.connections.fetch_add(1, Ordering::SeqCst) >= MAX_CONNECTIONS {
                        state.connections.fetch_sub(1, Ordering::SeqCst);
                        let mut stream = stream;
                        let _ = stream.set_nonblocking(false);
                        let _ = send_json(&mut stream, 503, &json!({"error": "server busy"}));
                        continue;
                    }
                    let spawned = std::thread::Builder::new()
                        .name("ssd-llm-http".into())
                        .spawn(move || {
                            let mut stream = stream;
                            let result =
                                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                    handle_connection(&mut stream, &state)
                                }));
                            match result {
                                Ok(Ok(())) => {}
                                Ok(Err(e)) => warn!("request failed: {:#}", e),
                                Err(_) => {
                                    error!("request handler panicked");
                                    state.metrics.record_error();
                                    let _ = send_json(
                                        &mut stream,
                                        500,
                                        &json!({"error": "internal server error"}),
                                    );
                                }
                            }
                            state.connections.fetch_sub(1, Ordering::SeqCst);
                        });
                    if let Err(e) = spawned {
                        error!("cannot spawn connection thread: {}", e);
                    }
                }
                Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(10));
                }
                Err(e) => error!("Accept error: {}", e),
            }
        }

        info!("Server stopped.");
        Ok(())
    }
}

// ---- HTTP plumbing -----------------------------------------------------------

struct Request {
    method: String,
    path: String,
    body: Vec<u8>,
}

enum ReadError {
    /// Malformed or oversized request: (status, message)
    Bad(u16, &'static str),
    Io(std::io::Error),
}

impl From<std::io::Error> for ReadError {
    fn from(e: std::io::Error) -> Self {
        ReadError::Io(e)
    }
}

fn read_request(stream: &TcpStream) -> Result<Request, ReadError> {
    // Bound the head so a client cannot make us buffer without limit.
    let mut reader = BufReader::new(stream.try_clone()?.take(MAX_HEAD_BYTES as u64));
    let mut line = String::new();
    reader.read_line(&mut line)?;
    let mut parts = line.split_whitespace();
    let (Some(method), Some(target)) = (parts.next(), parts.next()) else {
        return Err(ReadError::Bad(400, "malformed request line"));
    };
    let method = method.to_string();
    // Ignore any query string.
    let path = target.split('?').next().unwrap_or(target).to_string();

    let mut content_length: Option<usize> = None;
    let mut chunked = false;
    loop {
        let mut h = String::new();
        if reader.read_line(&mut h)? == 0 {
            return Err(ReadError::Bad(400, "request head too large or truncated"));
        }
        let h = h.trim_end();
        if h.is_empty() {
            break;
        }
        if let Some((name, value)) = h.split_once(':') {
            let value = value.trim();
            if name.eq_ignore_ascii_case("content-length") {
                match value.parse::<usize>() {
                    Ok(n) => content_length = Some(n),
                    Err(_) => return Err(ReadError::Bad(400, "invalid Content-Length")),
                }
            } else if name.eq_ignore_ascii_case("transfer-encoding")
                && value.to_ascii_lowercase().contains("chunked")
            {
                chunked = true;
            }
        }
    }
    if chunked {
        return Err(ReadError::Bad(
            411,
            "chunked request bodies are not supported",
        ));
    }
    let len = content_length.unwrap_or(0);
    if len > MAX_BODY_BYTES {
        return Err(ReadError::Bad(413, "request body too large"));
    }
    // Lift the head limit for the body, which has its own bound.
    reader.get_mut().set_limit(len as u64);
    let mut body = vec![0u8; len];
    reader.read_exact(&mut body)?;
    Ok(Request { method, path, body })
}

fn status_text(status: u16) -> &'static str {
    match status {
        200 => "OK",
        204 => "No Content",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        411 => "Length Required",
        413 => "Payload Too Large",
        500 => "Internal Server Error",
        503 => "Service Unavailable",
        _ => "Error",
    }
}

fn send_raw(stream: &mut TcpStream, status: u16, content_type: &str, body: &[u8]) -> Result<()> {
    let head = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\n\
         Access-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n",
        status,
        status_text(status),
        content_type,
        body.len()
    );
    stream.write_all(head.as_bytes())?;
    stream.write_all(body)?;
    stream.flush()?;
    Ok(())
}

fn send_json(stream: &mut TcpStream, status: u16, value: &Value) -> Result<()> {
    send_raw(
        stream,
        status,
        "application/json",
        value.to_string().as_bytes(),
    )
}

/// Send a pre-serialized JSON document.
fn send_json_str(stream: &mut TcpStream, status: u16, json: &str) -> Result<()> {
    send_raw(stream, status, "application/json", json.as_bytes())
}

fn start_stream(stream: &mut TcpStream, content_type: &str) -> Result<()> {
    let head = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: {}\r\nTransfer-Encoding: chunked\r\n\
         Cache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n",
        content_type
    );
    stream.write_all(head.as_bytes())?;
    Ok(())
}

fn write_chunk(stream: &mut TcpStream, data: &str) -> Result<()> {
    write!(stream, "{:x}\r\n", data.len())?;
    stream.write_all(data.as_bytes())?;
    stream.write_all(b"\r\n")?;
    stream.flush()?;
    Ok(())
}

fn end_stream(stream: &mut TcpStream) -> Result<()> {
    stream.write_all(b"0\r\n\r\n")?;
    stream.flush()?;
    Ok(())
}

/// Error in the shape each API family expects.
fn api_error(openai: bool, kind: &str, message: &str) -> Value {
    if openai {
        json!({"error": {"message": message, "type": kind}})
    } else {
        json!({"error": message})
    }
}

fn handle_connection(stream: &mut TcpStream, state: &Arc<State>) -> Result<()> {
    stream.set_nonblocking(false)?;
    stream.set_read_timeout(Some(READ_TIMEOUT))?;
    stream.set_write_timeout(Some(WRITE_TIMEOUT))?;

    let req = match read_request(stream) {
        Ok(r) => r,
        Err(ReadError::Bad(status, msg)) => {
            return send_json(stream, status, &json!({"error": msg}));
        }
        Err(ReadError::Io(e)) => return Err(e.into()),
    };
    info!("{} {} ({} bytes)", req.method, req.path, req.body.len());

    let openai = req.path.starts_with("/v1/");
    match (req.method.as_str(), req.path.as_str()) {
        ("OPTIONS", _) => {
            stream.write_all(
                b"HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\n\
                  Access-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\n\
                  Access-Control-Allow-Headers: Content-Type, Authorization\r\n\
                  Access-Control-Max-Age: 86400\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
            )?;
            Ok(())
        }
        ("GET", "/") | ("HEAD", "/") => send_json(
            stream,
            200,
            &json!({"status": "ssd-llm is running", "version": env!("CARGO_PKG_VERSION")}),
        ),
        ("GET", "/health") => send_json_str(
            stream,
            200,
            &state.metrics.health_json(&state.model_name, true),
        ),
        ("GET", "/metrics") => send_json_str(
            stream,
            200,
            &state
                .metrics
                .metrics_json(&state.model_name, state.memory_budget),
        ),
        ("GET", "/api/version") => send_json(
            stream,
            200,
            &json!({"version": format!("{}-ssd-llm", env!("CARGO_PKG_VERSION"))}),
        ),
        ("GET", "/api/tags") => handle_tags(stream, state),
        ("GET", "/api/ps") => {
            let gguf = state.engine.gguf();
            let quant = crate::api::ollama_manage::detect_quantization_pub(gguf);
            let body = crate::api::ollama_manage::running_model_json(
                &state.model_name,
                gguf.file_size,
                &quant,
            );
            send_json_str(stream, 200, &body)
        }
        ("POST", "/api/show") => {
            let info = crate::api::ollama_manage::model_info_from_gguf(
                state.engine.gguf(),
                &state.model_name,
                &state.model_path,
            );
            send_json_str(
                stream,
                200,
                &crate::api::ollama_manage::model_info_to_json(&info),
            )
        }
        ("GET", "/v1/models") => send_json(
            stream,
            200,
            &json!({"object": "list", "data": [model_object(state)]}),
        ),
        ("GET", p) if p.starts_with("/v1/models/") => {
            if p["/v1/models/".len()..] == state.model_name {
                send_json(stream, 200, &model_object(state))
            } else {
                send_json(
                    stream,
                    404,
                    &api_error(true, "invalid_request_error", "model not found"),
                )
            }
        }
        ("POST", "/api/pull") | ("POST", "/api/copy") | ("DELETE", "/api/delete") => {
            let body = String::from_utf8_lossy(&req.body);
            let dir = crate::pull::default_model_dir();
            let (status, out) = match req.path.as_str() {
                "/api/pull" => crate::api::ollama_manage::handle_pull(&body, &dir).to_json(),
                "/api/copy" => crate::api::ollama_manage::handle_copy(&body, &dir),
                _ => crate::api::ollama_manage::handle_delete(&body, &dir),
            };
            send_json_str(stream, status, &out)
        }
        ("POST", "/api/generate")
        | ("POST", "/api/chat")
        | ("POST", "/api/embed")
        | ("POST", "/api/embeddings")
        | ("POST", "/v1/chat/completions")
        | ("POST", "/v1/completions")
        | ("POST", "/v1/embeddings") => {
            let body: Value = match serde_json::from_slice(&req.body) {
                Ok(v @ Value::Object(_)) => v,
                Ok(_) => {
                    return send_json(
                        stream,
                        400,
                        &api_error(
                            openai,
                            "invalid_request_error",
                            "body must be a JSON object",
                        ),
                    )
                }
                Err(e) => {
                    return send_json(
                        stream,
                        400,
                        &api_error(
                            openai,
                            "invalid_request_error",
                            &format!("invalid JSON: {}", e),
                        ),
                    )
                }
            };
            state.metrics.record_request_start();
            let started = Instant::now();
            let result = match req.path.as_str() {
                "/api/generate" => ollama_generate(stream, state, &body),
                "/api/chat" => ollama_chat(stream, state, &body),
                "/api/embed" => embeddings(stream, state, &body, EmbedApi::Ollama),
                "/api/embeddings" => embeddings(stream, state, &body, EmbedApi::OllamaLegacy),
                "/v1/chat/completions" => openai_chat(stream, state, &body),
                "/v1/completions" => openai_completion(stream, state, &body),
                _ => embeddings(stream, state, &body, EmbedApi::OpenAi),
            };
            match result {
                Ok(usage) => {
                    state.metrics.record_request_end(
                        started.elapsed().as_secs_f64() * 1e3,
                        usage.prompt as u64,
                        usage.completion as u64,
                    );
                    Ok(())
                }
                Err(HandlerError::BadRequest(msg)) => {
                    state.metrics.record_error();
                    send_json(
                        stream,
                        400,
                        &api_error(openai, "invalid_request_error", &msg),
                    )
                }
                Err(HandlerError::Internal(e)) => {
                    state.metrics.record_error();
                    send_json(
                        stream,
                        500,
                        &api_error(openai, "server_error", &format!("{:#}", e)),
                    )
                }
                // The response was already started; nothing more can be sent.
                Err(HandlerError::Disconnected(e)) => {
                    state.metrics.record_error();
                    Err(e)
                }
            }
        }
        (_, "/api/generate" | "/api/chat" | "/v1/chat/completions" | "/v1/completions") => {
            send_json(
                stream,
                405,
                &api_error(openai, "invalid_request_error", "method not allowed"),
            )
        }
        _ => send_json(
            stream,
            404,
            &api_error(openai, "invalid_request_error", "not found"),
        ),
    }
}

fn model_object(state: &State) -> Value {
    json!({
        "id": state.model_name,
        "object": "model",
        "created": 0,
        "owned_by": "local",
    })
}

fn handle_tags(stream: &mut TcpStream, state: &State) -> Result<()> {
    let gguf = state.engine.gguf();
    let quant = crate::api::ollama_manage::detect_quantization_pub(gguf);
    send_json(
        stream,
        200,
        &json!({"models": [{
            "name": state.model_name,
            "model": state.model_name,
            "size": gguf.file_size,
            "digest": "",
            "details": {
                "format": "gguf",
                "family": gguf.architecture(),
                "quantization_level": quant,
            },
        }]}),
    )
}

// ---- request parsing ---------------------------------------------------------

#[derive(Default, Clone, Copy)]
struct Usage {
    prompt: usize,
    completion: usize,
}

enum HandlerError {
    BadRequest(String),
    Internal(anyhow::Error),
    /// The client went away mid-stream.
    Disconnected(anyhow::Error),
}

type HandlerResult = Result<Usage, HandlerError>;

fn bad(msg: impl Into<String>) -> HandlerError {
    HandlerError::BadRequest(msg.into())
}

fn internal(e: anyhow::Error) -> HandlerError {
    HandlerError::Internal(e)
}

fn disconnected(e: anyhow::Error) -> HandlerError {
    HandlerError::Disconnected(e)
}

/// `stop` may be a string or an array of strings.
fn parse_stop(v: Option<&Value>) -> Vec<String> {
    match v {
        Some(Value::String(s)) if !s.is_empty() => vec![s.clone()],
        Some(Value::Array(a)) => a
            .iter()
            .filter_map(|x| x.as_str())
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .collect(),
        _ => Vec::new(),
    }
}

/// Ollama `num_predict`: -1 = no limit, -2 = fill the context.
fn limit_from_i64(n: i64, default: usize) -> usize {
    if n < 0 {
        usize::MAX
    } else if n == 0 {
        default
    } else {
        n as usize
    }
}

fn f32_of(v: &Value, key: &str) -> Option<f32> {
    v.get(key).and_then(Value::as_f64).map(|x| x as f32)
}

fn i64_of(v: &Value, key: &str) -> Option<i64> {
    v.get(key)
        .and_then(|x| x.as_i64().or_else(|| x.as_f64().map(|f| f as i64)))
}

/// Sampling settings from an Ollama request: `options` first, then the same
/// keys at the top level (accepted for compatibility with older clients).
fn ollama_config(body: &Value) -> InferenceConfig {
    let empty = json!({});
    let opts = body
        .get("options")
        .filter(|o| o.is_object())
        .unwrap_or(&empty);
    let f = |k: &str| f32_of(opts, k).or_else(|| f32_of(body, k));
    let i = |k: &str| i64_of(opts, k).or_else(|| i64_of(body, k));
    let d = InferenceConfig::default();
    InferenceConfig {
        temperature: f("temperature").unwrap_or(0.8),
        top_k: i("top_k").map(|n| n.max(1) as usize).unwrap_or(d.top_k),
        top_p: f("top_p").unwrap_or(d.top_p),
        max_tokens: i("num_predict")
            .map(|n| limit_from_i64(n, usize::MAX))
            .unwrap_or(usize::MAX),
        stop_sequences: parse_stop(opts.get("stop").or_else(|| body.get("stop"))),
        repetition_penalty: f("repeat_penalty")
            .or_else(|| f("repetition_penalty"))
            .unwrap_or(1.0),
        frequency_penalty: f("frequency_penalty").unwrap_or(0.0),
        presence_penalty: f("presence_penalty").unwrap_or(0.0),
        tfs_z: f("tfs_z").unwrap_or(0.0),
        mirostat: i("mirostat").map(|n| n.clamp(0, 2) as u8).unwrap_or(0),
        mirostat_tau: f("mirostat_tau").unwrap_or(5.0),
        mirostat_eta: f("mirostat_eta").unwrap_or(0.1),
        grammar: body
            .get("grammar")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string(),
        min_p: f("min_p").unwrap_or(0.0),
        seed: i("seed").filter(|&s| s >= 0).map(|s| s as u64),
    }
}

fn openai_config(body: &Value) -> InferenceConfig {
    let d = InferenceConfig::default();
    InferenceConfig {
        temperature: f32_of(body, "temperature").unwrap_or(1.0),
        top_k: i64_of(body, "top_k")
            .map(|n| n.max(1) as usize)
            .unwrap_or(d.top_k),
        top_p: f32_of(body, "top_p").unwrap_or(1.0),
        max_tokens: i64_of(body, "max_completion_tokens")
            .or_else(|| i64_of(body, "max_tokens"))
            .map(|n| limit_from_i64(n, usize::MAX))
            .unwrap_or(usize::MAX),
        stop_sequences: parse_stop(body.get("stop")),
        repetition_penalty: f32_of(body, "repetition_penalty").unwrap_or(1.0),
        frequency_penalty: f32_of(body, "frequency_penalty").unwrap_or(0.0),
        presence_penalty: f32_of(body, "presence_penalty").unwrap_or(0.0),
        grammar: body
            .get("grammar")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string(),
        min_p: f32_of(body, "min_p").unwrap_or(0.0),
        seed: i64_of(body, "seed").filter(|&s| s >= 0).map(|s| s as u64),
        ..d
    }
}

/// Message content is a string, or (OpenAI) an array of typed parts.
fn content_text(v: Option<&Value>) -> String {
    match v {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => parts
            .iter()
            .filter_map(|p| match p {
                Value::String(s) => Some(s.as_str()),
                Value::Object(_) => p.get("text").and_then(Value::as_str),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join(""),
        _ => String::new(),
    }
}

fn parse_messages(body: &Value) -> Result<Vec<ChatMessage>, HandlerError> {
    let arr = body
        .get("messages")
        .and_then(Value::as_array)
        .ok_or_else(|| bad("'messages' must be an array"))?;
    let mut out = Vec::with_capacity(arr.len());
    for m in arr {
        let role = m
            .get("role")
            .and_then(Value::as_str)
            .ok_or_else(|| bad("every message needs a 'role'"))?;
        let role = match role {
            "system" | "developer" => Role::System,
            "user" => Role::User,
            "assistant" => Role::Assistant,
            "tool" | "function" => Role::Tool,
            other => return Err(bad(format!("unknown message role '{}'", other))),
        };
        let mut content = content_text(m.get("content"));
        // An assistant turn that only called tools has no text; keep the call
        // visible to the model as text.
        if content.is_empty() {
            if let Some(calls) = m.get("tool_calls") {
                content = calls.to_string();
            }
        }
        out.push(ChatMessage { role, content });
    }
    if out.is_empty() {
        return Err(bad("'messages' must not be empty"));
    }
    Ok(out)
}

/// Wants JSON output: Ollama `format: "json"` / schema object, or OpenAI
/// `response_format: {type: "json_object" | "json_schema"}`.
fn wants_json(body: &Value) -> bool {
    match body.get("format") {
        Some(Value::String(s)) if s == "json" => return true,
        Some(Value::Object(_)) => return true,
        _ => {}
    }
    matches!(
        body.get("response_format")
            .and_then(|r| r.get("type"))
            .and_then(Value::as_str),
        Some("json_object") | Some("json_schema")
    )
}

/// Pull the first complete JSON value out of model output. JSON mode is
/// best-effort: output is not grammar-constrained.
fn extract_json_from_output(text: &str) -> String {
    let trimmed = text.trim();
    if serde_json::from_str::<Value>(trimmed).is_ok() {
        return trimmed.to_string();
    }
    for (start, _) in trimmed.match_indices(['{', '[']) {
        let mut de = serde_json::Deserializer::from_str(&trimmed[start..]).into_iter::<Value>();
        if let Some(Ok(_)) = de.next() {
            let end = start + de.byte_offset();
            return trimmed[start..end].to_string();
        }
    }
    json!({ "response": trimmed }).to_string()
}

fn now_rfc3339() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0) as i64;
    let days = secs.div_euclid(86_400);
    let tod = secs.rem_euclid(86_400);
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!(
        "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}Z",
        y,
        m,
        d,
        tod / 3600,
        tod % 3600 / 60,
        tod % 60
    )
}

fn unix_timestamp() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

// ---- generation --------------------------------------------------------------

struct Completion {
    text: String,
    finish: FinishReason,
    prompt_tokens: usize,
    completion_tokens: usize,
    prompt_secs: f64,
    decode_secs: f64,
}

/// Run a generation, handing each piece of text to `on_text`. A failing
/// callback (client disconnected) stops generation.
fn run_generation(
    state: &State,
    prompt: &str,
    config: &InferenceConfig,
    mut on_text: impl FnMut(&str) -> Result<()>,
) -> Result<Completion, HandlerError> {
    let engine = &state.engine;
    let tokens = engine.tokenizer().encode(prompt);
    if tokens.is_empty() {
        return Err(bad("prompt is empty"));
    }
    if tokens.len() >= engine.params().n_ctx {
        return Err(bad(format!(
            "prompt has {} tokens but the model's context size is {}",
            tokens.len(),
            engine.params().n_ctx
        )));
    }
    if !config.grammar.is_empty() {
        crate::inference::grammar::parse_grammar(&config.grammar)
            .map_err(|e| bad(format!("invalid grammar: {}", e)))?;
    }

    let mut session = state.session();
    let mut gen =
        StreamingGenerator::from_tokens(engine, &mut session, &tokens, config).map_err(internal)?;
    let mut text = String::new();
    while let Some(piece) = gen.next_token().map_err(internal)? {
        if piece.is_empty() {
            continue;
        }
        text.push_str(&piece);
        on_text(&piece).map_err(disconnected)?;
    }
    Ok(Completion {
        text,
        finish: gen.finish_reason(),
        prompt_tokens: gen.prompt_tokens,
        completion_tokens: gen.generated(),
        prompt_secs: gen.prompt_secs,
        decode_secs: gen.decode_secs(),
    })
}

fn ns(secs: f64) -> u64 {
    (secs * 1e9) as u64
}

fn ollama_final_stats(c: &Completion, total: Duration) -> Value {
    json!({
        "done": true,
        "done_reason": c.finish.as_str(),
        "total_duration": total.as_nanos() as u64,
        "load_duration": 0,
        "prompt_eval_count": c.prompt_tokens,
        "prompt_eval_duration": ns(c.prompt_secs),
        "eval_count": c.completion_tokens,
        "eval_duration": ns(c.decode_secs),
    })
}

fn merge(mut a: Value, b: Value) -> Value {
    if let (Some(a), Value::Object(b)) = (a.as_object_mut(), b) {
        a.extend(b);
    }
    a
}

/// The prompt for a chat: the model's template when it has one.
fn chat_prompt(state: &State, messages: &[ChatMessage]) -> (String, Vec<String>) {
    let rendered = apply_chat_template(&state.engine, messages, &state.model_name);
    (rendered.prompt, rendered.stop_sequences)
}

fn ollama_generate(stream: &mut TcpStream, state: &State, body: &Value) -> HandlerResult {
    let prompt = body
        .get("prompt")
        .and_then(Value::as_str)
        .ok_or_else(|| bad("'prompt' is required"))?;
    let raw = body.get("raw").and_then(Value::as_bool).unwrap_or(false);
    let system = body.get("system").and_then(Value::as_str);
    let streaming = body.get("stream").and_then(Value::as_bool).unwrap_or(true);
    let json_mode = wants_json(body);
    let mut config = ollama_config(body);

    // Like Ollama, wrap the prompt in the model's chat template unless the
    // caller asks for raw mode. Models without a template get the raw prompt.
    let has_template = state
        .engine
        .gguf()
        .get_str("tokenizer.chat_template")
        .is_some();
    let full_prompt = if raw || !has_template {
        match system {
            Some(s) if !raw => format!("{}\n\n{}", s, prompt),
            _ => prompt.to_string(),
        }
    } else {
        let mut messages = Vec::new();
        if let Some(s) = system {
            messages.push(ChatMessage {
                role: Role::System,
                content: s.to_string(),
            });
        }
        messages.push(ChatMessage {
            role: Role::User,
            content: prompt.to_string(),
        });
        let (p, stops) = chat_prompt(state, &messages);
        config.stop_sequences.extend(stops);
        p
    };

    let started = Instant::now();
    let model = state.model_name.clone();
    if streaming && !json_mode {
        start_stream(stream, "application/x-ndjson").map_err(internal)?;
        let c = run_generation(state, &full_prompt, &config, |piece| {
            let line = json!({
                "model": model, "created_at": now_rfc3339(), "response": piece, "done": false
            });
            write_chunk(stream, &format!("{}\n", line))
        });
        let c = match c {
            Ok(c) => c,
            // Headers are out; report the failure in-band and stop.
            Err(HandlerError::BadRequest(m)) => {
                let _ = write_chunk(stream, &format!("{}\n", json!({"error": m})));
                let _ = end_stream(stream);
                return Ok(Usage::default());
            }
            Err(HandlerError::Internal(e)) => {
                let _ = write_chunk(
                    stream,
                    &format!("{}\n", json!({"error": format!("{:#}", e)})),
                );
                let _ = end_stream(stream);
                return Ok(Usage::default());
            }
            Err(e) => return Err(e),
        };
        let last = merge(
            json!({"model": model, "created_at": now_rfc3339(), "response": ""}),
            ollama_final_stats(&c, started.elapsed()),
        );
        write_chunk(stream, &format!("{}\n", last)).map_err(disconnected)?;
        end_stream(stream).map_err(disconnected)?;
        return Ok(Usage {
            prompt: c.prompt_tokens,
            completion: c.completion_tokens,
        });
    }

    let c = run_generation(state, &full_prompt, &config, |_| Ok(()))?;
    let text = if json_mode {
        extract_json_from_output(&c.text)
    } else {
        c.text.clone()
    };
    let resp = merge(
        json!({"model": model, "created_at": now_rfc3339(), "response": text}),
        ollama_final_stats(&c, started.elapsed()),
    );
    send_json(stream, 200, &resp).map_err(disconnected)?;
    Ok(Usage {
        prompt: c.prompt_tokens,
        completion: c.completion_tokens,
    })
}

fn ollama_chat(stream: &mut TcpStream, state: &State, body: &Value) -> HandlerResult {
    let messages = parse_messages(body)?;
    let streaming = body.get("stream").and_then(Value::as_bool).unwrap_or(true);
    let json_mode = wants_json(body);
    let mut config = ollama_config(body);
    let (prompt, stops) = chat_prompt(state, &messages);
    config.stop_sequences.extend(stops);

    let started = Instant::now();
    let model = state.model_name.clone();
    if streaming && !json_mode {
        start_stream(stream, "application/x-ndjson").map_err(internal)?;
        let c = run_generation(state, &prompt, &config, |piece| {
            let line = json!({
                "model": model,
                "created_at": now_rfc3339(),
                "message": {"role": "assistant", "content": piece},
                "done": false,
            });
            write_chunk(stream, &format!("{}\n", line))
        });
        let c = match c {
            Ok(c) => c,
            Err(HandlerError::BadRequest(m)) => {
                let _ = write_chunk(stream, &format!("{}\n", json!({"error": m})));
                let _ = end_stream(stream);
                return Ok(Usage::default());
            }
            Err(HandlerError::Internal(e)) => {
                let _ = write_chunk(
                    stream,
                    &format!("{}\n", json!({"error": format!("{:#}", e)})),
                );
                let _ = end_stream(stream);
                return Ok(Usage::default());
            }
            Err(e) => return Err(e),
        };
        let last = merge(
            json!({
                "model": model,
                "created_at": now_rfc3339(),
                "message": {"role": "assistant", "content": ""},
            }),
            ollama_final_stats(&c, started.elapsed()),
        );
        write_chunk(stream, &format!("{}\n", last)).map_err(disconnected)?;
        end_stream(stream).map_err(disconnected)?;
        return Ok(Usage {
            prompt: c.prompt_tokens,
            completion: c.completion_tokens,
        });
    }

    let c = run_generation(state, &prompt, &config, |_| Ok(()))?;
    let text = if json_mode {
        extract_json_from_output(&c.text)
    } else {
        c.text.clone()
    };
    let resp = merge(
        json!({
            "model": model,
            "created_at": now_rfc3339(),
            "message": {"role": "assistant", "content": text},
        }),
        ollama_final_stats(&c, started.elapsed()),
    );
    send_json(stream, 200, &resp).map_err(disconnected)?;
    Ok(Usage {
        prompt: c.prompt_tokens,
        completion: c.completion_tokens,
    })
}

fn usage_json(c: &Completion) -> Value {
    json!({
        "prompt_tokens": c.prompt_tokens,
        "completion_tokens": c.completion_tokens,
        "total_tokens": c.prompt_tokens + c.completion_tokens,
    })
}

fn sse(stream: &mut TcpStream, value: &Value) -> Result<()> {
    write_chunk(stream, &format!("data: {}\n\n", value))
}

fn openai_chat(stream: &mut TcpStream, state: &State, body: &Value) -> HandlerResult {
    use crate::inference::tool_use::{
        extract_tool_calls, format_tools_prompt, has_tool_calls, parse_tools, validate_tool_call,
        ToolChoice,
    };

    let mut messages = parse_messages(body)?;
    let streaming = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let include_usage = body
        .get("stream_options")
        .and_then(|o| o.get("include_usage"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let json_mode = wants_json(body);
    let mut config = openai_config(body);

    // Tools are described to the model in the system message; calls are
    // recognised in its output afterwards.
    let tools = body.get("tools").map(parse_tools).unwrap_or_default();
    let tool_choice = body
        .get("tool_choice")
        .map(ToolChoice::from_json)
        .unwrap_or(if tools.is_empty() {
            ToolChoice::None
        } else {
            ToolChoice::Auto
        });
    let tools_active = !tools.is_empty() && !matches!(tool_choice, ToolChoice::None);
    if tools_active {
        let section = format_tools_prompt(&tools, &tool_choice);
        match messages.first_mut() {
            Some(m) if m.role == Role::System => m.content.push_str(&section),
            _ => messages.insert(
                0,
                ChatMessage {
                    role: Role::System,
                    content: section.trim_start().to_string(),
                },
            ),
        }
    }

    let (prompt, stops) = chat_prompt(state, &messages);
    config.stop_sequences.extend(stops);

    let id = format!("chatcmpl-{:x}", unix_timestamp());
    let created = unix_timestamp();
    let model = state.model_name.clone();
    let chunk = |delta: Value, finish: Option<&str>| {
        json!({
            "id": id, "object": "chat.completion.chunk", "created": created, "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        })
    };

    // With tools or JSON mode the whole output must be seen before it can be
    // classified, so those responses are produced in one piece.
    let buffered = tools_active || json_mode;

    if streaming {
        start_stream(stream, "text/event-stream").map_err(internal)?;
        sse(
            stream,
            &chunk(json!({"role": "assistant", "content": ""}), None),
        )
        .map_err(disconnected)?;
        let result = run_generation(state, &prompt, &config, |piece| {
            if buffered {
                Ok(())
            } else {
                sse(stream, &chunk(json!({"content": piece}), None))
            }
        });
        let c = match result {
            Ok(c) => c,
            Err(HandlerError::Disconnected(e)) => return Err(HandlerError::Disconnected(e)),
            Err(HandlerError::BadRequest(m)) => {
                let _ = sse(stream, &api_error(true, "invalid_request_error", &m));
                let _ = end_stream(stream);
                return Ok(Usage::default());
            }
            Err(HandlerError::Internal(e)) => {
                let _ = sse(
                    stream,
                    &api_error(true, "server_error", &format!("{:#}", e)),
                );
                let _ = end_stream(stream);
                return Ok(Usage::default());
            }
        };

        let mut finish = c.finish.as_str();
        if buffered {
            let calls: Vec<_> = if tools_active && has_tool_calls(&c.text) {
                extract_tool_calls(&c.text)
                    .into_iter()
                    .filter(|call| validate_tool_call(call, &tools).is_ok())
                    .collect()
            } else {
                Vec::new()
            };
            if calls.is_empty() {
                let text = if json_mode {
                    extract_json_from_output(&c.text)
                } else {
                    c.text.clone()
                };
                sse(stream, &chunk(json!({"content": text}), None)).map_err(disconnected)?;
            } else {
                let tool_calls: Vec<Value> = calls
                    .iter()
                    .enumerate()
                    .map(|(i, call)| {
                        json!({
                            "index": i, "id": call.id, "type": "function",
                            "function": {
                                "name": call.name,
                                "arguments": call.arguments.to_string(),
                            },
                        })
                    })
                    .collect();
                sse(stream, &chunk(json!({"tool_calls": tool_calls}), None))
                    .map_err(disconnected)?;
                finish = "tool_calls";
            }
        }
        sse(stream, &chunk(json!({}), Some(finish))).map_err(disconnected)?;
        if include_usage {
            sse(
                stream,
                &json!({
                    "id": id, "object": "chat.completion.chunk", "created": created,
                    "model": model, "choices": [], "usage": usage_json(&c),
                }),
            )
            .map_err(disconnected)?;
        }
        write_chunk(stream, "data: [DONE]\n\n").map_err(disconnected)?;
        end_stream(stream).map_err(disconnected)?;
        return Ok(Usage {
            prompt: c.prompt_tokens,
            completion: c.completion_tokens,
        });
    }

    let c = run_generation(state, &prompt, &config, |_| Ok(()))?;
    let calls: Vec<_> = if tools_active && has_tool_calls(&c.text) {
        extract_tool_calls(&c.text)
            .into_iter()
            .filter(|call| validate_tool_call(call, &tools).is_ok())
            .collect()
    } else {
        Vec::new()
    };
    let (message, finish) = if calls.is_empty() {
        let text = if json_mode {
            extract_json_from_output(&c.text)
        } else {
            c.text.clone()
        };
        (
            json!({"role": "assistant", "content": text}),
            c.finish.as_str(),
        )
    } else {
        let tool_calls: Vec<Value> = calls
            .iter()
            .map(|call| {
                json!({
                    "id": call.id, "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": call.arguments.to_string(),
                    },
                })
            })
            .collect();
        (
            json!({"role": "assistant", "content": Value::Null, "tool_calls": tool_calls}),
            "tool_calls",
        )
    };
    let resp = json!({
        "id": id, "object": "chat.completion", "created": created, "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        "usage": usage_json(&c),
    });
    send_json(stream, 200, &resp).map_err(disconnected)?;
    Ok(Usage {
        prompt: c.prompt_tokens,
        completion: c.completion_tokens,
    })
}

fn openai_completion(stream: &mut TcpStream, state: &State, body: &Value) -> HandlerResult {
    let prompt = match body.get("prompt") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(a)) if a.len() == 1 && a[0].is_string() => {
            a[0].as_str().unwrap_or("").to_string()
        }
        Some(Value::Array(_)) => {
            return Err(bad("only a single string prompt is supported"));
        }
        _ => return Err(bad("'prompt' is required")),
    };
    let streaming = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let mut config = openai_config(body);
    // The completions API defaults to a short completion.
    if body.get("max_tokens").is_none() && body.get("max_completion_tokens").is_none() {
        config.max_tokens = 16;
    }

    let id = format!("cmpl-{:x}", unix_timestamp());
    let created = unix_timestamp();
    let model = state.model_name.clone();

    if streaming {
        start_stream(stream, "text/event-stream").map_err(internal)?;
        let result = run_generation(state, &prompt, &config, |piece| {
            sse(
                stream,
                &json!({
                    "id": id, "object": "text_completion", "created": created, "model": model,
                    "choices": [{"index": 0, "text": piece, "finish_reason": Value::Null}],
                }),
            )
        });
        let c = match result {
            Ok(c) => c,
            Err(HandlerError::Disconnected(e)) => return Err(HandlerError::Disconnected(e)),
            Err(HandlerError::BadRequest(m)) => {
                let _ = sse(stream, &api_error(true, "invalid_request_error", &m));
                let _ = end_stream(stream);
                return Ok(Usage::default());
            }
            Err(HandlerError::Internal(e)) => {
                let _ = sse(
                    stream,
                    &api_error(true, "server_error", &format!("{:#}", e)),
                );
                let _ = end_stream(stream);
                return Ok(Usage::default());
            }
        };
        sse(
            stream,
            &json!({
                "id": id, "object": "text_completion", "created": created, "model": model,
                "choices": [{"index": 0, "text": "", "finish_reason": c.finish.as_str()}],
                "usage": usage_json(&c),
            }),
        )
        .map_err(disconnected)?;
        write_chunk(stream, "data: [DONE]\n\n").map_err(disconnected)?;
        end_stream(stream).map_err(disconnected)?;
        return Ok(Usage {
            prompt: c.prompt_tokens,
            completion: c.completion_tokens,
        });
    }

    let c = run_generation(state, &prompt, &config, |_| Ok(()))?;
    let resp = json!({
        "id": id, "object": "text_completion", "created": created, "model": model,
        "choices": [{"index": 0, "text": c.text, "finish_reason": c.finish.as_str()}],
        "usage": usage_json(&c),
    });
    send_json(stream, 200, &resp).map_err(disconnected)?;
    Ok(Usage {
        prompt: c.prompt_tokens,
        completion: c.completion_tokens,
    })
}

#[derive(Clone, Copy, PartialEq)]
enum EmbedApi {
    /// POST /api/embed: `input` string or array → `embeddings`
    Ollama,
    /// POST /api/embeddings: `prompt` → `embedding`
    OllamaLegacy,
    /// POST /v1/embeddings
    OpenAi,
}

fn embedding_inputs(body: &Value, api: EmbedApi) -> Result<Vec<String>, HandlerError> {
    let key = if api == EmbedApi::OllamaLegacy {
        "prompt"
    } else {
        "input"
    };
    let inputs: Vec<String> = match body.get(key) {
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(a)) => {
            let mut v = Vec::with_capacity(a.len());
            for item in a {
                match item.as_str() {
                    Some(s) => v.push(s.to_string()),
                    None => return Err(bad(format!("'{}' must contain only strings", key))),
                }
            }
            v
        }
        _ => {
            return Err(bad(format!(
                "'{}' is required (string or array of strings)",
                key
            )))
        }
    };
    if inputs.is_empty() || inputs.iter().any(|s| s.is_empty()) {
        return Err(bad(format!("'{}' must not be empty", key)));
    }
    Ok(inputs)
}

fn embeddings(stream: &mut TcpStream, state: &State, body: &Value, api: EmbedApi) -> HandlerResult {
    let inputs = embedding_inputs(body, api)?;
    let n_ctx = state.engine.params().n_ctx;
    let started = Instant::now();
    let mut vectors = Vec::with_capacity(inputs.len());
    let mut total_tokens = 0usize;
    {
        // Embedding runs compete with generation for the same cores.
        let _guard = state.session();
        for input in &inputs {
            let n = state.engine.tokenizer().encode(input).len();
            if n == 0 || n > n_ctx {
                return Err(bad(format!(
                    "input has {} tokens; it must have between 1 and {}",
                    n, n_ctx
                )));
            }
            let r = transformer::embed(&state.engine, input, true).map_err(internal)?;
            total_tokens += r.prompt_tokens;
            vectors.push(r.embedding);
        }
    }
    let resp = match api {
        EmbedApi::Ollama => json!({
            "model": state.model_name,
            "embeddings": vectors,
            "total_duration": started.elapsed().as_nanos() as u64,
            "load_duration": 0,
            "prompt_eval_count": total_tokens,
        }),
        EmbedApi::OllamaLegacy => json!({ "embedding": vectors.first() }),
        EmbedApi::OpenAi => json!({
            "object": "list",
            "model": state.model_name,
            "data": vectors.iter().enumerate().map(|(i, v)| json!({
                "object": "embedding", "index": i, "embedding": v,
            })).collect::<Vec<_>>(),
            "usage": {"prompt_tokens": total_tokens, "total_tokens": total_tokens},
        }),
    };
    send_json(stream, 200, &resp).map_err(disconnected)?;
    Ok(Usage {
        prompt: total_tokens,
        completion: 0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stop_accepts_string_or_array() {
        assert_eq!(parse_stop(Some(&json!("END"))), vec!["END"]);
        assert_eq!(parse_stop(Some(&json!(["a", "", "b"]))), vec!["a", "b"]);
        assert!(parse_stop(Some(&json!(5))).is_empty());
        assert!(parse_stop(None).is_empty());
    }

    #[test]
    fn num_predict_minus_one_means_unlimited() {
        let c = ollama_config(&json!({"options": {"num_predict": -1}}));
        assert_eq!(c.max_tokens, usize::MAX);
        let c = ollama_config(&json!({"options": {"num_predict": 7}}));
        assert_eq!(c.max_tokens, 7);
    }

    #[test]
    fn ollama_options_are_read_from_options_object() {
        let c = ollama_config(&json!({
            "prompt": "the options key \"temperature\": 9 appears in text",
            "options": {"temperature": 0.25, "top_k": 5, "stop": ["x"], "seed": 3,
                        "repeat_penalty": 1.3},
        }));
        assert!((c.temperature - 0.25).abs() < 1e-6);
        assert_eq!(c.top_k, 5);
        assert_eq!(c.stop_sequences, vec!["x"]);
        assert_eq!(c.seed, Some(3));
        assert!((c.repetition_penalty - 1.3).abs() < 1e-6);
    }

    #[test]
    fn openai_config_reads_limits_and_stop() {
        let c = openai_config(&json!({"max_tokens": 12, "stop": "\n", "temperature": 0}));
        assert_eq!(c.max_tokens, 12);
        assert_eq!(c.stop_sequences, vec!["\n"]);
        assert_eq!(c.temperature, 0.0);
        let c = openai_config(&json!({"max_completion_tokens": 3, "max_tokens": 12}));
        assert_eq!(c.max_tokens, 3);
    }

    #[test]
    fn messages_keep_history_and_escapes() {
        let body = json!({"messages": [
            {"role": "system", "content": "Say \"hi\"\n"},
            {"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]},
            {"role": "assistant", "content": "c"},
            {"role": "user", "content": "d"},
        ]});
        let Ok(m) = parse_messages(&body) else {
            panic!("messages should parse");
        };
        assert_eq!(m.len(), 4);
        assert_eq!(m[0].content, "Say \"hi\"\n");
        assert_eq!(m[1].content, "ab");
        assert_eq!(m[3].role, Role::User);
    }

    #[test]
    fn bad_messages_are_rejected() {
        assert!(parse_messages(&json!({})).is_err());
        assert!(parse_messages(&json!({"messages": []})).is_err());
        assert!(parse_messages(&json!({"messages": [{"content": "x"}]})).is_err());
        assert!(
            parse_messages(&json!({"messages": [{"role": "wizard", "content": "x"}]})).is_err()
        );
    }

    #[test]
    fn json_is_extracted_from_chatty_output() {
        assert_eq!(extract_json_from_output(" {\"a\": 1} "), "{\"a\": 1}");
        assert_eq!(
            extract_json_from_output("Sure! {\"a\": [1, 2]} hope that helps"),
            "{\"a\": [1, 2]}"
        );
        assert_eq!(
            extract_json_from_output("no json"),
            "{\"response\":\"no json\"}"
        );
    }

    #[test]
    fn json_mode_detection() {
        assert!(wants_json(&json!({"format": "json"})));
        assert!(wants_json(
            &json!({"response_format": {"type": "json_object"}})
        ));
        assert!(!wants_json(&json!({"response_format": {"type": "text"}})));
        assert!(!wants_json(&json!({})));
    }

    #[test]
    fn timestamps_are_rfc3339() {
        let t = now_rfc3339();
        assert_eq!(t.len(), 20);
        assert!(t.ends_with('Z'));
    }
}
