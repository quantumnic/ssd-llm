//! Chat template system for formatting multi-turn conversations
//!
//! Supports auto-detection from GGUF metadata and common model families:
//! - ChatML (Qwen, Yi, OpenHermes, etc.)
//! - Llama 2 (Meta Llama 2 chat)
//! - Llama 3 (Meta Llama 3/3.1 Instruct)
//! - Mistral/Mixtral ([INST] format)
//! - Gemma (Google Gemma Instruct)
//! - Phi-3 (<|user|> format)
//! - Zephyr (same as ChatML with system handled separately)
//! - Raw (no template, just concatenate content)

use crate::api::openai::{ChatMessage, Role};

/// Known chat template formats
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ChatTemplateFormat {
    /// `<|im_start|>role\ncontent<|im_end|>`
    ChatML,
    /// `[INST] <<SYS>>\nsystem\n<</SYS>>\n\nuser [/INST] assistant`
    Llama2,
    /// `<|start_header_id|>role<|end_header_id|>\n\ncontent<|eot_id|>`
    Llama3,
    /// `[INST] user [/INST] assistant</s>`
    Mistral,
    /// `<start_of_turn>role\ncontent<end_of_turn>`
    Gemma,
    /// `<|user|>\ncontent<|end|>\n<|assistant|>\n`
    Phi3,
    /// No template — just concatenate message content
    Raw,
}

impl ChatTemplateFormat {
    /// Try to detect template format from GGUF metadata chat_template string
    pub fn from_gguf_template(template: &str) -> Self {
        let t = template.to_lowercase();
        if t.contains("<|im_start|>") {
            ChatTemplateFormat::ChatML
        } else if t.contains("<|start_header_id|>") {
            ChatTemplateFormat::Llama3
        } else if t.contains("<<sys>>") {
            ChatTemplateFormat::Llama2
        } else if t.contains("[inst]") {
            ChatTemplateFormat::Mistral
        } else if t.contains("<start_of_turn>") {
            ChatTemplateFormat::Gemma
        } else if t.contains("<|user|>") {
            ChatTemplateFormat::Phi3
        } else {
            ChatTemplateFormat::ChatML // default fallback
        }
    }

    /// Try to detect from model name/path
    pub fn from_model_name(name: &str) -> Self {
        let n = name.to_lowercase();
        if n.contains("llama-3") || n.contains("llama3") {
            ChatTemplateFormat::Llama3
        } else if n.contains("llama-2") || n.contains("llama2") {
            ChatTemplateFormat::Llama2
        } else if n.contains("mistral") || n.contains("mixtral") {
            ChatTemplateFormat::Mistral
        } else if n.contains("gemma") {
            ChatTemplateFormat::Gemma
        } else if n.contains("phi-3") || n.contains("phi3") {
            ChatTemplateFormat::Phi3
        } else {
            // ChatML is a safe default (also used by Qwen, Yi, OpenHermes)
            ChatTemplateFormat::ChatML
        }
    }

    /// Get the stop sequences for this template format
    pub fn stop_sequences(&self) -> Vec<String> {
        match self {
            ChatTemplateFormat::ChatML => vec!["<|im_end|>".to_string()],
            ChatTemplateFormat::Llama2 => vec!["</s>".to_string()],
            ChatTemplateFormat::Llama3 => vec!["<|eot_id|>".to_string()],
            ChatTemplateFormat::Mistral => vec!["</s>".to_string()],
            ChatTemplateFormat::Gemma => vec!["<end_of_turn>".to_string()],
            ChatTemplateFormat::Phi3 => vec!["<|end|>".to_string()],
            ChatTemplateFormat::Raw => vec![],
        }
    }
}

/// A prompt ready for tokenization, plus the text markers that end a turn.
#[derive(Debug, Clone)]
pub struct RenderedChat {
    pub prompt: String,
    /// Stop sequences for the fallback templates. Empty when the model's own
    /// template was used: its end-of-turn tokens stop generation by id.
    pub stop_sequences: Vec<String>,
    /// Whether the model's own Jinja template produced the prompt
    pub used_model_template: bool,
}

/// Render the Jinja chat template stored in GGUF metadata
/// (`tokenizer.chat_template`), the same way Hugging Face `transformers` and
/// llama.cpp do.
pub fn render_jinja_template(
    template: &str,
    messages: &[ChatMessage],
    add_generation_prompt: bool,
    bos_token: &str,
    eos_token: &str,
) -> anyhow::Result<String> {
    use minijinja::{context, Environment, Error, ErrorKind};

    let mut env = Environment::new();
    // Same whitespace settings as transformers' chat template environment.
    env.set_trim_blocks(true);
    env.set_lstrip_blocks(true);
    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    env.add_function("raise_exception", |msg: String| -> Result<String, Error> {
        Err(Error::new(ErrorKind::InvalidOperation, msg))
    });
    env.add_function("strftime_now", |format: String| -> String {
        strftime_now(&format)
    });

    let msgs: Vec<serde_json::Value> = messages
        .iter()
        .map(|m| serde_json::json!({ "role": m.role.as_str(), "content": m.content }))
        .collect();
    let rendered = env
        .render_str(
            template,
            context! {
                messages => msgs,
                add_generation_prompt => add_generation_prompt,
                bos_token => bos_token,
                eos_token => eos_token,
            },
        )
        .map_err(|e| anyhow::anyhow!("chat template failed: {:#}", e))?;
    Ok(rendered)
}

/// Minimal `strftime` for templates that print today's date. Supports the
/// directives chat templates use (`%d %b %Y`, `%Y-%m-%d`, `%B`, `%H:%M`...).
fn strftime_now(format: &str) -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0) as i64;
    let days = secs.div_euclid(86_400);
    let tod = secs.rem_euclid(86_400);
    // Civil-from-days (Howard Hinnant's algorithm), UTC.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    const MONTHS: [&str; 12] = [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ];
    let month = MONTHS[(m - 1) as usize];
    let mut out = String::new();
    let mut chars = format.chars();
    while let Some(c) = chars.next() {
        if c != '%' {
            out.push(c);
            continue;
        }
        match chars.next() {
            Some('Y') => out.push_str(&y.to_string()),
            Some('m') => out.push_str(&format!("{:02}", m)),
            Some('d') => out.push_str(&format!("{:02}", d)),
            Some('B') => out.push_str(month),
            Some('b') => out.push_str(&month[..3]),
            Some('H') => out.push_str(&format!("{:02}", tod / 3600)),
            Some('M') => out.push_str(&format!("{:02}", tod % 3600 / 60)),
            Some('S') => out.push_str(&format!("{:02}", tod % 60)),
            Some('%') => out.push('%'),
            Some(other) => {
                out.push('%');
                out.push(other);
            }
            None => out.push('%'),
        }
    }
    out
}

/// Build the prompt for a conversation.
///
/// Uses the model's own `tokenizer.chat_template` when present. If the model
/// has none, or rendering fails, falls back to one of the built-in formats
/// (picked from the template text, then from `model_name`).
pub fn apply_chat_template(
    engine: &crate::inference::engine::Engine,
    messages: &[ChatMessage],
    model_name: &str,
) -> RenderedChat {
    let gguf = engine.gguf();
    let tok = engine.tokenizer();
    let template = gguf.get_str("tokenizer.chat_template");

    if let Some(template) = template {
        let bos = tok.token_text(tok.bos_id).unwrap_or("");
        let eos = tok.token_text(tok.eos_id).unwrap_or("");
        match render_jinja_template(template, messages, true, bos, eos) {
            Ok(mut prompt) => {
                // The tokenizer adds BOS itself; do not let the template add
                // a second one.
                if tok.add_bos && !bos.is_empty() && prompt.starts_with(bos) {
                    prompt.drain(..bos.len());
                }
                return RenderedChat {
                    prompt,
                    stop_sequences: Vec::new(),
                    used_model_template: true,
                };
            }
            Err(e) => {
                tracing::warn!("{:#}; falling back to a built-in chat format", e);
            }
        }
    }

    let format = match template {
        Some(t) => ChatTemplateFormat::from_gguf_template(t),
        None => ChatTemplateFormat::from_model_name(model_name),
    };
    RenderedChat {
        prompt: format_chat(messages, format),
        stop_sequences: format.stop_sequences(),
        used_model_template: false,
    }
}

/// Format chat messages using the specified template
pub fn format_chat(messages: &[ChatMessage], format: ChatTemplateFormat) -> String {
    match format {
        ChatTemplateFormat::ChatML => format_chatml(messages),
        ChatTemplateFormat::Llama2 => format_llama2(messages),
        ChatTemplateFormat::Llama3 => format_llama3(messages),
        ChatTemplateFormat::Mistral => format_mistral(messages),
        ChatTemplateFormat::Gemma => format_gemma(messages),
        ChatTemplateFormat::Phi3 => format_phi3(messages),
        ChatTemplateFormat::Raw => format_raw(messages),
    }
}

fn format_chatml(messages: &[ChatMessage]) -> String {
    let mut prompt = String::new();
    for msg in messages {
        prompt.push_str(&format!(
            "<|im_start|>{}\n{}<|im_end|>\n",
            msg.role.as_str(),
            msg.content
        ));
    }
    prompt.push_str("<|im_start|>assistant\n");
    prompt
}

fn format_llama2(messages: &[ChatMessage]) -> String {
    let mut prompt = String::new();
    let system_msg = messages
        .iter()
        .find(|m| m.role == Role::System)
        .map(|m| m.content.as_str());

    let non_system: Vec<&ChatMessage> =
        messages.iter().filter(|m| m.role != Role::System).collect();

    for (i, msg) in non_system.iter().enumerate() {
        match msg.role {
            Role::User => {
                prompt.push_str("<s>[INST] ");
                if i == 0 {
                    if let Some(sys) = system_msg {
                        prompt.push_str(&format!("<<SYS>>\n{}\n<</SYS>>\n\n", sys));
                    }
                }
                prompt.push_str(&format!("{} [/INST]", msg.content));
            }
            Role::Assistant => {
                prompt.push_str(&format!(" {}</s>", msg.content));
            }
            _ => {}
        }
    }
    prompt
}

fn format_llama3(messages: &[ChatMessage]) -> String {
    let mut prompt = String::from("<|begin_of_text|>");
    for msg in messages {
        prompt.push_str(&format!(
            "<|start_header_id|>{}<|end_header_id|>\n\n{}<|eot_id|>",
            msg.role.as_str(),
            msg.content
        ));
    }
    prompt.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
    prompt
}

fn format_mistral(messages: &[ChatMessage]) -> String {
    let mut prompt = String::new();
    let mut user_content = String::new();

    for msg in messages {
        match msg.role {
            Role::System => {
                // Mistral has no system token; prepend to first user message
                user_content.push_str(&msg.content);
                user_content.push_str("\n\n");
            }
            Role::User => {
                user_content.push_str(&msg.content);
                prompt.push_str(&format!("[INST] {} [/INST]", user_content));
                user_content.clear();
            }
            Role::Assistant => {
                prompt.push_str(&format!(" {}</s> ", msg.content));
            }
            Role::Tool => {
                prompt.push_str(&format!("[INST] Tool result: {} [/INST]", msg.content));
            }
        }
    }
    prompt
}

fn format_gemma(messages: &[ChatMessage]) -> String {
    let mut prompt = String::new();
    for msg in messages {
        let role = match msg.role {
            Role::System | Role::User | Role::Tool => "user",
            Role::Assistant => "model",
        };
        prompt.push_str(&format!(
            "<start_of_turn>{}\n{}<end_of_turn>\n",
            role, msg.content
        ));
    }
    prompt.push_str("<start_of_turn>model\n");
    prompt
}

fn format_phi3(messages: &[ChatMessage]) -> String {
    let mut prompt = String::new();
    for msg in messages {
        let role = match msg.role {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
            Role::Tool => "tool",
        };
        prompt.push_str(&format!("<|{}|>\n{}<|end|>\n", role, msg.content));
    }
    prompt.push_str("<|assistant|>\n");
    prompt
}

fn format_raw(messages: &[ChatMessage]) -> String {
    messages
        .iter()
        .map(|m| m.content.as_str())
        .collect::<Vec<_>>()
        .join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_messages() -> Vec<ChatMessage> {
        vec![
            ChatMessage {
                role: Role::System,
                content: "You are helpful.".to_string(),
            },
            ChatMessage {
                role: Role::User,
                content: "Hello".to_string(),
            },
        ]
    }

    #[test]
    fn test_chatml_format() {
        let msgs = make_messages();
        let result = format_chat(&msgs, ChatTemplateFormat::ChatML);
        assert!(result.contains("<|im_start|>system\nYou are helpful.<|im_end|>"));
        assert!(result.contains("<|im_start|>user\nHello<|im_end|>"));
        assert!(result.ends_with("<|im_start|>assistant\n"));
    }

    #[test]
    fn test_llama3_format() {
        let msgs = make_messages();
        let result = format_chat(&msgs, ChatTemplateFormat::Llama3);
        assert!(result.starts_with("<|begin_of_text|>"));
        assert!(result.contains("<|start_header_id|>system<|end_header_id|>"));
        assert!(result.contains("<|start_header_id|>user<|end_header_id|>"));
        assert!(result.ends_with("<|start_header_id|>assistant<|end_header_id|>\n\n"));
    }

    #[test]
    fn test_llama2_format() {
        let msgs = make_messages();
        let result = format_chat(&msgs, ChatTemplateFormat::Llama2);
        assert!(result.contains("<<SYS>>"));
        assert!(result.contains("You are helpful."));
        assert!(result.contains("[INST]"));
        assert!(result.contains("[/INST]"));
    }

    #[test]
    fn test_mistral_format() {
        let msgs = make_messages();
        let result = format_chat(&msgs, ChatTemplateFormat::Mistral);
        assert!(result.contains("[INST]"));
        assert!(result.contains("You are helpful."));
        assert!(result.contains("Hello"));
    }

    #[test]
    fn test_gemma_format() {
        let msgs = make_messages();
        let result = format_chat(&msgs, ChatTemplateFormat::Gemma);
        assert!(result.contains("<start_of_turn>user"));
        assert!(result.contains("<end_of_turn>"));
        assert!(result.ends_with("<start_of_turn>model\n"));
    }

    #[test]
    fn test_phi3_format() {
        let msgs = make_messages();
        let result = format_chat(&msgs, ChatTemplateFormat::Phi3);
        assert!(result.contains("<|system|>"));
        assert!(result.contains("<|user|>"));
        assert!(result.contains("<|end|>"));
        assert!(result.ends_with("<|assistant|>\n"));
    }

    #[test]
    fn test_detect_from_gguf_template() {
        assert_eq!(
            ChatTemplateFormat::from_gguf_template("{% for m in messages %}<|im_start|>"),
            ChatTemplateFormat::ChatML
        );
        assert_eq!(
            ChatTemplateFormat::from_gguf_template("<|start_header_id|>{{role}}"),
            ChatTemplateFormat::Llama3
        );
        assert_eq!(
            ChatTemplateFormat::from_gguf_template("<<SYS>>system<</SYS>>"),
            ChatTemplateFormat::Llama2
        );
        assert_eq!(
            ChatTemplateFormat::from_gguf_template("[INST] {{user}} [/INST]"),
            ChatTemplateFormat::Mistral
        );
    }

    #[test]
    fn test_detect_from_model_name() {
        assert_eq!(
            ChatTemplateFormat::from_model_name("Meta-Llama-3.1-8B-Instruct"),
            ChatTemplateFormat::Llama3
        );
        assert_eq!(
            ChatTemplateFormat::from_model_name("Mistral-7B-Instruct-v0.3"),
            ChatTemplateFormat::Mistral
        );
        assert_eq!(
            ChatTemplateFormat::from_model_name("gemma-2-9b-it"),
            ChatTemplateFormat::Gemma
        );
    }

    #[test]
    fn test_stop_sequences() {
        assert_eq!(
            ChatTemplateFormat::ChatML.stop_sequences(),
            vec!["<|im_end|>"]
        );
        assert_eq!(
            ChatTemplateFormat::Llama3.stop_sequences(),
            vec!["<|eot_id|>"]
        );
        assert!(ChatTemplateFormat::Raw.stop_sequences().is_empty());
    }

    #[test]
    fn test_raw_format() {
        let msgs = make_messages();
        let result = format_chat(&msgs, ChatTemplateFormat::Raw);
        assert_eq!(result, "You are helpful.\nHello");
    }

    #[test]
    fn test_multi_turn_chatml() {
        let msgs = vec![
            ChatMessage {
                role: Role::System,
                content: "You are helpful.".to_string(),
            },
            ChatMessage {
                role: Role::User,
                content: "Hi".to_string(),
            },
            ChatMessage {
                role: Role::Assistant,
                content: "Hello!".to_string(),
            },
            ChatMessage {
                role: Role::User,
                content: "How are you?".to_string(),
            },
        ];
        let result = format_chat(&msgs, ChatTemplateFormat::ChatML);
        assert!(result.contains("<|im_start|>assistant\nHello!<|im_end|>"));
        assert!(result.ends_with("<|im_start|>assistant\n"));
    }

    #[test]
    fn test_multi_turn_llama2() {
        let msgs = vec![
            ChatMessage {
                role: Role::User,
                content: "Hi".to_string(),
            },
            ChatMessage {
                role: Role::Assistant,
                content: "Hello!".to_string(),
            },
            ChatMessage {
                role: Role::User,
                content: "Bye".to_string(),
            },
        ];
        let result = format_chat(&msgs, ChatTemplateFormat::Llama2);
        assert!(result.contains("[INST] Hi [/INST]"));
        assert!(result.contains(" Hello!</s>"));
        assert!(result.contains("[INST] Bye [/INST]"));
    }

    fn msgs() -> Vec<ChatMessage> {
        vec![
            ChatMessage {
                role: Role::System,
                content: "Be brief.".to_string(),
            },
            ChatMessage {
                role: Role::User,
                content: "  Hi  ".to_string(),
            },
        ]
    }

    #[test]
    fn jinja_chatml_template_renders() {
        let t = "{% for message in messages %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}";
        let out = render_jinja_template(t, &msgs(), true, "<s>", "</s>").unwrap();
        assert_eq!(
            out,
            "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\n  Hi  <|im_end|>\n<|im_start|>assistant\n"
        );
    }

    #[test]
    fn jinja_python_methods_and_tokens_work() {
        let t = "{{ bos_token }}{% for m in messages %}[{{ m.role.upper() }}] {{ m['content'].strip() }}{{ eos_token }}{% endfor %}";
        let out = render_jinja_template(t, &msgs(), false, "<s>", "</s>").unwrap();
        assert_eq!(out, "<s>[SYSTEM] Be brief.</s>[USER] Hi</s>");
    }

    #[test]
    fn jinja_raise_exception_is_an_error() {
        let t = "{{ raise_exception('roles must alternate') }}";
        let err = render_jinja_template(t, &msgs(), true, "", "").unwrap_err();
        assert!(format!("{:#}", err).contains("roles must alternate"));
    }

    #[test]
    fn strftime_formats_a_date() {
        let s = strftime_now("%Y-%m-%d");
        assert_eq!(s.len(), 10);
        assert!(s.starts_with("20"));
    }
}
