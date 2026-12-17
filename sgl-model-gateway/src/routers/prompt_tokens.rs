//! Prompt token counting for token-based per-worker admission.
//!
//! Uses the gateway tokenizer registry (loaded from `--model-path` /
//! `--tokenizer-path`). Token-based admission is fail-closed: callers must
//! reject a request when its prompt cannot be counted reliably. Chat prompts
//! are rendered through the same chat template helper used by the gRPC router
//! so the count includes the template rather than only raw message text.

use std::sync::Arc;

use tracing::warn;

use crate::{
    core::UNKNOWN_MODEL_ID,
    protocols::{
        chat::ChatCompletionRequest,
        common::StringOrArray,
    },
    routers::grpc::utils::process_chat_messages,
    tokenizer::{traits::Tokenizer, TokenizerRegistry},
};

fn resolve_tokenizer(
    registry: &TokenizerRegistry,
    model: Option<&str>,
) -> Result<Arc<dyn Tokenizer>, String> {
    if let Some(tokenizer) = model
        .filter(|m| !m.is_empty() && *m != UNKNOWN_MODEL_ID)
        .and_then(|m| registry.get(m))
    {
        return Ok(tokenizer);
    }
    registry
        .list()
        .first()
        .map(|entry| entry.tokenizer.clone())
        .ok_or_else(|| "no tokenizer is registered for prompt token counting".to_string())
}

fn count_with_tokenizer(tokenizer: &dyn Tokenizer, text: &str) -> Result<usize, String> {
    tokenizer
        .encode(text, false)
        .map(|encoding| encoding.token_ids().len())
        .map_err(|error| {
            warn!(%error, "Prompt tokenization failed while token-based worker limiting is enabled");
            format!("failed to tokenize prompt: {}", error)
        })
}

/// Count prompt tokens for `text`, preferring the tokenizer registered for
/// `model` and falling back to the first registered tokenizer.
///
/// Returns an error when no tokenizer is registered or encoding fails. The
/// caller must not fall back to "unlimited" in that case: an inaccurate count
/// can admit more in-flight work than the worker's capacity.
pub fn count_prompt_tokens(
    registry: &TokenizerRegistry,
    model: Option<&str>,
    text: &str,
) -> Result<usize, String> {
    if text.is_empty() {
        return Ok(0);
    }

    let tokenizer = resolve_tokenizer(registry, model)?;
    count_with_tokenizer(tokenizer.as_ref(), text)
}

/// Fail-closed check for chat content that cannot be represented by the text
/// prompt count used for admission (for example image, audio, or video parts).
fn has_unsupported_chat_content(request: &ChatCompletionRequest) -> Result<bool, String> {
    let value = serde_json::to_value(request)
        .map_err(|error| format!("failed to inspect chat messages: {}", error))?;
    let messages = value
        .get("messages")
        .and_then(|messages| messages.as_array())
        .ok_or_else(|| "chat request has no messages to count".to_string())?;
    for message in messages {
        let Some(content) = message.get("content") else {
            continue;
        };
        if let Some(parts) = content.as_array() {
            if parts
                .iter()
                .any(|part| part.get("type").and_then(|kind| kind.as_str()) != Some("text"))
            {
                return Ok(true);
            }
        } else if !(content.is_null() || content.is_string()) {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Count the prompt tokens of a chat request using the model's actual chat
/// template. Multimodal requests are rejected because the text-only encoder
/// would undercount them.
pub fn count_chat_prompt_tokens(
    registry: &TokenizerRegistry,
    model: Option<&str>,
    request: &ChatCompletionRequest,
) -> Result<usize, String> {
    if has_unsupported_chat_content(request)? {
        return Err(
            "multimodal chat content is not supported while worker token limiting is enabled"
                .to_string(),
        );
    }
    let tokenizer = resolve_tokenizer(registry, model)?;
    let processed = process_chat_messages(request, tokenizer.as_ref())?;
    if processed.multimodal_inputs.is_some() {
        return Err(
            "multimodal chat content is not supported while worker token limiting is enabled"
                .to_string(),
        );
    }
    count_with_tokenizer(tokenizer.as_ref(), &processed.text)
}

/// Count the prompt tokens of a completion request. Every prompt in a batched
/// request is charged because all of them are submitted to the worker.
pub fn count_completion_prompt_tokens(
    registry: &TokenizerRegistry,
    model: Option<&str>,
    prompt: &StringOrArray,
) -> Result<usize, String> {
    match prompt {
        StringOrArray::String(text) => count_prompt_tokens(registry, model, text),
        StringOrArray::Array(prompts) => {
            let mut total = 0usize;
            for text in prompts {
                let count = count_prompt_tokens(registry, model, text)?;
                total = total
                    .checked_add(count)
                    .ok_or_else(|| "prompt token count overflowed".to_string())?;
            }
            Ok(total)
        }
    }
}
