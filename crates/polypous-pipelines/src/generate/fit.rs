//! Fitting the prompt into the context (`docs/specs/pipelines.md` §2.6.2).
//!
//! With `truncate_oldest` (a `messages` request only), while `|P| + reserve > N` one **drop
//! step** removes the oldest message that isn't the first `system` message, then every following
//! one until the first remaining message after the system message has role `user`, and the
//! request is rendered and tokenized again. The last message is never dropped: a drop step that
//! would have to remove it is not taken, and truncation stops there. Afterwards (and without
//! truncation) `|P| > N` is `InvalidInput`.

use crate::error::{PipelineError, PipelineErrorKind};
use crate::prompt::PromptRenderer;
use crate::request::{Message, TextInput, TextRequest};

/// The messages left after one drop step, and how many it removed; `None` if no step is possible
/// without dropping the last message.
pub(crate) fn drop_step(messages: &[Message]) -> Option<(Vec<Message>, usize)> {
    let system = messages.iter().position(|m| m.role == "system");
    let last = messages.len().checked_sub(1)?;
    let kept = |i: usize| Some(i) == system;
    let first = (0..messages.len()).find(|&i| !kept(i))?;
    if first == last {
        return None;
    }
    let mut remove = vec![first];
    let mut i = first + 1;
    loop {
        // The first remaining message after the system message (there is one: the last).
        let next = (i..messages.len()).find(|&j| !kept(j))?;
        if messages[next].role == "user" {
            break;
        }
        if next == last {
            return None;
        }
        remove.push(next);
        i = next + 1;
    }
    let left = messages
        .iter()
        .enumerate()
        .filter(|(i, _)| !remove.contains(i))
        .map(|(_, m)| m.clone())
        .collect();
    Some((left, remove.len()))
}

fn too_long(p: usize, n: usize) -> PipelineError {
    PipelineError::new(
        PipelineErrorKind::InvalidInput,
        format!("The prompt has {p} tokens, more than the session's context of {n} tokens."),
    )
    .with_details(format!("{p} prompt tokens, max_context {n}"))
}

/// The prompt tokens of `request` fitted into `n` positions, and the number of dropped messages.
///
/// # Errors
///
/// The errors of rendering and tokenizing (§2.2); `InvalidInput` with both counts if the prompt
/// is still longer than `n`.
pub(crate) fn fit(
    renderer: &PromptRenderer,
    request: &TextRequest,
    n: usize,
    truncate: bool,
    reserve: usize,
) -> Result<(Vec<u32>, u64), PipelineError> {
    let mut tokens = renderer.render_prompt(request)?.tokens;
    let mut dropped: u64 = 0;
    if truncate && let TextInput::Messages(messages) = &request.input {
        let mut messages = messages.clone();
        let mut r = request.clone();
        while tokens.len().saturating_add(reserve) > n {
            let Some((left, removed)) = drop_step(&messages) else {
                break;
            };
            messages = left;
            dropped += removed as u64;
            r.input = TextInput::Messages(messages.clone());
            tokens = renderer.render_prompt(&r)?.tokens;
        }
    }
    if tokens.len() > n {
        return Err(too_long(tokens.len(), n));
    }
    Ok((tokens, dropped))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn roles(m: &[Message]) -> Vec<&str> {
        m.iter().map(|m| m.role.as_str()).collect()
    }

    fn msgs(r: &[&str]) -> Vec<Message> {
        r.iter()
            .enumerate()
            .map(|(i, r)| Message::new(*r, i.to_string()))
            .collect()
    }

    #[test]
    fn drop_steps() {
        let step = |r: &[&str]| drop_step(&msgs(r)).map(|(m, n)| (roles(&m).join(","), n));
        // The system message is kept; the user-first rule drops the assistant reply too.
        assert_eq!(
            step(&["system", "user", "assistant", "user"]),
            Some(("system,user".into(), 2))
        );
        assert_eq!(
            step(&["user", "assistant", "user", "assistant", "user"]),
            Some(("user,assistant,user".into(), 2))
        );
        // Only the first system message is kept; a later one is dropped like any other.
        assert_eq!(
            step(&["system", "system", "user"]),
            Some(("system,user".into(), 1))
        );
        // A system message that isn't first is still the one kept.
        assert_eq!(
            step(&["user", "system", "assistant", "user"]),
            Some(("system,user".into(), 2))
        );
        // The last message is never dropped.
        assert_eq!(step(&["system", "user"]), None);
        assert_eq!(step(&["user"]), None);
        assert_eq!(step(&["system"]), None);
        // A step that would have to drop the last message isn't taken.
        assert_eq!(step(&["user", "assistant"]), None);
        assert_eq!(step(&["system", "user", "assistant"]), None);
        assert_eq!(step(&[]), None);
    }
}
