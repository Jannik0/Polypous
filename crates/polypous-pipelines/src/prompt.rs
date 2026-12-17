//! From a request to prompt tokens (`docs/specs/pipelines.md` §2.2, §2.2.1): the chat template's
//! rendering, the BOS/EOS rules of the tokenizer's source, and the content modes.
//!
//! [`PromptRenderer::render_prompt`] is `TextGeneration::render_prompt` of public-api.md §1.5
//! without the facade: the request is validated first (§2.1), then rendered and tokenized; no
//! session is involved.
//!
//! **The default content mode** (`parse_special_in_content: false`, §2.2.1): every special-token
//! text in a message content ([`Tokenizer::special_occurrences`]) is replaced by a placeholder
//! (U+FDD0, the occurrence's number in U+FDE0–U+FDE9, U+FDD1), the template is rendered, the
//! rendered text is split into special tokens and raw fragments by the tokenizer's own rule
//! ([`Tokenizer::split_special`]), and each raw fragment, its placeholders restored, is tokenized
//! with control-like matching off ([`Fragment::plain`]).

use crate::chat::{ChatTemplate, RenderVars};
use crate::error::{PipelineError, PipelineErrorKind};
use crate::request::{Message, RenderedPrompt, TextInput, TextRequest, is_placeholder_char};
use crate::tokenizer::{Fragment, Tokenizer, TokenizerKind};

const OPEN: char = '\u{FDD0}';
const CLOSE: char = '\u{FDD1}';
const DIGIT0: u32 = 0xFDE0;

/// The placeholder of occurrence `n` (§2.2.1 step 1).
pub fn placeholder(n: usize) -> String {
    let mut s = String::with_capacity(12);
    s.push(OPEN);
    for d in n.to_string().bytes() {
        // `d` is an ASCII digit, so the code point is U+FDE0–U+FDE9.
        s.push(char::from_u32(DIGIT0 + u32::from(d - b'0')).unwrap_or(OPEN));
    }
    s.push(CLOSE);
    s
}

/// Renders requests and tokenizes their prompts for one model: its tokenizer and its chat
/// template (if any). Cheap to clone; `Send` and `Sync`.
#[derive(Debug, Clone)]
pub struct PromptRenderer {
    tokenizer: Tokenizer,
    template: Option<ChatTemplate>,
}

impl PromptRenderer {
    /// A renderer with this tokenizer and chat template (`None`: `messages` requests fail with
    /// `UnsupportedOperation`).
    pub fn new(tokenizer: Tokenizer, template: Option<ChatTemplate>) -> PromptRenderer {
        PromptRenderer {
            tokenizer,
            template,
        }
    }

    /// The tokenizer.
    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    /// The chat template.
    pub fn template(&self) -> Option<&ChatTemplate> {
        self.template.as_ref()
    }

    /// The prompt of a request (public-api.md §1.5 `render_prompt`): `text` is the rendered
    /// template with the original contents (`None` for `prompt`), `tokens` the prompt tokens.
    ///
    /// # Errors
    ///
    /// In this order: an invalid request (§2.1: `InvalidInput` with `pointer`); `messages` without
    /// a chat template (`UnsupportedOperation`); `raise_exception` (`InvalidInput` with the
    /// template's message in `details`); any other template error, or a noncharacter outside a
    /// placeholder in the rendered text (`UnsupportedModel`, `chat_template_error`); a split
    /// pattern over its scan budget (`UnsupportedModel`, `unsupported_tokenizer`); a prompt with
    /// no tokens (`InvalidInput` with the counts in `details`).
    pub fn render_prompt(&self, request: &TextRequest) -> Result<RenderedPrompt, PipelineError> {
        request.validate()?;
        let (text, tokens) = match &request.input {
            TextInput::Prompt(p) => (None, self.tokenizer.encode(p, true)?),
            TextInput::Messages(messages) => {
                let (text, tokens) = self.chat_tokens(request, messages)?;
                (Some(text), tokens)
            }
        };
        if tokens.is_empty() {
            return Err(PipelineError::new(
                PipelineErrorKind::InvalidInput,
                "The prompt has no tokens.",
            )
            .with_details(format!(
                "0 prompt tokens from {} bytes of text",
                text.as_deref().map_or_else(
                    || match &request.input {
                        TextInput::Prompt(p) => p.len(),
                        TextInput::Messages(_) => 0,
                    },
                    str::len
                )
            )));
        }
        Ok(RenderedPrompt { text, tokens })
    }

    /// The rendered text of a `messages` request (no tokens), with the original contents.
    ///
    /// # Errors
    ///
    /// As [`render_prompt`](Self::render_prompt), without the tokenizer's.
    pub fn render_text(&self, request: &TextRequest) -> Result<String, PipelineError> {
        request.validate()?;
        let TextInput::Messages(messages) = &request.input else {
            return Err(PipelineError::request(
                "",
                "only a `messages` request is rendered with the chat template",
            ));
        };
        self.render(request, messages)
    }

    fn template_or_err(&self) -> Result<&ChatTemplate, PipelineError> {
        self.template.as_ref().ok_or_else(|| {
            PipelineError::new(
                PipelineErrorKind::UnsupportedOperation,
                "This model has no chat template; use `prompt`.",
            )
        })
    }

    fn render(&self, request: &TextRequest, messages: &[Message]) -> Result<String, PipelineError> {
        let template = self.template_or_err()?;
        let kwargs = request.chat_template_kwargs.as_deref().unwrap_or(&[]);
        template.render(&RenderVars {
            messages,
            add_generation_prompt: request.adds_generation_prompt(),
            bos_token: self.tokenizer.bos().map_or("", |t| t.text.as_str()),
            eos_token: self.tokenizer.eos().map_or("", |t| t.text.as_str()),
            kwargs,
        })
    }

    /// §2.2's text for `encode` and its `add_special`: `gguf` removes a leading BOS text if the
    /// tokenizer adds BOS and a trailing EOS text if it adds EOS, then `add_special = true`;
    /// `hf_json` keeps the text, `add_special = false`.
    fn prompt_text<'a>(&self, rendered: &'a str) -> (&'a str, bool) {
        match self.tokenizer.kind() {
            TokenizerKind::HfJson => (rendered, false),
            TokenizerKind::Gguf => {
                let mut t = rendered;
                if self.tokenizer.adds_bos()
                    && let Some(b) = self.tokenizer.bos()
                    && !b.text.is_empty()
                {
                    t = t.strip_prefix(b.text.as_str()).unwrap_or(t);
                }
                if self.tokenizer.adds_eos()
                    && let Some(e) = self.tokenizer.eos()
                    && !e.text.is_empty()
                {
                    t = t.strip_suffix(e.text.as_str()).unwrap_or(t);
                }
                (t, true)
            }
        }
    }

    fn chat_tokens(
        &self,
        request: &TextRequest,
        messages: &[Message],
    ) -> Result<(String, Vec<u32>), PipelineError> {
        self.template_or_err()?;
        if request.parses_special_in_content() {
            let rendered = self.render(request, messages)?;
            let (t, add_special) = self.prompt_text(&rendered);
            let tokens = self.tokenizer.encode(t, add_special)?;
            return Ok((rendered, tokens));
        }
        // §2.2.1 step 1: placeholders for the special-token texts in the contents.
        let mut originals: Vec<&str> = Vec::new();
        let mut marked = Vec::with_capacity(messages.len());
        for m in messages {
            let mut content = String::with_capacity(m.content.len());
            let mut pos = 0;
            for (s, e) in self.tokenizer.special_occurrences(&m.content)? {
                content.push_str(&m.content[pos..s]);
                content.push_str(&placeholder(originals.len()));
                originals.push(&m.content[s..e]);
                pos = e;
            }
            content.push_str(&m.content[pos..]);
            marked.push(Message {
                role: m.role.clone(),
                content,
            });
        }
        // Step 2.
        let rendered = self.render(request, &marked)?;
        // Step 3: the rendered text with the original contents, which also checks that every
        // noncharacter is part of a well-formed placeholder of this request.
        let text = restore(&rendered, &originals)?;
        if originals.is_empty() {
            let (t, add_special) = self.prompt_text(&text);
            return Ok((text.clone(), self.tokenizer.encode(t, add_special)?));
        }
        let (t, add_special) = self.prompt_text(&rendered);
        let fragments = self.tokenizer.split_special(t)?;
        let mut plain = Vec::with_capacity(fragments.len());
        for f in fragments {
            plain.push(match f {
                Fragment::Special(id) => Fragment::Special(id),
                Fragment::Text { text: raw, .. } => Fragment::plain(restore(&raw, &originals)?),
            });
        }
        let tokens = self.tokenizer.encode_fragments(&plain, add_special)?;
        Ok((text, tokens))
    }
}

/// `text` with every placeholder of `originals` replaced by its original text (§2.2.1 step 3).
///
/// # Errors
///
/// `chat_template_error` for a character U+FDD0–U+FDEF outside a well-formed placeholder of this
/// request (it can only come from the template).
fn restore(text: &str, originals: &[&str]) -> Result<String, PipelineError> {
    let bad = || {
        PipelineError::chat_template(
            "the chat template wrote a noncharacter",
            "the rendered text contains a character U+FDD0–U+FDEF outside a placeholder of the request's contents (pipelines.md §2.2.1)",
        )
    };
    let mut out = String::with_capacity(text.len());
    let mut chars = text.char_indices();
    while let Some((_, c)) = chars.next() {
        if !is_placeholder_char(c) {
            out.push(c);
            continue;
        }
        if c != OPEN {
            return Err(bad());
        }
        let mut n: usize = 0;
        let mut digits = 0;
        loop {
            let Some((_, d)) = chars.next() else {
                return Err(bad());
            };
            if d == CLOSE {
                break;
            }
            let v = (d as u32).wrapping_sub(DIGIT0);
            if v > 9 || (digits == 1 && n == 0) || digits >= 12 {
                // Not a digit, a leading zero, or more digits than any count of a request.
                return Err(bad());
            }
            n = n * 10 + v as usize;
            digits += 1;
        }
        match originals.get(n) {
            Some(o) if digits > 0 => out.push_str(o),
            _ => return Err(bad()),
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn placeholders_round_trip() {
        assert_eq!(placeholder(0), "\u{FDD0}\u{FDE0}\u{FDD1}");
        assert_eq!(placeholder(12), "\u{FDD0}\u{FDE1}\u{FDE2}\u{FDD1}");
        let originals = ["<a>", "<b>"];
        let t = format!("x{}y{}z{}", placeholder(1), placeholder(0), placeholder(1));
        assert_eq!(restore(&t, &originals).as_deref(), Ok("x<b>y<a>z<b>"));
    }

    #[test]
    fn malformed_placeholders_are_chat_template_errors() {
        let originals = ["<a>"];
        for t in [
            "\u{FDD0}",                         // unterminated
            "\u{FDD0}\u{FDD1}",                 // no digits
            "\u{FDD0}\u{FDE1}\u{FDD1}",         // not an occurrence of the request
            "\u{FDD0}\u{FDE0}\u{FDE0}\u{FDD1}", // a leading zero
            "\u{FDD1}",                         // a close alone
            "\u{FDE0}",                         // a digit alone
            "\u{FDEF}",                         // another noncharacter
            "\u{FDD0}x\u{FDD1}",                // not a digit
        ] {
            let e = restore(t, &originals).unwrap_err();
            assert_eq!(e.code(), Some("chat_template_error"), "{t:?}");
        }
        assert!(restore("\u{FDD0}\u{FDE0}", &[]).is_err());
    }
}
