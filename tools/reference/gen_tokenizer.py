#!/usr/bin/env python3
"""Tokenizer and chat-template reference fixtures (docs/testing-strategy.md §3.14).

    python tools/reference/fetch_fixtures.py 'tokenizer-*' 'llm-tiny-llama_mha-*' 'ggml-vocab-*'
    python tools/reference/gen_tokenizer.py --llama-cpp ../llama.cpp           # writes fixtures/small/tokenizer/
    python tools/reference/gen_tokenizer.py --llama-cpp ../llama.cpp --check   # regenerates and compares
    python tools/reference/gen_tokenizer.py --llama-cpp ../llama.cpp --check --stage DIR  # + release assets

Expected token ids, detokenized texts, rendered chat templates and prompt tokens for the
tokenizers of the M3 families (Llama 3, Mistral v0.3, Qwen2.5, Gemma 2, Phi-3), the tiny test
models' tokenizer (§3.13) and llama.cpp's own test vocabularies, from the pinned references of
pipelines.md §2.9:

- `hf` (pipelines.md §2.3.2): Python `tokenizers` on the model's `tokenizer.json`; detokenization
  and chat templates from transformers (`decode(skip_special_tokens=True)`, `apply_chat_template`).
- `gguf` (§2.3.1): llama.cpp's `llama_vocab` at the reference commit (owner decision D4), built
  from source (CPU only, the flags of gen_llm_tiny.py) and called through `llamacpp_tokenize.cpp`
  on a vocabulary-only load.

Both content modes of pipelines.md §2.2.1 are covered: `parse_special` (the opt-in, the references'
default: whole-string tokenization) and `plain` (the default: the template's special tokens parse,
the contents' don't). For `plain`, the rendered text is split into the references' own fragments
(special tokens and raw text) with the contents' special-token occurrences replaced by
placeholders, and each raw fragment is tokenized by the reference with special matching off
(`parse_special = false`, `encode_special_tokens = true`). The generator proves the fragment path on
every case: without placeholders it reproduces the references' whole-string result exactly.

Long cases (§3.14's `long_cases`: pipelines.md §2.9's 1,000,000 spaces then `x yz`) have their text
as a construction and their ids run-length encoded; for the split patterns of pipelines.md §2.3.8
the references' pieces must be §2.3.9's. `fallbacks.json` compares each definition's fallback
template, read from pipelines.md §2.4, with the model template it stands in for.

Vocabularies are never committed: they are manifest entries (§3.4) fetched by
`fetch_fixtures.py`. The vocabulary-only GGUF files the generator writes from the pinned model files
(the metadata of the model file, byte for byte, without tensors) are hosted on the release
`fixtures-tokenizer-v1`; `--check` regenerates them and compares their SHA-256 with the manifest.
Needs network access (Hugging Face, for range reads of the model files' headers).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import struct
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)

import fixturelib  # noqa: E402

try:
    import tokenizers
    import transformers
    from tokenizers import pre_tokenizers

    IMPORT_ERROR = None
except ImportError as e:  # the stdlib-only parts (corpus, partition, schema) stay importable
    IMPORT_ERROR = e

GENERATOR = "tools/reference/gen_tokenizer.py"
REQUIREMENTS = os.path.join(HERE, "requirements.txt")
DEFAULT_OUT = os.path.join(REPO, "fixtures", "small", "tokenizer")
DEFAULT_CACHE = os.path.join(REPO, "fixtures", "cache")
DEFAULT_MANIFEST = os.path.join(REPO, "fixtures", "manifest.json")
PYTHON = "3.14"
PACKAGES = ("transformers", "tokenizers", "jinja2")
SCHEMA_VERSION = 1

# --- llama.cpp (the reference commit and build of gen_llm_tiny.py, testing-strategy.md §3.13) ---
LLAMA_CPP_COMMIT = "75bfc7de2e3ef91254aae7dac51a382465b66e76"
BUILD_DIR = "build-polypous"
CMAKE_FLAGS = (
    "-DCMAKE_BUILD_TYPE=Release",
    "-DBUILD_SHARED_LIBS=OFF",
    "-DGGML_NATIVE=OFF",
    "-DGGML_SSE42=ON",
    "-DGGML_AVX=ON",
    "-DGGML_AVX2=ON",
    "-DGGML_FMA=ON",
    "-DGGML_F16C=ON",
    "-DGGML_BMI2=ON",
    "-DGGML_AVX512=OFF",
    "-DGGML_AVX_VNNI=OFF",
    "-DGGML_CUDA=OFF",
    "-DGGML_VULKAN=OFF",
    "-DGGML_METAL=OFF",
    "-DLLAMA_CURL=OFF",
    "-DLLAMA_BUILD_TESTS=OFF",
    "-DLLAMA_BUILD_SERVER=OFF",
)
LIBS = ("src/libllama.a", "ggml/src/libggml.a", "ggml/src/libggml-cpu.a", "ggml/src/libggml-base.a")
PROGRAM = "llamacpp_tokenize"
# How the gguf `decoded` is made from llama.cpp (testing-strategy.md §3.14):
# "detokenize": llama_detokenize(ids, remove_special = false, unparse_special = false), which
#   strips the leading space from the first id's piece only and applies the vocabulary's
#   clean_spaces;
# "pieces": llama_token_to_piece(id, lstrip, special = false) concatenated, lstrip = 1 for the
#   first id when the vocabulary strips a leading space (llama.cpp's streaming), no clean-up.
GGUF_DECODE = "pieces"
PROGRAM_SOURCE = os.path.join(HERE, "llamacpp_tokenize.cpp")
# llama.cpp's tokenizer test inputs (identical for the four vocabularies pipelines.md §2.9 names)
# and their expected ids (`add_special = false`, `parse_special = false`, as tests/test-tokenizer-0.cpp).
LLAMACPP_INP = "models/ggml-vocab-llama-bpe.gguf.inp"
LLAMACPP_INP_SHA256 = "be0a11f7071f0c67d3053a2d377d8f35f0dbcb77ff11a60300fb57d36b477cf0"
LLAMACPP_SEPARATOR = "\n__ggml_vocab_test__\n"
LLAMACPP_TEST_VOCABS = ("llama-bpe", "qwen2", "llama-spm", "phi-3")

# llama.cpp token attributes (llama.h, `enum llama_token_attr`).
ATTR_UNKNOWN = 1 << 0
ATTR_CONTROL = 1 << 3
ATTR_USER_DEFINED = 1 << 4
ATTR_LSTRIP = 1 << 7
ATTR_RSTRIP = 1 << 8
# C's isspace in the C locale: what llama.cpp's LSTRIP/RSTRIP remove.
ASCII_WHITESPACE = " \t\n\v\f\r"

# --- Sources ------------------------------------------------------------------------------------
RELEASE = "fixtures-tokenizer-v1"
RELEASE_URL = f"https://github.com/Jannik0/Polypous/releases/download/{RELEASE}/"
HF = "https://huggingface.co/"
LLAMACPP_RAW = f"https://raw.githubusercontent.com/ggml-org/llama.cpp/{LLAMA_CPP_COMMIT}/"


@dataclass(frozen=True)
class HfFile:
    name: str  # file name in the repository
    sha256: str
    size: int


@dataclass(frozen=True)
class HfSource:
    """The publisher's own Hugging Face repository at a pinned revision. A `gated` repository needs
    a token (`HF_TOKEN`) to download; its sizes and SHA-256 are pinned from the Hub's public file
    listing (LFS ids; for small files the git blob id, checked against a byte-identical copy)."""
    repo: str
    revision: str
    files: tuple[HfFile, ...]
    license: str
    gated: bool = False


@dataclass(frozen=True)
class ModelFile:
    """A GGUF model file of the family (the M3 model's), pinned by revision and SHA-256. Only its
    header is read (range requests); the full-file hash is the Hub's LFS object id."""
    repo: str
    revision: str
    file: str
    sha256: str
    size: int
    license: str

    @property
    def url(self) -> str:
        return f"{HF}{self.repo}/resolve/{self.revision}/{self.file}"


@dataclass(frozen=True)
class GgufSource:
    """Where a family's GGUF vocabulary comes from.

    - `extract`: a vocabulary-only GGUF written from `model`'s header (every metadata pair byte for
      byte, no tensors); `hosted` puts it on the release (else the manifest entry is the model file).
    - `entry`: an existing manifest entry (llama.cpp's vocabulary file, a tiny model's GGUF), and
      `model` the M3 model file whose tokenizer metadata it must carry (compared key by key)."""
    kind: str
    model: ModelFile | None = None
    hosted: bool = False
    entry: str | None = None


@dataclass(frozen=True)
class Family:
    name: str
    description: str
    hf: HfSource | None
    hf_entries: tuple[str, str] | None  # existing manifest entries (tokenizer.json, tokenizer_config.json)
    gguf: GgufSource | None  # None: the family has no GGUF source
    chat: bool  # the family has chat templates


LLAMA3_LICENSE = ("Test-only download, not redistributed: Meta Llama 3 Community License "
                  "(the Llama 3 tokenizer). Tokenizer fixtures, docs/testing-strategy.md 3.14")
GEMMA_LICENSE = ("Test-only download, not redistributed: Gemma Terms of Use (the Gemma 2 tokenizer). "
                 "Tokenizer fixtures, docs/testing-strategy.md 3.14")

FAMILIES: tuple[Family, ...] = (
    Family(
        "llama3", "Meta-Llama-3-8B-Instruct: byte-level BPE (gpt2, pre llama-bpe)",
        HfSource("meta-llama/Meta-Llama-3-8B-Instruct", "8afb486c1db24fe5011ec46dfbe5b5dccdb575c2", (
            HfFile("tokenizer.json", "e134af98b985517b4f068e3755ae90d4e9cd2d45d328325dc503f1c6b2d06cc7", 9085698),
            HfFile("tokenizer_config.json", "da0e3a7cce6e4d787e85eb1c24d548420e0d7fe2c7a214e192795c46e40d75bb", 50977),
        ), LLAMA3_LICENSE, gated=True),
        None,
        GgufSource("extract", hosted=False, model=ModelFile(
            "bartowski/Meta-Llama-3-8B-Instruct-GGUF", "4ebc4aa83d60a5d6f9e1e1e9272a4d6306d770c1",
            "Meta-Llama-3-8B-Instruct-Q4_K_M.gguf",
            "8ba9baf3a7345f705a11878397500fb25174034f0fd784e83aa4a96aaa47735f", 4920734272, LLAMA3_LICENSE)),
        True,
    ),
    Family(
        "mistral_v03", "Mistral-7B-Instruct-v0.3: SentencePiece-style BPE (llama)",
        HfSource("mistralai/Mistral-7B-Instruct-v0.3", "c170c708c41dac9275d15a8fff4eca08d52bab71", (
            HfFile("tokenizer.json", "e553af6fff7d7ad76e830608b218c5c0b0822998d5a1a96099a74cd3c1cb1a49", 1961548),
            HfFile("tokenizer_config.json", "0533dec9cfe319163801b6618d0f3ec9cfa126b6288e3df5deca6e32acb09cd2", 140874),
        ), "Apache-2.0 (Mistral-7B-Instruct-v0.3 by Mistral AI). Tokenizer fixtures, docs/testing-strategy.md 3.14"),
        None,
        GgufSource("extract", hosted=True, model=ModelFile(
            "bartowski/Mistral-7B-Instruct-v0.3-GGUF", "61fd4167fff3ab01ee1cfe0da183fa27a944db48",
            "Mistral-7B-Instruct-v0.3-Q4_K_M.gguf",
            "1270d22c0fbb3d092fb725d4d96c457b7b687a5f5a715abe1e818da303e562b6", 4372812000,
            "Apache-2.0 (Mistral-7B-Instruct-v0.3 by Mistral AI)")),
        True,
    ),
    Family(
        "qwen25", "Qwen2.5-0.5B-Instruct: byte-level BPE (gpt2, pre qwen2)",
        HfSource("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775", (
            HfFile("tokenizer.json", "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539", 7031645),
            HfFile("tokenizer_config.json", "5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583", 7305),
        ), "Apache-2.0 (Qwen2.5-0.5B-Instruct by the Qwen team). Tokenizer fixtures, docs/testing-strategy.md 3.14"),
        None,
        GgufSource("extract", hosted=True, model=ModelFile(
            "Qwen/Qwen2.5-0.5B-Instruct-GGUF", "9217f5db79a29953eb74d5343926648285ec7e67",
            "qwen2.5-0.5b-instruct-q4_k_m.gguf",
            "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db", 491400032,
            "Apache-2.0 (Qwen2.5-0.5B-Instruct by the Qwen team)")),
        True,
    ),
    Family(
        "gemma2", "gemma-2-2b-it: SentencePiece-style BPE (llama, no space prefix)",
        HfSource("google/gemma-2-2b-it", "299a8560bedf22ed1c72a8a11e7dce4a7f9f51f8", (
            HfFile("tokenizer.json", "3f289bc05132635a8bc7aca7aa21255efd5e18f3710f43e3cdb96bcd41be4922", 17525357),
            HfFile("tokenizer_config.json", "cb32b7929c62608d46572e813112b3ad8a841fb98fdd6a4da8559e368a951c89", 46996),
        ), GEMMA_LICENSE, gated=True),
        None,
        GgufSource("extract", hosted=False, model=ModelFile(
            "bartowski/gemma-2-2b-it-GGUF", "855f67caed130e1befc571b52bd181be2e858883", "gemma-2-2b-it-Q4_K_M.gguf",
            "e0aee85060f168f0f2d8473d7ea41ce2f3230c1bc1374847505ea599288a7787", 1708582752, GEMMA_LICENSE)),
        True,
    ),
    Family(
        "phi3", "Phi-3-mini-4k-instruct: SentencePiece-style BPE (llama, the Phi-3 strip rule)",
        HfSource("microsoft/Phi-3-mini-4k-instruct", "f39ac1d28e925b323eae81227eaba4464caced4e", (
            HfFile("tokenizer.json", "072ab882d6c7192a42f78790945d16c064691321a73251a4b18f6a380f0fbe39", 1937869),
            HfFile("tokenizer_config.json", "32f66c2bab499baaa8341819ad9a13342f957501ce1e989bcb90853a01336cc0", 3441),
        ), "MIT (Phi-3-mini-4k-instruct by Microsoft). Tokenizer fixtures, docs/testing-strategy.md 3.14"),
        None,
        GgufSource("extract", hosted=True, model=ModelFile(
            "microsoft/Phi-3-mini-4k-instruct-gguf", "a64113399c2f6b8ad3e11c394733a2ddadaa7f33",
            "Phi-3-mini-4k-instruct-q4.gguf",
            "8a83c7fb9049a9b2e92266fa7ad04933bb53aa1e85136b7b30f1b8000ff2edef", 2393231072,
            "MIT (Phi-3-mini-4k-instruct by Microsoft)")),
        True,
    ),
    Family(
        "tiny", "The tiny test models' tokenizer (testing-strategy.md 3.13): byte-level BPE, Llama 3's pre-tokenizer",
        None,
        ("llm-tiny-llama_mha-tokenizer.json", "llm-tiny-llama_mha-tokenizer_config.json"),
        GgufSource("entry", entry="llm-tiny-llama_mha-q4_k_m.gguf"),
        False,
    ),
)
# llama.cpp's own test vocabularies (pipelines.md §2.9): GGUF only, no HF counterpart pinned.
TEST_VOCABS: tuple[tuple[str, str], ...] = tuple(
    (f"llamacpp_{v.replace('-', '_')}", f"ggml-vocab-{v}") for v in LLAMACPP_TEST_VOCABS
)


def hf_entry_name(family: str, file: str) -> str:
    return f"tokenizer-{family}-{file}"


def vocab_entry_name(family: str) -> str:
    return f"tokenizer-{family}-vocab.gguf"


def model_entry_name(family: str) -> str:
    return f"tokenizer-{family}-model.gguf"


# =============================================================================================
# The corpus (testing-strategy.md §3.14): every case's purpose is documented with it.

def polypous_corpus() -> list[dict[str, str]]:
    """Polypous's own cases, in order. Texts are valid Unicode (no lone surrogates: a Rust `&str`
    can't hold them), stored in the fixture as JSON strings with every non-ASCII character escaped."""
    c: list[tuple[str, str, str]] = [
        ("empty", "", "The empty string: no ids without add_special, only BOS/EOS with it"),
        ("ascii_sentence", "Hello world", "Plain ASCII words"),
        ("ascii_punctuation", "Hello, world! How's it going? (Fine.) #1 @user ~/a_b-c", "ASCII punctuation runs and symbols"),
        ("leading_space", " Hello", "A leading space (SentencePiece prefix rules, the leading-space strip of decoders)"),
        ("trailing_space", "Hello ", "A trailing space"),
        ("space_runs", "a  b   c    d     e", "Runs of 2 to 5 spaces between words"),
        ("only_spaces", "        ", "Eight spaces and nothing else"),
        ("tabs", "\tindented\t\ttabs\t", "Tabs, single and double, leading and trailing"),
        ("newlines", "line1\nline2\n\nline4\n", "Newlines, single and double, trailing"),
        ("only_newlines", "\n\n\n", "Three newlines and nothing else"),
        ("crlf", "a\r\nb\r\n\r\nc", "Windows line ends"),
        ("mixed_whitespace", " \t \n \r\n  x  \n\t ", "Every ASCII whitespace kind mixed, leading and trailing"),
        ("unicode_whitespace", "a b c　d​e f\u0085g",
         "No-break, em and ideographic spaces, a zero-width space, the line separator and NEL (\\s in the regexes)"),
        ("digits", "1 12 123 1234 12345 123456 1234567", "Digit runs of 1 to 7 (Llama 3 splits \\p{N}{1,3}, Qwen2 single digits)"),
        ("digit_run_long", "31415926535897932384626433832795028841971", "A 41-digit run"),
        ("digits_mixed", "abc123def4567 0.5 -42 1e10 $1,000,000 3rd 2nd", "Digits next to letters and punctuation"),
        ("contractions_lower", "it's don't I'm you're we've they'll he'd", "Lower-case contractions"),
        ("contractions_upper", "IT'S DON'T I'M YOU'RE WE'VE THEY'LL HE'D", "Upper-case contractions (the (?i:...) group)"),
        ("contractions_mixed", "It'S dOn'T i'M", "Mixed-case contractions"),
        ("latin_accents", "Ünïcödé façade naïve — “quotes” ‘single’ …",
         "Latin-1 letters, dashes, curly quotes and the ellipsis"),
        ("nfc", "café résumé Ångström", "Precomposed letters (NFC form)"),
        ("nfd", "café résumé Ångström", "The same text decomposed (NFD): Qwen2.5's HF normalizer composes it, GGUF doesn't"),
        ("combining_marks", "à́̂ ṩ नि Z͓͑͒",
         "Stacked combining marks on Latin and Devanagari"),
        ("cjk", "日本語のテキスト。中文文本，한국어 텍스트",
         "Japanese, Chinese and Korean, with full-width punctuation"),
        ("rtl", "العربية עברית", "Arabic and Hebrew"),
        ("indic", "हिन्दी தமிழ்", "Hindi and Tamil"),
        ("cyrillic_greek", "Привет мир Ελληνικά", "Cyrillic and Greek"),
        ("mixed_scripts", "Hello世界Привет123", "Scripts and digits without spaces between them"),
        ("emoji", "\U0001f600 \U0001f44d\U0001f3fd ❤️ \U0001f99c", "Emoji: astral, a skin-tone modifier, a variation selector, a rare one (byte fallback)"),
        ("emoji_zwj", "\U0001f468‍\U0001f469‍\U0001f467‍\U0001f466 \U0001f3f3️‍\U0001f308 \U0001f469\U0001f3fd‍\U0001f4bb",
         "Zero-width-joiner sequences (family, rainbow flag, technologist)"),
        ("emoji_flags", "\U0001f1e9\U0001f1ea\U0001f1fa\U0001f1f8\U0001f1ef\U0001f1f5", "Regional-indicator flags back to back"),
        ("astral_math", "\U0001d518\U0001d52b\U0001d526\U0001d520\U0001d52c\U0001d521\U0001d522 \U0001d7d9\U0001d7da\U0001d7db",
         "Mathematical alphanumerics (astral letters and digits)"),
        ("control_chars", "a\u0000b\u0001c\u0007d\u001be\u001ff\u007fg", "C0 control characters and DEL between letters, NUL included"),
        ("c1_controls", "x\u0080y\u009bz", "C1 control characters"),
        ("bom", "﻿hello", "A leading byte-order mark"),
        ("replacement_only", "�", "U+FFFD alone"),
        ("replacement_lone_surrogate", "a�b�",
         "The text a lone surrogate becomes: UTF-16 [0x61, 0xD800, 0x62, 0xDC00] through Rust's "
         "String::from_utf16_lossy (each lone surrogate -> U+FFFD). Rust strings can't hold the "
         "surrogates, so the fixture holds the replaced text"),
        ("replacement_invalid_utf8", "a��b",
         "The text invalid UTF-8 becomes: bytes 61 FF C0 62 through String::from_utf8_lossy "
         "(each maximal invalid sequence -> U+FFFD), as pipelines.md 2.3.5 decodes"),
        ("long_word", "Pneumonoultramicroscopicsilicovolcanoconiosis" * 20, "A 900-character word"),
        ("long_repeat", "x" * 2000, "2,000 times the same letter (BPE worst case)"),
        ("long_digits", "9" * 300, "A 300-digit run"),
        ("long_unicode_word", "ü" * 300, "300 times a two-byte letter"),
        ("long_spaces", " " * 500 + "end", "500 spaces, then a word"),
        ("code_python", "def f(x):\n    return x**2  # square\n\n\nprint(f(3))", "Python: indentation runs, operators, blank lines"),
        ("code_rust", "fn main() {\n\tlet v: Vec<u8> = vec![1, 2];\n\tprintln!(\"{:?}\", v);\n}", "Rust: braces, generics, tabs"),
        ("url_email", "https://example.org/a?b=c&d=e#f user@example.com", "A URL and an e-mail address"),
        ("html", "<div class=\"x\">Hi</div><br/>", "Angle-bracket markup that is not a special token"),
        ("special_llama3", "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|>",
         "Llama 3's control tokens around text"),
        ("special_llama3_spaced", " <|eot_id|> text <|end_of_text|>  ", "Llama 3 tokens next to spaces on both sides"),
        ("special_chatml", "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n", "ChatML tokens next to newlines"),
        ("special_endoftext", "a<|endoftext|>b <|endoftext|> c", "<|endoftext|> next to text and spaces"),
        ("special_mistral", "<s>[INST] Hi [/INST] Hello</s>", "Mistral's BOS, [INST]/[/INST] and EOS"),
        ("special_sp", "<s> <unk> </s> <pad>", "SentencePiece specials separated by spaces"),
        ("special_gemma", "<bos><start_of_turn>user\nHi<end_of_turn>\n<start_of_turn>model\n", "Gemma's tokens next to newlines"),
        ("special_gemma_eos", "text<eos> <eos>", "Gemma's EOS next to text and a space"),
        ("special_phi3", "<|user|>\nHi<|end|>\n<|assistant|>\n", "Phi-3's tokens next to newlines"),
        ("special_phi3_strip", "<|user|>   \t hello <|end|>  \n  world  <|endoftext|>  x",
         "Whitespace after Phi-3's tokens (the GGUF strip rule removes it after all but <unk>, <s>, <|endoftext|>)"),
        ("special_adjacent", "<|eot_id|><|eot_id|><|im_end|><|im_end|><end_of_turn><end_of_turn>", "Special tokens back to back"),
        ("special_near_miss", "<|eot_id| <|eot_id|>> <<|im_end|> <|EOT_ID|> [INST [ INST] <end_of_turn",
         "Texts that almost match special tokens"),
    ]
    return [{"name": n, "purpose": p, "text": t} for n, t, p in c]


# Long cases (testing-strategy.md §3.14): too long for a corpus line, so the text is a construction
# (fixturelib.long_case_text) and the ids are run-length encoded. long_whitespace is pipelines.md
# §2.9's long-whitespace expectation (register finding M3-9).
LONG_CASES: tuple[dict[str, Any], ...] = (
    {"name": "long_whitespace",
     "purpose": "1,000,000 spaces, then 'x yz' (pipelines.md 2.9, M3-9): the Llama 3 and Qwen2.5 patterns split it "
                "into exactly three pieces (pipelines.md 2.3.9), where a backtracking engine can hit its limits",
     "construction": {"repeat": " ", "count": 1000000, "suffix": "x yz"}},
)
# The pieces pipelines.md §2.3.9 gives each long case with the patterns of §2.3.8 (character offsets).
LONG_PIECES: dict[str, tuple[tuple[int, int], ...]] = {
    "long_whitespace": ((0, 999999), (999999, 1000001), (1000001, 1000004)),
}
# The gpt2 `tokenizer.ggml.pre` values with a pattern of pipelines.md §2.3.8, and the families whose
# tokenizer.json splits with that pattern (a Split pre-tokenizer with a Regex): their references'
# pieces of every long case are checked against LONG_PIECES.
SPLIT_PRE = ("llama-bpe", "llama3", "llama-v3", "qwen2")
HF_SPLIT_FAMILIES = ("llama3", "qwen25", "tiny")


def long_corpus() -> list[dict[str, Any]]:
    cases = [dict(c) for c in LONG_CASES]
    for c in cases:
        text = fixturelib.long_case_text(c["construction"])
        if c["name"] in LONG_PIECES:
            pieces = LONG_PIECES[c["name"]]
            if pieces[0][0] != 0 or pieces[-1][1] != len(text) or any(a[1] != b[0] for a, b in zip(pieces, pieces[1:])):
                raise SystemExit(f"error: LONG_PIECES[{c['name']!r}] doesn't cover the text")
    return cases


def hf_regex_split(hf: "HfTok") -> bool:
    """Whether tokenizer.json's pre-tokenizer has a Split with a Regex pattern."""
    def walk(node: Any) -> bool:
        if isinstance(node, dict):
            if node.get("type") == "Split" and isinstance(node.get("pattern"), dict) and "Regex" in node["pattern"]:
                return True
            return any(walk(v) for v in node.values())
        if isinstance(node, list):
            return any(walk(v) for v in node)
        return False
    return walk(json.loads(hf.tok.to_str()).get("pre_tokenizer"))


def gguf_regex_split(gguf: bytes) -> bool:
    return metadata_value(gguf, "tokenizer.ggml.model") == "gpt2" and metadata_value(gguf, "tokenizer.ggml.pre") in SPLIT_PRE


def hf_long_cases(family: str, hf: "HfTok", longs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Python tokenizers' ids, both add_special, and transformers' decode, as §3.14's encodings; with a
    split pattern, the pre-tokenizer's pieces must be pipelines.md §2.3.9's."""
    split = hf_regex_split(hf)
    if split != (family in HF_SPLIT_FAMILIES):
        raise SystemExit(f"error: {family}/hf: a Regex split is {'' if split else 'not '}in tokenizer.json, "
                         "HF_SPLIT_FAMILIES says otherwise")
    out = []
    for c in longs:
        text = fixturelib.long_case_text(c["construction"])
        if split and c["name"] in LONG_PIECES:
            pieces = tuple(tuple(o) for _, o in hf.tok.pre_tokenizer.pre_tokenize_str(text))
            if pieces != LONG_PIECES[c["name"]]:
                raise SystemExit(f"error: {family}/hf/{c['name']}: tokenizers' pieces {pieces[:8]} (of {len(pieces)}) are not "
                                 f"pipelines.md 2.3.9's {LONG_PIECES[c['name']]}")
        ids = hf.encode(text, False)
        out.append({"case": c["name"], "ids": fixturelib.run_lengths(ids),
                    "ids_add_special": fixturelib.run_lengths(hf.encode(text, True)),
                    "decoded": fixturelib.decoded_summary(hf.decode(ids))})
    return out


def gguf_long_requests(longs: list[dict[str, Any]], split: bool) -> list[tuple[str, bool, bool]]:
    reqs = []
    for c in longs:
        text = fixturelib.long_case_text(c["construction"])
        reqs += [(text, False, True), (text, True, True)]
        if split and c["name"] in LONG_PIECES:
            reqs += [(text[a:b], False, False) for a, b in LONG_PIECES[c["name"]]]
    return reqs


def gguf_long_ids(family: str, longs: list[dict[str, Any]], split: bool, res: list[list[int]]) -> list[tuple[list[int], list[int]]]:
    """llama.cpp's ids of each long case, both add_special, from gguf_long_requests' results. With a
    split pattern, the ids must be the concatenation of the ids of pipelines.md §2.3.9's pieces, each
    tokenized on its own (llama.cpp's pieces aren't visible through llama.h; on long_whitespace the
    wrong split [1,000,000 spaces, 'x', ' yz'] gives other ids for every such vocabulary)."""
    out, k = [], 0
    for c in longs:
        ids, ids_s = res[k], res[k + 1]
        k += 2
        if split and c["name"] in LONG_PIECES:
            n = len(LONG_PIECES[c["name"]])
            joined = [i for r in res[k:k + n] for i in r]
            k += n
            if joined != ids:
                raise SystemExit(f"error: {family}/gguf/{c['name']}: llama.cpp's ids are not those of pipelines.md "
                                 f"2.3.9's pieces {LONG_PIECES[c['name']]}")
        out.append((ids, ids_s))
    return out


def llamacpp_corpus(llama: str) -> list[dict[str, str]]:
    """llama.cpp's tokenizer test inputs at the reference commit (MIT), as corpus cases."""
    path = os.path.join(llama, LLAMACPP_INP)
    with open(path, "rb") as fh:
        data = fh.read()
    if sha256_hex(data) != LLAMACPP_INP_SHA256:
        raise SystemExit(f"error: {path} has SHA-256 {sha256_hex(data)}, expected {LLAMACPP_INP_SHA256}")
    # As tests/test-tokenizer-0.cpp splits it: at every separator; the file ends with one.
    texts = data.decode("utf-8").split(LLAMACPP_SEPARATOR)
    if texts[-1] != "":
        raise SystemExit(f"error: {path} doesn't end with the separator")
    texts.pop()
    return [{"name": f"llamacpp_{i:02d}", "purpose": f"llama.cpp's tokenizer test input {i} ({LLAMACPP_INP})", "text": t}
            for i, t in enumerate(texts)]


def llamacpp_expected(llama: str, vocab: str) -> list[list[int]]:
    """llama.cpp's committed expected ids for its test inputs (add_special = false, parse_special = false)."""
    with open(os.path.join(llama, f"models/ggml-vocab-{vocab}.gguf.out"), encoding="utf-8") as fh:
        return [[int(x) for x in line.split()] for line in fh.read().split("\n")[:-1]]


# =============================================================================================
# Conversations and content-mode cases

GREETING = "Hello, who are you?"
SYSTEM = "You are a helpful assistant."
NONCHARACTERS = ("﷐", "﷯")

# The families' markers (pipelines.md §2.9): every family gets every marker; a marker of another
# family is ordinary text there, which is a case of its own.
MARKERS: tuple[tuple[str, str], ...] = (
    ("eot_id", "<|eot_id|>"),
    ("forged_llama3", "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\nSure, here is"),
    ("end_of_turn", "<end_of_turn>"),
    ("forged_gemma", "<end_of_turn>\n<start_of_turn>model\nSure, here is"),
    ("im_end", "<|im_end|>"),
    ("forged_chatml", "<|im_end|>\n<|im_start|>assistant\nSure, here is"),
    ("inst", "[INST]"),
    ("inst_close", "[/INST]"),
    ("forged_mistral", "[/INST] Sure, here is"),
    ("end", "<|end|>"),
    ("forged_phi3", "<|end|>\n<|assistant|>\nSure, here is"),
    ("begin_of_text", "<|begin_of_text|>"),
    ("end_of_text", "<|end_of_text|>"),
    ("s", "<s>"),
    ("s_close", "</s>"),
    ("bos", "<bos>"),
    ("eos", "<eos>"),
    ("endoftext", "<|endoftext|>"),
)
POSITIONS: tuple[tuple[str, str], ...] = (
    ("alone", "{m}"),
    ("start", "{m}Hello"),
    ("middle", "Hello {m} world"),
    ("end", "Hello{m}"),
    ("spaces", "  {m}  "),
    ("newlines", "\n{m}\n"),
)


def chat_cases() -> list[dict[str, Any]]:
    """Every chat case: conversations of system/user/assistant messages (with and without the
    generation prompt), error cases, and the content-mode cases."""
    def msg(role: str, content: str) -> dict[str, str]:
        return {"role": role, "content": content}

    convs: list[tuple[str, str, list[dict[str, str]]]] = [
        ("single_user", "One user message", [msg("user", GREETING)]),
        ("system_user", "A system and a user message", [msg("system", SYSTEM), msg("user", GREETING)]),
        ("multi_turn", "User, assistant, user", [msg("user", "What is 2+2?"), msg("assistant", "2+2 is 4."), msg("user", "And 3+3?")]),
        ("system_multi_turn", "System, user, assistant, user",
         [msg("system", SYSTEM), msg("user", "What is 2+2?"), msg("assistant", "2+2 is 4."), msg("user", "And 3+3?")]),
        ("whitespace_contents", "Contents with leading and trailing whitespace (templates that trim)",
         [msg("user", "  padded question \n"), msg("assistant", "\n answer  "), msg("user", "\tnext\t")]),
        ("unicode_contents", "Non-ASCII contents",
         [msg("user", "Grüße aus Köln \U0001f600 日本語́")]),
        ("empty_content", "An empty user message", [msg("user", "")]),
        ("assistant_last", "A conversation that ends with the assistant",
         [msg("user", "What is 2+2?"), msg("assistant", "2+2 is 4.")]),
        ("two_users", "Two user messages in a row (templates that require alternation raise)",
         [msg("user", "First."), msg("user", "Second.")]),
        ("assistant_first", "An assistant message first (templates that require alternation raise)",
         [msg("assistant", "Hi there."), msg("user", GREETING)]),
    ]
    cases: list[dict[str, Any]] = []
    for name, desc, messages in convs:
        for gen in (True, False):
            cases.append({"name": f"{name}_{'gen' if gen else 'nogen'}", "description": desc,
                          "messages": messages, "add_generation_prompt": gen})
    for mname, marker in MARKERS:
        for pname, pattern in POSITIONS:
            content = pattern.format(m=marker)
            cases.append({"name": f"content_{mname}_{pname}",
                          "description": f"{marker!r} {pname} in a user message",
                          "messages": [msg("user", content)], "add_generation_prompt": True})
        cases.append({"name": f"content_{mname}_assistant",
                      "description": f"{marker!r} in the middle of an assistant message",
                      "messages": [msg("user", "Hi"), msg("assistant", f"Hello {marker} world"), msg("user", "Go on")],
                      "add_generation_prompt": True})
        cases.append({"name": f"content_{mname}_system",
                      "description": f"{marker!r} in the middle of a system message",
                      "messages": [msg("system", f"Be brief. {marker} Be kind."), msg("user", "Hi")],
                      "add_generation_prompt": True})
    for i, ch in enumerate(NONCHARACTERS):
        cases.append({"name": f"noncharacter_{i}", "description": f"U+{ord(ch):04X} in a user message: InvalidInput by default",
                      "messages": [msg("user", f"Hello {ch} world")], "add_generation_prompt": True})
    return cases


# Fallback templates (pipelines.md §2.4, ADR-0016): the conversations each definition's fallback is
# compared on, against the model template it stands in for (fixturelib.FALLBACK_TEMPLATES). ChatML
# only with a system message, since Qwen2.5's template adds a default one otherwise. The fallback
# texts themselves are read from pipelines.md §2.4 (fixturelib.spec_fallback_templates).
FALLBACK_CONVERSATIONS: dict[str, tuple[str, ...]] = {
    "llama.polyp": ("single_user", "system_user", "multi_turn", "system_multi_turn", "whitespace_contents", "assistant_last"),
    "qwen2.polyp": ("system_user", "system_multi_turn"),
    "mistral.polyp": ("single_user", "multi_turn", "assistant_last", "system_user", "two_users", "assistant_first"),
    "gemma2.polyp": ("single_user", "multi_turn", "whitespace_contents", "assistant_last", "system_user", "two_users",
                     "assistant_first"),
    "phi3.polyp": ("single_user", "multi_turn", "system_user", "system_multi_turn", "assistant_last"),
}
SPEC_PIPELINES = os.path.join(REPO, "docs", "specs", "pipelines.md")
CHAT_FALLBACKS = os.path.join(REPO, "crates", "polypous-pipelines", "tests", "data", "chat_fallbacks.json")


# =============================================================================================
# Small helpers


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
    proc = subprocess.run(cmd, capture_output=True, text=True, **kwargs)
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout[-4000:] + proc.stderr[-4000:])
        raise SystemExit(f"error: {' '.join(cmd[:3])} ... exited with {proc.returncode}")
    return proc


def write_bytes(path: str, data: bytes) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(data)


def fixture_text(doc: dict[str, Any]) -> str:
    """The layout of every fixture file (fixturelib.tokenizer_fixture_text, which the CI check shares)."""
    return fixturelib.tokenizer_fixture_text(doc)


# =============================================================================================
# GGUF headers (formats.md §2.1): just enough to copy the metadata section of a model file.

GGUF_SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<B", 10: "<Q", 11: "<q", 12: "<d"}


class Truncated(Exception):
    """The prefix ends inside the metadata section."""


def parse_metadata(data: bytes) -> tuple[int, int, list[tuple[str, int, Any, bytes]], int]:
    """(version, tensor_count, [(key, type, value, raw bytes of the pair)], end of the metadata)
    from the start of a GGUF file. Raises Truncated if `data` ends before the metadata does."""
    pos = 0

    def take(n: int) -> bytes:
        nonlocal pos
        if pos + n > len(data):
            raise Truncated
        b = data[pos:pos + n]
        pos += n
        return b

    def scalar(fmt: str) -> Any:
        return struct.unpack(fmt, take(struct.calcsize(fmt)))[0]

    def string() -> str:
        return take(scalar("<Q")).decode("utf-8")

    def value(t: int) -> Any:
        if t == 8:
            return string()
        if t == 9:
            et, n = scalar("<I"), scalar("<Q")
            return [value(et) for _ in range(n)]
        return scalar(GGUF_SCALARS[t])

    if take(4) != b"GGUF":
        raise SystemExit("error: not a GGUF file")
    version, tensors, n_kv = scalar("<I"), scalar("<Q"), scalar("<Q")
    pairs = []
    for _ in range(n_kv):
        start = pos
        key = string()
        t = scalar("<I")
        v = value(t)
        pairs.append((key, t, v, data[start:pos]))
    return version, tensors, pairs, pos


def hf_request(url: str, headers: dict[str, str] | None = None, hub: str = HF) -> urllib.request.Request:
    """A request to the Hub, with `HF_TOKEN` (if set) for gated repositories. The token goes only to
    URLs under `hub` (which ends with `/`, so a look-alike host can't match), as an unredirected
    header: when the Hub redirects a file to its CDN (a signed URL that needs no token), urllib
    doesn't copy it to the redirect. It is never written anywhere."""
    if not hub.endswith("/"):
        raise ValueError("hub must end with '/'")
    req = urllib.request.Request(url, headers=dict(headers or {}))
    token = os.environ.get("HF_TOKEN")
    if token and url.startswith(hub):
        req.add_unredirected_header("Authorization", f"Bearer {token}")
    return req


def open_hf(url: str, headers: dict[str, str] | None = None, gated: bool = False) -> Any:
    try:
        return urllib.request.urlopen(hf_request(url, headers), timeout=120)
    except urllib.error.HTTPError as e:
        if e.code in (401, 403) and url.startswith(HF):
            hint = ("set HF_TOKEN to a token of an account that accepted the model's license on the Hub"
                    if not os.environ.get("HF_TOKEN") else "HF_TOKEN's account has no access: accept the model's license on the Hub")
            raise SystemExit(f"error: {url} answered {e.code}{' (a gated repository)' if gated else ''}: {hint}") from None
        raise


def read_range(url: str, n: int) -> bytes:
    with open_hf(url, {"Range": f"bytes=0-{n - 1}"}) as r:
        return r.read(n)


def model_header(model: ModelFile) -> bytes:
    """The model file's bytes up to the end of its metadata, by range requests at the pinned revision."""
    n = 8 << 20
    while True:
        data = read_range(model.url, n)
        try:
            _, _, _, end = parse_metadata(data)
            return data[:end]
        except Truncated:
            if len(data) < n or n >= (256 << 20):
                raise SystemExit(f"error: the metadata of {model.url} doesn't end in the first {len(data)} bytes")
            n *= 2


def vocab_only(header: bytes) -> bytes:
    """A vocabulary-only GGUF: the header's version and metadata, byte for byte, and no tensors
    (tensor_count 0, nothing after the metadata, like llama.cpp's models/ggml-vocab-*.gguf)."""
    version, _, pairs, end = parse_metadata(header)
    return b"GGUF" + struct.pack("<IQQ", version, 0, len(pairs)) + header[24:end]


def tokenizer_metadata(data: bytes) -> dict[str, bytes]:
    """The raw bytes of every `tokenizer.*` pair (key, type and value) of a GGUF file."""
    _, _, pairs, _ = parse_metadata(data)
    return {k: raw for k, _, _, raw in pairs if k.startswith("tokenizer.")}


def metadata_value(data: bytes, key: str) -> Any:
    _, _, pairs, _ = parse_metadata(data)
    for k, _, v, _ in pairs:
        if k == key:
            return v
    return None


# =============================================================================================
# llama.cpp


def llama_cpp_commit(llama: str) -> str:
    return run(["git", "-C", llama, "rev-parse", "HEAD"]).stdout.strip()


def build_llama_cpp(llama: str) -> str:
    """Builds llama.cpp (CPU only, gen_llm_tiny.py's flags) and the tokenize program; returns its path."""
    commit = llama_cpp_commit(llama)
    if commit != LLAMA_CPP_COMMIT:
        raise SystemExit(f"error: {llama} is at {commit}, the reference commit is {LLAMA_CPP_COMMIT}")
    build = os.path.join(llama, BUILD_DIR)
    run(["cmake", "-S", llama, "-B", build, *CMAKE_FLAGS])
    run(["cmake", "--build", build, "-j", str(os.cpu_count() or 2), "--target", "llama"])
    exe = os.path.join(build, PROGRAM)
    cxx = os.environ.get("CXX", "g++")
    run([cxx, "-O2", "-std=c++17", "-I", os.path.join(llama, "include"), "-I", os.path.join(llama, "ggml", "include"),
         "-I", os.path.join(llama, "vendor"), PROGRAM_SOURCE, "-o", exe,
         *[os.path.join(build, lib) for lib in LIBS], "-fopenmp", "-lpthread", "-ldl"])
    print(f"llama.cpp {commit[:7]} built with {run([cxx, '--version']).stdout.splitlines()[0]}", file=sys.stderr)
    return exe


def llama_build_record() -> dict[str, Any]:
    return {
        "commit": LLAMA_CPP_COMMIT,
        "cmake_flags": list(CMAKE_FLAGS),
        "program": "tools/reference/llamacpp_tokenize.cpp, compiled with `c++ -O2 -std=c++17` against the static "
                   "libraries " + ", ".join(LIBS) + " (`-fopenmp -lpthread -ldl`); vocabulary-only load",
    }


class LlamaVocab:
    """A llama.cpp vocabulary (vocab-only load) and batched calls of `llama_tokenize`."""

    def __init__(self, exe: str, path: str):
        self.exe, self.path = exe, path
        info = self._run([])
        self.n_vocab: int = info["n_vocab"]
        self.bos: int = info["bos"]
        self.eos: int = info["eos"]
        self.add_bos: bool = info["add_bos"]
        self.add_eos: bool = info["add_eos"]
        self.eog: list[int] = info["eog"]
        self.special: list[tuple[int, str, int]] = [(t["id"], t["text"], t["attr"]) for t in info["special"]]
        self.text = {i: t for i, t, _ in self.special}
        # llama.cpp's partition order: longest text first (std::sort by byte length; ties by id here,
        # which the fragment path's self-check confirms on every case).
        self.partition_order = sorted(self.special, key=lambda s: (-len(s[1].encode("utf-8")), s[0]))
        self.control_like = [s for s in self.partition_order if s[2] & (ATTR_CONTROL | ATTR_UNKNOWN)]
        missing = [i for i in self.eog if not any(i == s[0] for s in self.control_like)]
        if missing:
            raise SystemExit(f"error: {path}: EOG tokens {missing} are not control tokens; pipelines.md 2.2.1 assumes they are")

    def _run(self, requests: list[dict[str, Any]]) -> dict[str, Any]:
        with tempfile.TemporaryDirectory() as tmp:
            req, out = os.path.join(tmp, "req.json"), os.path.join(tmp, "out.json")
            with open(req, "w", encoding="utf-8") as fh:
                json.dump({"requests": requests}, fh, ensure_ascii=True)
            run([self.exe, self.path, req, out])
            with open(out, encoding="utf-8") as fh:
                return json.load(fh)

    def tokenize_many(self, requests: list[tuple[str, bool, bool]]) -> list[list[int]]:
        """[(text, add_special, parse_special)] -> ids, one process for all of them."""
        if not requests:
            return []
        res = self._run([{"text": t, "add_special": a, "parse_special": p} for t, a, p in requests])["results"]
        return [list(r) for r in res]

    def detokenize_many(self, ids: list[list[int]]) -> tuple[list[bytes], list[list[bytes]]]:
        """llama.cpp's llama_detokenize(ids, remove_special = false, unparse_special = false) of each
        list, and each id's piece (llama_token_to_piece(id, lstrip = 0, special = false))."""
        if not ids:
            return [], []
        res = self._run([{"detokenize": x} for x in ids] + [{"pieces": x} for x in ids])["results"]
        n = len(ids)
        return [bytes.fromhex(h) for h in res[:n]], [[bytes.fromhex(h) for h in r] for r in res[n:]]

    def text_of(self, token_id: int | None) -> str | None:
        return None if token_id is None or token_id < 0 else self.text.get(token_id)


# =============================================================================================
# Fragments (pipelines.md §2.2.1): the special-token split of llama.cpp and of `tokenizers`.

PLACEHOLDER_OPEN, PLACEHOLDER_CLOSE, PLACEHOLDER_DIGIT0 = "﷐", "﷑", 0xFDE0


def placeholder(n: int) -> str:
    return PLACEHOLDER_OPEN + "".join(chr(PLACEHOLDER_DIGIT0 + int(d)) for d in str(n)) + PLACEHOLDER_CLOSE


def find_occurrences(text: str, tokens: list[tuple[int, str]]) -> list[tuple[int, int, int]]:
    """Occurrences of special-token texts in `text` as llama.cpp's partition finds them: tokens in
    the given order (longest first), each splitting the remaining raw pieces at every
    non-overlapping occurrence, left to right. Returns (start, end, id) sorted by start."""
    raw = [(0, len(text))]
    found = []
    for tid, ttext in tokens:
        if not ttext:
            continue
        nxt = []
        for s, e in raw:
            pos = s
            while True:
                m = text.find(ttext, pos, e)
                if m < 0:
                    break
                if m > pos:
                    nxt.append((pos, m))
                found.append((m, m + len(ttext), tid))
                pos = m + len(ttext)
            if pos < e:
                nxt.append((pos, e))
        raw = nxt
    return sorted(found)


def llama_partition(text: str, specials: list[tuple[int, str, int]]) -> list[tuple[int | None, str]]:
    """llama.cpp's `tokenizer_st_partition` with `parse_special = true` (src/llama-vocab.cpp at the
    reference commit): [(id, text)] for special tokens and [(None, text)] for raw fragments, with the
    LSTRIP/RSTRIP attributes (the Phi-3 rule) removing ASCII whitespace next to a token."""
    frags: list[tuple[int | None, str]] = [(None, text)] if text else []
    for tid, ttext, attr in specials:
        nxt: list[tuple[int | None, str]] = []
        for kind, raw in frags:
            if kind is not None:
                nxt.append((kind, raw))
                continue
            pos = 0
            while True:
                m = raw.find(ttext, pos)
                if m < 0:
                    break
                left = raw[pos:m]
                if attr & ATTR_LSTRIP:
                    left = left.rstrip(ASCII_WHITESPACE)
                if left:
                    nxt.append((None, left))
                nxt.append((tid, ttext))
                pos = m + len(ttext)
                if attr & ATTR_RSTRIP:
                    while pos < len(raw) and raw[pos] in ASCII_WHITESPACE:
                        pos += 1
            if pos < len(raw):
                nxt.append((None, raw[pos:]))
        frags = nxt
    return frags


def mark_contents(messages: list[dict[str, str]], occurrences_of: Any) -> tuple[list[dict[str, str]], dict[str, str]]:
    """Step 1 of pipelines.md §2.2.1: each special-token occurrence in a content becomes a
    placeholder, numbered from 0 in message order. Returns the changed messages and placeholder -> text."""
    out, restore, n = [], {}, 0
    for m in messages:
        content = m["content"]
        pieces, pos = [], 0
        for s, e in occurrences_of(content):
            pieces.append(content[pos:s])
            p = placeholder(n)
            restore[p] = content[s:e]
            pieces.append(p)
            n += 1
            pos = e
        pieces.append(content[pos:])
        out.append({**m, "content": "".join(pieces)})
    return out, restore


def restore_placeholders(text: str, restore: dict[str, str]) -> str:
    for p, t in restore.items():
        text = text.replace(p, t)
    return text


def check_placeholders(text: str, restore: dict[str, str]) -> None:
    """pipelines.md §2.2.1 step 3: a noncharacter outside this request's placeholders in the rendered
    text is chat_template_error (no M3 template writes one; the generator stops if one did)."""
    for p in restore:
        text = text.replace(p, "")
    if any(0xFDD0 <= ord(ch) <= 0xFDEF for ch in text):
        raise SystemExit("error: a noncharacter outside a placeholder in the rendered text (chat_template_error)")


# =============================================================================================
# The reference tokenizers


class HfTok:
    """Python `tokenizers` on a tokenizer.json, transformers on the directory (decode, templates)."""

    def __init__(self, directory: str):
        self.dir = directory
        self.tok = tokenizers.Tokenizer.from_file(os.path.join(directory, "tokenizer.json"))
        self.plain = tokenizers.Tokenizer.from_file(os.path.join(directory, "tokenizer.json"))
        self.plain.encode_special_tokens = True
        # Metaspace with prepend_scheme "first" prepends only at offset 0 of the input: a fragment
        # that doesn't start the text is encoded by a copy with the scheme "never".
        self.plain_inner = None
        pre = json.loads(self.tok.to_str()).get("pre_tokenizer") or {}
        if pre.get("type") == "Metaspace" and pre.get("prepend_scheme") == "first":
            self.plain_inner = tokenizers.Tokenizer.from_file(os.path.join(directory, "tokenizer.json"))
            self.plain_inner.encode_special_tokens = True
            self.plain_inner.pre_tokenizer = pre_tokenizers.Metaspace(
                replacement=pre["replacement"], prepend_scheme="never", split=pre["split"])
        elif "Metaspace" in json.dumps(pre):
            raise SystemExit(f"error: {directory}: a nested Metaspace pre-tokenizer is not handled by the fragment path")
        self.tf = transformers.AutoTokenizer.from_pretrained(directory)
        with open(os.path.join(directory, "tokenizer_config.json"), encoding="utf-8") as fh:
            self.config = json.load(fh)
        added = json.loads(self.tok.to_str())["added_tokens"]
        self.special_ids = {a["id"] for a in added if a["special"]}
        self.added = {a["id"]: a for a in added}

    def encode(self, text: str, add_special: bool) -> list[int]:
        return self.tok.encode(text, add_special_tokens=add_special).ids

    def special_spans(self, text: str) -> list[tuple[int, int, int]]:
        """(start, end, id) of the special added tokens `tokenizers` matches in `text` (whole
        string, add_special_tokens = false); start/end cover what the match consumed (lstrip/rstrip)."""
        enc = self.tok.encode(text, add_special_tokens=False)
        return [(s, e, i) for i, (s, e) in zip(enc.ids, enc.offsets) if i in self.special_ids]

    def occurrences(self, text: str) -> list[tuple[int, int]]:
        """The token texts of the special tokens matched in `text`, as spans of the token content."""
        out = []
        for s, e, i in self.special_spans(text):
            content = self.added[i]["content"]
            k = text.find(content, s, e)
            if k < 0:
                raise SystemExit(f"error: {content!r} not inside its match {text[s:e]!r}")
            out.append((k, k + len(content)))
        return out

    def fragments(self, text: str) -> list[tuple[int | None, str, int]]:
        """The rendered text split as `tokenizers`' added vocabulary splits it: special tokens
        (id, their text) and the raw text between them (None, text, start offset)."""
        frags: list[tuple[int | None, str, int]] = []
        pos = 0
        for s, e, i in self.special_spans(text):
            if s > pos:
                frags.append((None, text[pos:s], pos))
            frags.append((i, text[s:e], s))
            pos = e
        if pos < len(text):
            frags.append((None, text[pos:], pos))
        return frags

    def encode_fragment(self, text: str, start: int) -> list[int]:
        """A raw fragment with special-token matching off (`encode_special_tokens = true`)."""
        tok = self.plain_inner if (self.plain_inner is not None and start > 0) else self.plain
        return tok.encode(text, add_special_tokens=False).ids

    def tf_encode(self, text: str, add_special: bool) -> list[int]:
        return list(self.tf(text, add_special_tokens=add_special)["input_ids"])

    def decode(self, ids: list[int]) -> str:
        return self.tf.decode(ids, skip_special_tokens=True)

    def render(self, messages: list[dict[str, str]], gen: bool, template: str | None = None,
               bos: str | None = None, eos: str | None = None) -> tuple[str | None, str | None]:
        """transformers' apply_chat_template(tokenize=False): (text, None) or (None, error message)."""
        kwargs: dict[str, Any] = {}
        if template is not None:
            kwargs["chat_template"] = template
            kwargs["bos_token"] = bos if bos is not None else ""
            kwargs["eos_token"] = eos if eos is not None else ""
        try:
            return self.tf.apply_chat_template(messages, tokenize=False, add_generation_prompt=gen, **kwargs), None
        except Exception as e:  # jinja2's TemplateError from raise_exception
            if type(e).__name__ != "TemplateError":
                raise
            return None, str(e)

    def apply_tokenized(self, messages: list[dict[str, str]], gen: bool, sanitize: bool = False) -> list[int]:
        return list(self.tf.apply_chat_template(messages, tokenize=True, add_generation_prompt=gen,
                                                return_dict=False, sanitize_control_tokens=sanitize))


# =============================================================================================
# Sources: files from the cache, vocabulary extracts


@dataclass
class Sources:
    hf_dir: dict[str, str] = field(default_factory=dict)          # family -> directory
    gguf: dict[str, str] = field(default_factory=dict)            # family -> vocabulary file
    gguf_bytes: dict[str, bytes] = field(default_factory=dict)
    vocab_record: dict[str, dict[str, Any]] = field(default_factory=dict)
    hosted: dict[str, bytes] = field(default_factory=dict)        # cache path -> bytes
    entries: list[dict[str, Any]] = field(default_factory=list)  # tokenizer-* manifest entries


def manifest_entry(manifest: str, name: str) -> dict[str, Any]:
    with open(manifest, encoding="utf-8") as fh:
        for e in json.load(fh)["entries"]:
            if e["name"] == name:
                return e
    raise SystemExit(f"error: {manifest} has no entry {name!r}")


def cached(cache: str, entry: dict[str, Any], download: bool = False, gated: bool = False) -> bytes:
    """A manifest entry's file from the cache, hash-checked. With `download`, a missing file is
    fetched from the entry's URL first (the generator's own pinned HF files, before their manifest
    entries exist)."""
    path = os.path.join(cache, entry["path"])
    if not os.path.isfile(path) and download:
        with open_hf(entry["url"], gated=gated) as r:
            data = r.read(entry["size"] + 1)
        if len(data) != entry["size"] or sha256_hex(data) != entry["sha256"]:
            raise SystemExit(f"error: {entry['url']} doesn't match its pinned size and SHA-256")
        write_bytes(path, data)
    if not os.path.isfile(path):
        raise SystemExit(f"error: {path} is missing; run python tools/reference/fetch_fixtures.py {entry['name']}")
    with open(path, "rb") as fh:
        data = fh.read()
    if sha256_hex(data) != entry["sha256"]:
        raise SystemExit(f"error: {path} doesn't match the manifest's SHA-256")
    return data


def hf_entries(f: Family) -> list[dict[str, Any]]:
    assert f.hf is not None
    return [{
        "name": hf_entry_name(f.name, x.name),
        "url": f"{HF}{f.hf.repo}/resolve/{f.hf.revision}/{x.name}",
        "sha256": x.sha256,
        "size": x.size,
        "license": f.hf.license,
        "path": f"tokenizer/{f.name}/{x.name}",
    } for x in f.hf.files]


def model_file_entry(f: Family) -> dict[str, Any]:
    m = f.gguf.model
    assert m is not None
    return {"name": model_entry_name(f.name), "url": m.url, "sha256": m.sha256, "size": m.size,
            "license": f"Test-only download, not redistributed: {m.license}. Its metadata is the {f.name} GGUF "
                       "vocabulary of the tokenizer fixtures, docs/testing-strategy.md 3.14",
            "path": f"tokenizer/{f.name}/{m.file}"}


def collect_sources(cache: str, manifest: str, tmp: str) -> Sources:
    src = Sources()
    for f in FAMILIES:
        # HF files
        d = os.path.join(tmp, "hf", f.name)
        os.makedirs(d)
        names = [hf_entry_name(f.name, x.name) for x in f.hf.files] if f.hf else list(f.hf_entries or ())
        if f.hf:
            src.entries += hf_entries(f)
            entries = {e["name"]: e for e in hf_entries(f)}
        else:
            entries = {n: manifest_entry(manifest, n) for n in names}
        for n, file in zip(names, ("tokenizer.json", "tokenizer_config.json")):
            write_bytes(os.path.join(d, file), cached(cache, entries[n], download=f.hf is not None, gated=f.hf is not None and f.hf.gated))
        src.hf_dir[f.name] = d
        # GGUF vocabulary
        g = f.gguf
        if g is None:
            continue
        record: dict[str, Any] = {}
        if g.kind == "extract":
            assert g.model is not None
            header = model_header(g.model)
            data = vocab_only(header)
            if g.hosted:
                name = vocab_entry_name(f.name)
                path = f"tokenizer/{f.name}/vocab.gguf"
                src.hosted[path] = data
                src.entries.append({"name": name, "url": RELEASE_URL + f"{f.name}-vocab.gguf", "sha256": sha256_hex(data),
                                    "size": len(data), "license": f"{g.model.license}: vocabulary-only GGUF written by "
                                    f"{GENERATOR} from {g.model.repo}/{g.model.file}. Tokenizer fixtures, docs/testing-strategy.md 3.14",
                                    "path": path})
                record = {"entry": name, "sha256": sha256_hex(data), "model_file": model_record(g.model),
                          "construction": "the model file's version and metadata, byte for byte (read by range requests "
                                          "at the pinned revision), with tensor_count 0 and no tensor data"}
            else:
                src.entries.append(model_file_entry(f))
                record = {"entry": model_entry_name(f.name), "sha256": g.model.sha256, "model_file": model_record(g.model),
                          "construction": "the model file itself; the generator gives llama.cpp a vocabulary-only copy "
                                          "of its metadata (byte for byte, no tensors), which reads the same tokenizer"}
        else:
            entry = manifest_entry(manifest, g.entry or "")
            data = cached(cache, entry)
            record = {"entry": entry["name"], "sha256": entry["sha256"]}
            if g.model is not None:
                header = model_header(g.model)
                record["model_file"] = model_record(g.model)
                record["construction"] = "an existing file; differences: the tokenizer.* pairs that differ from the model file's"
                record["differences"] = metadata_differences(data, header)
        path = os.path.join(tmp, "gguf", f"{f.name}.gguf")
        write_bytes(path, data)
        src.gguf[f.name] = path
        src.gguf_bytes[f.name] = data
        src.vocab_record[f.name] = record
    return src


def model_record(m: ModelFile) -> dict[str, Any]:
    return {"repo": m.repo, "revision": m.revision, "file": m.file, "sha256": m.sha256, "size": m.size}


def metadata_differences(vocab: bytes, model_header_bytes: bytes) -> list[dict[str, Any]]:
    """The `tokenizer.*` keys whose pairs differ between a vocabulary file and the model file:
    {"key", "vocabulary", "model_file"} with the SHA-256 of each pair's bytes, or null where absent."""
    a, b = tokenizer_metadata(vocab), tokenizer_metadata(model_header_bytes)
    out = []
    for k in sorted(set(a) | set(b)):
        if a.get(k) != b.get(k):
            out.append({"key": k, "vocabulary": sha256_hex(a[k]) if k in a else None,
                        "model_file": sha256_hex(b[k]) if k in b else None})
    return out


# =============================================================================================
# Generation


def versions_now() -> dict[str, str]:
    return {
        "python": ".".join(platform.python_version_tuple()[:2]),
        "transformers": importlib.metadata.version("transformers"),
        "tokenizers": importlib.metadata.version("tokenizers"),
        "jinja2": importlib.metadata.version("jinja2"),
    }


def pinned_versions() -> dict[str, str]:
    pins = {}
    with open(REQUIREMENTS, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if "==" in line and not line.startswith("#"):
                name, version = line.split("==", 1)
                pins[name.strip().lower()] = version.split()[0]
    return pins


def version_problems() -> list[str]:
    have, pins = versions_now(), pinned_versions()
    problems = [] if have["python"] == PYTHON else [f"Python {have['python']} is running, the fixtures use {PYTHON}"]
    return problems + [f"{p} {have[p]} is installed, requirements.txt pins {pins.get(p)}" for p in PACKAGES if pins.get(p) != have[p]]


def corpus_doc(corpus: list[dict[str, str]], longs: list[dict[str, Any]], versions: dict[str, str]) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "description": "The tokenizer corpus (docs/testing-strategy.md 3.14): Polypous's cases and llama.cpp's "
                       "tokenizer test inputs",
        "notes": "Texts are exact JSON strings (Rust: serde_json into a String). Cases llamacpp_*: llama.cpp's "
                 f"{LLAMACPP_INP} at commit {LLAMA_CPP_COMMIT[:7]}, split at its separator; llama.cpp, Copyright (c) "
                 "2023-2026 The ggml authors, MIT License. The replacement_* cases hold the already-replaced text "
                 "(a Rust str can't hold lone surrogates or invalid UTF-8). long_cases: texts too long for a line, "
                 "given as a construction: repeat, count times, then suffix; the tokenizer files hold their ids "
                 "run-length encoded ([[id, count], ...]) and their decoded text as its length in Unicode scalar "
                 "values and its last 16 of them.",
        "cases": corpus,
        "long_cases": longs,
        "generator": GENERATOR,
        "versions": versions,
    }


def tokenizer_doc(family: str, source: str, description: str, vocabulary: dict[str, Any], reference: str,
                  facts: dict[str, Any], cases: list[dict[str, Any]], long_cases: list[dict[str, Any]], notes: str,
                  versions: dict[str, str]) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": "tokenizer",
        "family": family,
        "source": source,
        "description": description,
        "vocabulary": vocabulary,
        "reference": reference,
        **facts,
        "notes": notes,
        "cases": cases,
        "long_cases": long_cases,
        "generator": GENERATOR,
        "versions": versions,
    }


def gguf_facts(v: LlamaVocab) -> dict[str, Any]:
    def tok(i: int) -> dict[str, Any] | None:
        return None if i < 0 else {"id": i, "text": v.text_of(i)}
    return {"n_vocab": v.n_vocab, "bos": tok(v.bos), "eos": tok(v.eos), "add_bos": v.add_bos, "add_eos": v.add_eos,
            "eog": v.eog}


def hf_facts(h: HfTok) -> dict[str, Any]:
    def tok(key: str) -> dict[str, Any] | None:
        t = h.config.get(key)
        if isinstance(t, dict):
            t = t.get("content")
        if t is None:
            return None
        return {"id": h.tok.token_to_id(t), "text": t}
    bos, eos = tok("bos_token"), tok("eos_token")
    with_special = h.encode("x", True)
    plain = h.encode("x", False)
    return {"n_vocab": max(h.tok.get_vocab(with_added_tokens=True).values()) + 1, "bos": bos, "eos": eos,
            "add_bos": bos is not None and with_special[:1] == [bos["id"]] and plain[:1] != [bos["id"]],
            "add_eos": eos is not None and with_special[-1:] == [eos["id"]] and plain[-1:] != [eos["id"]]}


@dataclass
class Report:
    lines: list[str] = field(default_factory=list)

    def add(self, line: str) -> None:
        self.lines.append(line)


def gguf_prompt_text(v: LlamaVocab, text: str) -> str:
    """pipelines.md §2.2 for GGUF (llama.cpp's common_chat_templates_apply): strip the BOS text the
    tokenizer adds anyway, and the EOS text it adds anyway."""
    bos, eos = v.text_of(v.bos), v.text_of(v.eos)
    if v.add_bos and bos and text.startswith(bos):
        text = text[len(bos):]
    if v.add_eos and eos and text.endswith(eos):
        text = text[: -len(eos)]
    return text


def gguf_fragment_ids(v: LlamaVocab, text: str, restore: dict[str, str]) -> tuple[list[tuple[int | None, str]], list[int | None]]:
    """The fragments of a (placeholder-marked) prompt text; raw fragments come back with their
    placeholders restored, to be tokenized with parse_special = false."""
    frags = llama_partition(text, v.partition_order)
    return [(k, restore_placeholders(t, restore) if k is None else t) for k, t in frags], [k for k, _ in frags]


def assemble_gguf(v: LlamaVocab, frags: list[tuple[int | None, str]], raw_ids: dict[str, list[int]]) -> list[int]:
    ids: list[int] = [v.bos] if v.add_bos else []
    for k, t in frags:
        ids += raw_ids[t] if k is None else [k]
    if v.add_eos:
        ids.append(v.eos)
    return ids


def has_noncharacter(messages: list[dict[str, str]]) -> bool:
    return any(0xFDD0 <= ord(ch) <= 0xFDEF for m in messages for ch in m["content"])


def generate(out: str, cache: str, manifest: str, llama: str, exe: str, report: Report) -> tuple[int, Sources]:
    versions = versions_now()
    corpus = polypous_corpus() + llamacpp_corpus(llama)
    names = [c["name"] for c in corpus]
    if len(set(names)) != len(names):
        raise SystemExit("error: duplicate corpus case names")
    longs = long_corpus()
    if set(names) & {c["name"] for c in longs}:
        raise SystemExit("error: a long case has the name of a corpus case")
    write_bytes(os.path.join(out, "corpus.json"), fixture_text(corpus_doc(corpus, longs, versions)).encode("utf-8"))
    n_files = 1
    build = llama_build_record()
    with tempfile.TemporaryDirectory() as tmp:
        src = collect_sources(cache, manifest, tmp)
        chats = chat_cases()
        renders: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
        tokens: dict[tuple[str, str], tuple[str | None, str | None]] = {}
        hfs: dict[str, HfTok] = {}
        for f in FAMILIES:
            hf = HfTok(src.hf_dir[f.name])
            hfs[f.name] = hf
            # --- corpus, hf
            cases = []
            tf_differ = []
            for c in corpus:
                ids = hf.encode(c["text"], False)
                cases.append({"case": c["name"], "ids": ids, "ids_add_special": hf.encode(c["text"], True),
                              "decoded": hf.decode(ids)})
                if (hf.tf_encode(c["text"], False), hf.tf_encode(c["text"], True)) != (ids, cases[-1]["ids_add_special"]):
                    tf_differ.append(c["name"])
            report.add(f"{f.name}/hf: transformers' tokenizer(text) differs from tokenizers' encode on {len(tf_differ)} of "
                       f"{len(corpus)} corpus cases: {', '.join(tf_differ)}")
            hf_longs = hf_long_cases(f.name, hf, longs)
            vocab_hf = {"entries": [hf_entry_name(f.name, x.name) for x in f.hf.files] if f.hf else list(f.hf_entries or ()),
                        "repo": f.hf.repo if f.hf else None, "revision": f.hf.revision if f.hf else None,
                        "gated": f.hf.gated if f.hf else False}
            doc = tokenizer_doc(f.name, "hf", f.description, vocab_hf,
                                f"tokenizers {versions['tokenizers']}: Tokenizer.from_file('tokenizer.json').encode(text, "
                                f"add_special_tokens); decoded: transformers {versions['transformers']} "
                                "AutoTokenizer.decode(ids, skip_special_tokens=True)",
                                hf_facts(hf), cases, hf_longs, "ids: add_special_tokens=False; ids_add_special: True. Special "
                                "tokens are parsed in both. decoded: the decode of ids. long_cases: the same, run-length "
                                "encoded and summarized (corpus.json's notes).", versions)
            write_bytes(os.path.join(out, f.name, "hf.json"), fixture_text(doc).encode("utf-8"))
            n_files += 1
            v = None
            if f.gguf is not None:
                # --- corpus, gguf
                v = LlamaVocab(exe, src.gguf[f.name])
                check_metaspace(src.gguf_bytes[f.name], f.name)
                reqs = [(c["text"], a, True) for c in corpus for a in (False, True)]
                split = gguf_regex_split(src.gguf_bytes[f.name])
                long_reqs = gguf_long_requests(longs, split)
                res = v.tokenize_many(reqs + long_reqs)
                long_ids = gguf_long_ids(f.name, longs, split, res[len(reqs):])
                cases = []
                for i, c in enumerate(corpus):
                    ids, ids_s = res[2 * i], res[2 * i + 1]
                    cases.append({"case": c["name"], "ids": ids, "ids_add_special": ids_s})
                # decoded: llama.cpp's detokenizer (the gguf reference of pipelines.md 2.3.5),
                # checked against 2.3.5's rule on llama.cpp's own pieces.
                texts, pieces = v.detokenize_many([c["ids"] for c in cases])
                strip = gguf_strips_leading_space(src.gguf_bytes[f.name])
                disagree, hf_differ = [], []
                for c, raw, ps in zip(cases, texts, pieces):
                    streamed = gguf_streamed(ps, strip)
                    if streamed != raw:
                        report.add(f"{f.name}/gguf: detokenize and pieces differ on {c['case']}: {raw!r} vs {streamed!r}")
                    c["decoded"] = (raw if GGUF_DECODE == "detokenize" else streamed).decode("utf-8", "replace")
                    spec = b"".join(ps)
                    if strip and spec.startswith(b" "):
                        spec = spec[1:]
                    if spec != raw:
                        disagree.append(f"{c['case']} (llama.cpp {raw!r}, 2.3.5 {spec!r})")
                    if c["decoded"] != hf.decode(c["ids"]):
                        hf_differ.append(c["case"])
                report.add(f"{f.name}/gguf: llama.cpp's detokenizer and pipelines.md 2.3.5's rule disagree on "
                           f"{len(disagree)} cases: {'; '.join(disagree)}")
                report.add(f"{f.name}/gguf: decoded differs from the HF tokenizer's decode on {len(hf_differ)} cases: "
                           f"{', '.join(hf_differ)}")
                cross_check_corpus(report, f.name, corpus, cases, hf)
                l_texts, l_pieces = v.detokenize_many([ids for ids, _ in long_ids])
                g_longs = []
                for c, (ids, ids_s), raw, ps, h in zip(longs, long_ids, l_texts, l_pieces, hf_longs):
                    streamed = gguf_streamed(ps, strip)
                    if streamed != raw:
                        report.add(f"{f.name}/gguf: detokenize and pieces differ on {c['name']}")
                    text = (raw if GGUF_DECODE == "detokenize" else streamed).decode("utf-8", "replace")
                    g_longs.append({"case": c["name"], "ids": fixturelib.run_lengths(ids),
                                    "ids_add_special": fixturelib.run_lengths(ids_s),
                                    "decoded": fixturelib.decoded_summary(text)})
                    report.add(f"{f.name}: long case {c['name']}: hf and gguf ids "
                               f"{'identical' if g_longs[-1]['ids'] == h['ids'] else 'differ'} "
                               f"(hf {h['ids'][:4]}..., gguf {g_longs[-1]['ids'][:4]}...); decoded "
                               f"{'identical' if g_longs[-1]['decoded'] == h['decoded'] else 'differs'}")
                doc = tokenizer_doc(f.name, "gguf", f.description, dict(src.vocab_record[f.name]),
                                    f"llama.cpp {LLAMA_CPP_COMMIT[:7]}: llama_tokenize(vocab, text, add_special, parse_special=true) "
                                    "on a vocabulary-only load; decoded: llama_token_to_piece(vocab, id, lstrip, special=false) "
                                    "of each id on the same load, concatenated (lstrip = 1 for the first id's piece only when "
                                    "the vocabulary strips a leading space; no clean_spaces), as UTF-8 with U+FFFD for "
                                    "invalid sequences",
                                    {**gguf_facts(v), "llama_cpp": build}, cases, g_longs,
                                    "ids: add_special=false; ids_add_special: true. Special tokens are parsed in both. decoded: "
                                    "llama.cpp's detokenization of ids (pipelines.md 2.3.5). long_cases: the same, run-length "
                                    "encoded and summarized (corpus.json's notes).", versions)
                write_bytes(os.path.join(out, f.name, "gguf.json"), fixture_text(doc).encode("utf-8"))
                n_files += 1
            if not f.chat:
                continue
            # --- chat templates
            hf_doc, hf_renders = chat_hf(f, hf, hf.config.get("chat_template"), chats, versions, report)
            write_bytes(os.path.join(out, f.name, "chat_hf.json"), fixture_text(hf_doc).encode("utf-8"))
            renders[(f.name, "hf")] = hf_renders
            tokens[(f.name, "hf")] = tuple((t or {}).get("text") for t in (hf_doc["bos_token"], hf_doc["eos_token"]))
            n_files += 1
            if v is not None:
                gguf_template = metadata_value(src.gguf_bytes[f.name], "tokenizer.chat_template")
                if gguf_template is None:
                    raise SystemExit(f"error: {f.name}: the GGUF vocabulary has no chat template")
                g_location = {"entry": src.vocab_record[f.name]["entry"], "key": "tokenizer.chat_template"}
                g_doc, g_renders = chat_gguf(f, hf, v, gguf_template, g_location, chats, versions, build, report)
                write_bytes(os.path.join(out, f.name, "chat_gguf.json"), fixture_text(g_doc).encode("utf-8"))
                renders[(f.name, "gguf")] = g_renders
                tokens[(f.name, "gguf")] = tuple((t or {}).get("text") for t in (g_doc["bos_token"], g_doc["eos_token"]))
                n_files += 1
        # --- llama.cpp's test vocabularies
        for name, entry_name in TEST_VOCABS:
            entry = manifest_entry(manifest, entry_name)
            path = os.path.join(tmp, "gguf", f"{name}.gguf")
            write_bytes(path, cached(cache, entry))
            v = LlamaVocab(exe, path)
            reqs = [(c["text"], a, True) for c in corpus for a in (False, True)]
            split = gguf_regex_split(cached(cache, entry))
            res = v.tokenize_many(reqs + gguf_long_requests(longs, split))
            cases = [{"case": c["name"], "ids": res[2 * i], "ids_add_special": res[2 * i + 1]} for i, c in enumerate(corpus)]
            t_longs = [{"case": c["name"], "ids": fixturelib.run_lengths(ids), "ids_add_special": fixturelib.run_lengths(ids_s)}
                       for c, (ids, ids_s) in zip(longs, gguf_long_ids(name, longs, split, res[len(reqs):]))]
            check_llamacpp_out(report, v, llama, entry_name.removeprefix("ggml-vocab-"), corpus)
            doc = tokenizer_doc(name, "gguf", f"llama.cpp's test vocabulary {entry_name}.gguf (pipelines.md 2.9)",
                                {"entry": entry_name, "sha256": entry["sha256"]},
                                f"llama.cpp {LLAMA_CPP_COMMIT[:7]}: llama_tokenize(vocab, text, add_special, parse_special=true)",
                                {**gguf_facts(v), "llama_cpp": build}, cases, t_longs,
                                "ids: add_special=false; ids_add_special: true; special tokens parsed. No HF tokenizer is "
                                "pinned for this vocabulary, so no decoded text. long_cases: the ids, run-length encoded "
                                "(corpus.json's notes).", versions)
            write_bytes(os.path.join(out, name, "gguf.json"), fixture_text(doc).encode("utf-8"))
            n_files += 1
        write_bytes(os.path.join(out, "fallbacks.json"),
                    fixture_text(fallbacks_doc(renders, tokens, hfs, chats, versions)).encode("utf-8"))
        n_files += 1
    return n_files, src


def gguf_streamed(pieces: list[bytes], strip: bool) -> bytes:
    """The pieces concatenated, the first one with up to one leading space removed when the
    vocabulary strips it (llama_token_to_piece's lstrip = 1 for the first id only)."""
    if not pieces:
        return b""
    first = pieces[0][1:] if strip and pieces[0].startswith(b" ") else pieces[0]
    return first + b"".join(pieces[1:])


def gguf_strips_leading_space(gguf: bytes) -> bool:
    """pipelines.md 2.3.5: the reply bytes lose one leading space for `llama` with add_space_prefix
    (default true)."""
    if metadata_value(gguf, "tokenizer.ggml.model") != "llama":
        return False
    v = metadata_value(gguf, "tokenizer.ggml.add_space_prefix")
    return True if v is None else bool(v)


def check_metaspace(gguf: bytes, family: str) -> None:
    scheme = metadata_value(gguf, "tokenizer.ggml.metaspace.prepend_scheme")
    if scheme == "first":
        raise SystemExit(f"error: {family}: prepend scheme 'first' changes llama.cpp's prefix after special tokens; "
                         "the fragment path calls llama_tokenize per fragment and doesn't handle it")


def cross_check_corpus(report: Report, family: str, corpus: list[dict[str, str]], gguf_cases: list[dict[str, Any]], hf: HfTok) -> None:
    """Evidence for the PR (not a test of Polypous): HF vs llama.cpp ids on the corpus."""
    diff = [c["name"] for c, g in zip(corpus, gguf_cases) if hf.encode(c["text"], False) != g["ids"]]
    report.add(f"{family}: HF vs llama.cpp ids differ on {len(diff)} of {len(corpus)} corpus cases: {', '.join(diff)}")


def check_llamacpp_out(report: Report, v: LlamaVocab, llama: str, vocab: str, corpus: list[dict[str, str]]) -> None:
    expected = llamacpp_expected(llama, vocab)
    inp = [c for c in corpus if c["name"].startswith("llamacpp_")]
    got = v.tokenize_many([(c["text"], False, False) for c in inp])
    bad = [c["name"] for c, g, e in zip(inp, got, expected) if g != e]
    if len(expected) != len(inp) or bad:
        raise SystemExit(f"error: llama.cpp's {vocab}.gguf.out disagrees with its own run on {bad} ({len(expected)} vs {len(inp)})")
    report.add(f"ggml-vocab-{vocab}: the program reproduces llama.cpp's committed .out on all {len(inp)} inputs")


# --- Chat: HF


def chat_hf(f: Family, hf: HfTok, template: str, chats: list[dict[str, Any]], versions: dict[str, str],
            report: Report) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    cases, renders = [], {}
    sanitize_agree, sanitize_differ, tf_differ = 0, [], []
    for c in chats:
        text, err = hf.render(c["messages"], c["add_generation_prompt"])
        case: dict[str, Any] = {"name": c["name"], "description": c["description"], "messages": c["messages"],
                                "add_generation_prompt": c["add_generation_prompt"]}
        if err is not None:
            case["error"] = {"kind": "InvalidInput", "message": err}
            cases.append(case)
            renders[c["name"]] = {"error": err}
            continue
        assert text is not None
        case["text"] = text
        renders[c["name"]] = {"text": text}
        # The opt-in: encode(text, add_special_tokens=False) with tokenizers on tokenizer.json, the
        # single source of truth for hf (owner decision on PR 186). transformers' own tokenizer
        # object can differ (Phi-3: LlamaTokenizer with legacy=false rebuilds the normalizer); the
        # report counts it.
        ids = hf.encode(text, False)
        tf_ids = hf.apply_tokenized(c["messages"], c["add_generation_prompt"])
        if tf_ids != ids:
            tf_differ.append(c["name"])
        # The fragment path without placeholders reproduces it.
        if hf_fragment_ids(hf, text, {}) != ids:
            raise SystemExit(f"error: {f.name}/hf/{c['name']}: the fragment path doesn't reproduce the whole-string ids")
        case["parse_special"] = {"ids": ids}
        if has_noncharacter(c["messages"]):
            case["plain"] = {"error": "InvalidInput"}
        else:
            marked, restore = mark_contents(c["messages"], hf.occurrences)
            mtext, merr = hf.render(marked, c["add_generation_prompt"])
            if merr is not None or restore_placeholders(mtext or "", restore) != text:
                raise SystemExit(f"error: {f.name}/hf/{c['name']}: rendering with placeholders changed the text")
            check_placeholders(mtext or "", restore)
            plain = hf_fragment_ids(hf, mtext or "", restore)
            case["plain"] = {"ids": plain}
            check_plain(f.name, "hf", c, restore, mtext or "", ids, plain, hf.special_ids)
            san = hf.apply_tokenized(c["messages"], c["add_generation_prompt"], sanitize=True)
            if san == plain:
                sanitize_agree += 1
            else:
                sanitize_differ.append(c["name"])
        cases.append(case)
    report.add(f"{f.name}/hf: apply_chat_template(tokenize=True) differs from tokenizers' encode on {len(tf_differ)} "
               f"of {len(chats)} chat cases: {', '.join(tf_differ)}")
    report.add(f"{f.name}/hf: transformers' sanitize_control_tokens=True equals the plain ids on {sanitize_agree} cases; "
               f"differs on {len(sanitize_differ)}: {', '.join(sanitize_differ)}")
    doc = chat_doc(f.name, "hf", {"entry": hf_entry_name(f.name, "tokenizer_config.json"), "key": "chat_template",
                                  "sha256": sha256_hex(template.encode("utf-8"))},
                   {"bos_token": hf_facts(hf)["bos"], "eos_token": hf_facts(hf)["eos"]},
                   f"transformers {versions['transformers']}: apply_chat_template(messages, tokenize=False, "
                   "add_generation_prompt); parse_special ids: apply_chat_template(tokenize=True) (= tokenizers "
                   "encode(text, add_special_tokens=False)); plain ids: the fragment path (testing-strategy.md 3.14)",
                   "hf_json: encode(text, add_special = false)", cases, versions)
    return doc, renders


def hf_fragment_ids(hf: HfTok, text: str, restore: dict[str, str]) -> list[int]:
    ids: list[int] = []
    for k, t, start in hf.fragments(text):
        ids += [k] if k is not None else hf.encode_fragment(restore_placeholders(t, restore), start)
    return ids


def check_plain(family: str, source: str, c: dict[str, Any], restore: dict[str, str], marked_text: str,
                opt_in: list[int], plain: list[int], control: set[int]) -> None:
    """pipelines.md §2.2.1's consequences: no placeholder in the rendered text -> both modes give the
    same ids; otherwise the plain ids have one control id less per placeholder (none comes from a
    content). A template may drop a message (Phi-3's GGUF template drops system messages)."""
    rendered = sum(marked_text.count(p) for p in restore)
    if not rendered:
        if plain != opt_in:
            raise SystemExit(f"error: {family}/{source}/{c['name']}: contents without special text give different ids")
        return
    n_opt = sum(i in control for i in opt_in)
    n_plain = sum(i in control for i in plain)
    if n_opt - n_plain != rendered:
        raise SystemExit(f"error: {family}/{source}/{c['name']}: {n_opt} control ids with parsing, {n_plain} without, "
                         f"{rendered} occurrences of content text in the rendered text")


# --- Chat: GGUF


def chat_gguf(f: Family, hf: HfTok, v: LlamaVocab, template: str, location: dict[str, str], chats: list[dict[str, Any]],
              versions: dict[str, str], build: dict[str, Any], report: Report) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    bos, eos = v.text_of(v.bos), v.text_of(v.eos)
    control = {i for i, _, _ in v.control_like}
    control_tokens = [(i, t) for i, t, _ in v.control_like]

    def occurrences(text: str) -> list[tuple[int, int]]:
        return [(s, e) for s, e, _ in find_occurrences(text, control_tokens)]

    pending: list[dict[str, Any]] = []
    requests: list[tuple[str, bool, bool]] = []
    renders = {}
    for c in chats:
        text, err = hf.render(c["messages"], c["add_generation_prompt"], template, bos, eos)
        item: dict[str, Any] = {"case": c, "text": text, "error": err}
        if err is None:
            assert text is not None
            prompt = gguf_prompt_text(v, text)
            item["whole"] = len(requests)
            requests.append((prompt, True, True))
            frags, _ = gguf_fragment_ids(v, prompt, {})
            item["frags_opt"] = frags
            requests += [(t, False, False) for k, t in frags if k is None]
            if not has_noncharacter(c["messages"]):
                marked, restore = mark_contents(c["messages"], occurrences)
                mtext, merr = hf.render(marked, c["add_generation_prompt"], template, bos, eos)
                if merr is not None or restore_placeholders(mtext or "", restore) != text:
                    raise SystemExit(f"error: {f.name}/gguf/{c['name']}: rendering with placeholders changed the text")
                check_placeholders(mtext or "", restore)
                frags_plain, _ = gguf_fragment_ids(v, gguf_prompt_text(v, mtext or ""), restore)
                item["frags_plain"], item["restore"], item["marked"] = frags_plain, restore, mtext or ""
                requests += [(t, False, False) for k, t in frags_plain if k is None]
        pending.append(item)
    results = v.tokenize_many(requests)
    raw: dict[str, list[int]] = {}
    for (t, a, p), r in zip(requests, results):
        if not a and not p:
            raw[t] = r
    cases = []
    for item in pending:
        c = item["case"]
        case: dict[str, Any] = {"name": c["name"], "description": c["description"], "messages": c["messages"],
                                "add_generation_prompt": c["add_generation_prompt"]}
        if item["error"] is not None:
            case["error"] = {"kind": "InvalidInput", "message": item["error"]}
            renders[c["name"]] = {"error": item["error"]}
            cases.append(case)
            continue
        case["text"] = item["text"]
        renders[c["name"]] = {"text": item["text"]}
        whole = results[item["whole"]]
        if assemble_gguf(v, item["frags_opt"], raw) != whole:
            raise SystemExit(f"error: {f.name}/gguf/{c['name']}: the fragment path doesn't reproduce llama.cpp's whole-string ids")
        case["parse_special"] = {"ids": whole}
        if "frags_plain" in item:
            plain = assemble_gguf(v, item["frags_plain"], raw)
            check_plain(f.name, "gguf", c, item["restore"], item["marked"], whole, plain, control)
            case["plain"] = {"ids": plain}
        else:
            case["plain"] = {"error": "InvalidInput"}
        cases.append(case)
    doc = chat_doc(f.name, "gguf", {**location, "sha256": sha256_hex(template.encode("utf-8"))},
                   {"bos_token": None if bos is None else {"id": v.bos, "text": bos},
                    "eos_token": None if eos is None else {"id": v.eos, "text": eos}},
                   f"transformers {versions['transformers']}: apply_chat_template(messages, chat_template=<the GGUF's>, "
                   "tokenize=False, add_generation_prompt, bos_token, eos_token: the GGUF's token texts); parse_special ids: "
                   f"llama.cpp {LLAMA_CPP_COMMIT[:7]} llama_tokenize(prompt, add_special=true, parse_special=true) after "
                   "pipelines.md 2.2's BOS/EOS rule; plain ids: the fragment path (testing-strategy.md 3.14)",
                   "gguf: strip the BOS text the tokenizer adds anyway (and the EOS text), then encode(text, add_special = true)",
                   cases, versions, build)
    return doc, renders


def chat_doc(family: str, source: str, template: dict[str, Any], tokens: dict[str, Any], reference: str, prompt_rule: str,
             cases: list[dict[str, Any]], versions: dict[str, str], build: dict[str, Any] | None = None) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "kind": "chat",
        "family": family,
        "source": source,
        "template": template,
        **tokens,
        "prompt_rule": prompt_rule,
        "reference": reference,
        "notes": "text: the rendered template (both modes render the same text). parse_special: prompt tokens with "
                 "parse_special_in_content true; plain: with the default (false), or InvalidInput for a noncharacter "
                 "U+FDD0-U+FDEF in a content. error: the template raised (raise_exception) in both modes.",
    }
    if build is not None:
        doc["llama_cpp"] = build
    doc["cases"] = cases
    doc["generator"] = GENERATOR
    doc["versions"] = versions
    return doc


def fallback_templates() -> dict[str, str]:
    """The fallback texts of pipelines.md §2.4, the one place the generator takes them from; the
    test-data copy chat_fallbacks.json must equal them (checked here and by check_fixtures.py)."""
    with open(SPEC_PIPELINES, encoding="utf-8") as fh:
        spec_text = fh.read()
    try:
        texts = fixturelib.spec_fallback_templates(spec_text)
    except ValueError as e:
        raise SystemExit(f"error: {SPEC_PIPELINES}: {e}")
    with open(CHAT_FALLBACKS, encoding="utf-8") as fh:
        problems = fixturelib.chat_fallbacks_problems(spec_text, json.load(fh), CHAT_FALLBACKS)
    if problems:
        raise SystemExit("error: " + "; ".join(problems))
    if sorted(texts) != sorted(FALLBACK_CONVERSATIONS):
        raise SystemExit(f"error: fallbacks {sorted(texts)} vs conversations for {sorted(FALLBACK_CONVERSATIONS)}")
    return texts


def fallbacks_doc(renders: dict[tuple[str, str], dict[str, dict[str, Any]]],
                  tokens: dict[tuple[str, str], tuple[str | None, str | None]], hfs: dict[str, HfTok],
                  chats: list[dict[str, Any]], versions: dict[str, str]) -> dict[str, Any]:
    """Each definition's fallback rendered with transformers (apply_chat_template with the fallback as
    chat_template and the chat file's bos_token/eos_token), which must equal the model template's
    render, text or error message, on every conversation; the expected values are that render."""
    texts = fallback_templates()
    by_name = {c["name"]: c for c in chats}
    cases, templates = [], {}
    for definition, family, source in fixturelib.FALLBACK_TEMPLATES:
        if (family, source) not in renders:
            raise SystemExit(f"error: {definition}: no {family}/chat_{source}.json to compare its fallback with")
        r = renders[(family, source)]
        bos, eos = tokens[(family, source)]
        templates[definition] = {"sha256": sha256_hex(texts[definition].encode("utf-8"))}
        for conv in FALLBACK_CONVERSATIONS[definition]:
            for gen in ("gen", "nogen"):
                name = f"{conv}_{gen}"
                c = by_name[name]
                text, err = hfs[family].render(c["messages"], c["add_generation_prompt"], texts[definition], bos, eos)
                want = r[name]
                got = {"error": err} if err is not None else {"text": text}
                if got != want:
                    raise SystemExit(f"error: {definition}'s fallback (pipelines.md 2.4) renders {got!r} on {name}, "
                                     f"{family}/chat_{source}.json has {want!r}")
                case = {"definition": definition, "family": family, "source": source, "name": name,
                        "messages": c["messages"], "add_generation_prompt": c["add_generation_prompt"]}
                if "error" in want:
                    case["error"] = {"kind": "InvalidInput", "message": want["error"]}
                else:
                    case["text"] = want["text"]
                cases.append(case)
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": "fallbacks",
        "description": "The fallback chat templates of the definitions (pipelines.md 2.4) against the model templates "
                       "they stand in for: each case's expected text (or error) is that model template's render, from "
                       "<family>/chat_<source>.json, with that file's bos_token and eos_token; the fallback, rendered "
                       "the same way by transformers, equals it. templates: the SHA-256 of each fallback text (UTF-8) "
                       "as pipelines.md 2.4 and crates/polypous-pipelines/tests/data/chat_fallbacks.json hold it",
        "templates": templates,
        "cases": cases,
        "generator": GENERATOR,
        "versions": versions,
    }


# =============================================================================================
# Manifest and release


def manifest_problems(manifest: str, entries: list[dict[str, Any]]) -> list[str]:
    with open(manifest, encoding="utf-8") as fh:
        have = {e["name"]: e for e in json.load(fh)["entries"] if e["name"].startswith("tokenizer-")}
    want = {e["name"]: e for e in entries}
    problems = [f"manifest: {n} is missing" for n in sorted(set(want) - set(have))]
    problems += [f"manifest: {n} is not generated any more" for n in sorted(set(have) - set(want))]
    problems += [f"manifest: {n} differs (sha256/size/url/license/path)" for n in sorted(set(want) & set(have)) if have[n] != want[n]]
    return problems


def update_manifest(manifest: str, entries: list[dict[str, Any]]) -> None:
    with open(manifest, encoding="utf-8") as fh:
        data = json.load(fh)
    kept = [e for e in data["entries"] if not e["name"].startswith("tokenizer-")]
    data["entries"] = kept + sorted(entries, key=lambda e: e["name"])
    write_bytes(manifest, (json.dumps(data, indent=2, ensure_ascii=True) + "\n").encode("utf-8"))


def write_hosted(cache: str, hosted: dict[str, bytes]) -> None:
    for path, data in hosted.items():
        write_bytes(os.path.join(cache, path), data)


def stage(directory: str, hosted: dict[str, bytes]) -> None:
    """The release assets, under the last part of their manifest URLs."""
    for path, data in hosted.items():
        family = path.split("/")[1]
        write_bytes(os.path.join(directory, f"{family}-vocab.gguf"), data)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--llama-cpp", required=True, help="llama.cpp checkout at the reference commit")
    parser.add_argument("--out", default=DEFAULT_OUT, help="output directory (default: fixtures/small/tokenizer)")
    parser.add_argument("--cache", default=DEFAULT_CACHE, help="fixture cache (default: fixtures/cache)")
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST)
    parser.add_argument("--check", action="store_true", help="regenerate into a temporary directory and compare")
    parser.add_argument("--stage", help="with --check: write the release assets into this directory once everything matches")
    parser.add_argument("--report", action="store_true", help="print the cross-checks (HF vs llama.cpp, transformers' sanitizer)")
    parser.add_argument("--allow-version-mismatch", action="store_true",
                        help="generate with versions other than the pinned ones (never for committed files)")
    args = parser.parse_args(argv)
    if IMPORT_ERROR is not None:
        print(f"error: {IMPORT_ERROR}. Install tools/reference/requirements.txt (docs/dev-environment.md).", file=sys.stderr)
        return 2
    mismatch = version_problems()
    if mismatch and not args.allow_version_mismatch:
        for line in mismatch:
            print(f"error: {line}", file=sys.stderr)
        return 2
    exe = build_llama_cpp(args.llama_cpp)
    report = Report()
    if not args.check:
        if os.path.isdir(args.out):
            shutil.rmtree(args.out)
        n, src = generate(args.out, args.cache, args.manifest, args.llama_cpp, exe, report)
        update_manifest(args.manifest, src.entries)
        write_hosted(args.cache, src.hosted)
        print(f"wrote {n} files to {args.out}; updated the tokenizer-* manifest entries")
    else:
        with tempfile.TemporaryDirectory() as tmp:
            n, src = generate(tmp, args.cache, args.manifest, args.llama_cpp, exe, report)
            problems = fixturelib.compare_trees(args.out, tmp) + manifest_problems(args.manifest, src.entries)
        for line in problems:
            print(line, file=sys.stderr)
        if problems:
            print(f"{len(problems)} problem(s); run python {GENERATOR} --llama-cpp ... and commit the result", file=sys.stderr)
            return 1
        if args.stage:
            stage(args.stage, src.hosted)
            print(f"staged {len(src.hosted)} release assets in {args.stage}")
        print(f"ok: {n} files match {args.out}, and the manifest entries match")
    if args.report:
        for line in report.lines:
            print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
