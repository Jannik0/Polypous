#!/usr/bin/env python3
"""Tests for gen_tokenizer.py and the tokenizer fixture check of fixturelib.py
(docs/testing-strategy.md §3.14).

Run with: python -m unittest discover -s tools/reference -v

Everything here runs with the standard library only (in CI): the corpus and the chat cases
against the committed fixtures, llama.cpp's special-token split (`llama_partition`), the
placeholders of pipelines.md §2.2.1, the vocabulary-only GGUF writer, the fixture layout, the long
cases' encodings, the fallback texts of pipelines.md §2.4 and their test-data copy, and the fixture
check. The generator itself needs transformers, tokenizers, llama.cpp and network access,
and runs locally (`gen_tokenizer.py --llama-cpp ... --check`).
"""

from __future__ import annotations

import http.server
import json
import os
import shutil
import struct
import sys
import tempfile
import threading
import unittest
import urllib.request
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import fixturelib  # noqa: E402
import gen_tokenizer as gt  # noqa: E402
import ggmllib as g  # noqa: E402

REPO = os.path.dirname(os.path.dirname(HERE))
COMMITTED = os.path.join(REPO, "fixtures", "small", "tokenizer")


def chat_files() -> list[tuple[str, str]]:
    """(family, source) of every committed chat file (a family without a decided GGUF source has
    only chat_hf.json, testing-strategy.md §3.14)."""
    return [(f.name, source) for f in gt.FAMILIES if f.chat for source in ("hf", "gguf")
            if os.path.isfile(os.path.join(COMMITTED, f.name, f"chat_{source}.json"))]


def load(rel: str) -> dict:
    with open(os.path.join(COMMITTED, rel), encoding="utf-8") as fh:
        return json.load(fh)


class CorpusTest(unittest.TestCase):
    def test_committed_corpus_starts_with_the_polypous_cases(self) -> None:
        cases = load("corpus.json")["cases"]
        ours = gt.polypous_corpus()
        self.assertEqual(cases[: len(ours)], ours)
        rest = cases[len(ours):]
        self.assertEqual([c["name"] for c in rest], [f"llamacpp_{i:02d}" for i in range(len(rest))])
        self.assertEqual(len(rest), 46)  # llama.cpp's test inputs at the reference commit

    def test_names_are_unique_and_purposes_documented(self) -> None:
        cases = gt.polypous_corpus()
        names = [c["name"] for c in cases]
        self.assertEqual(len(names), len(set(names)))
        for c in cases:
            self.assertRegex(c["name"], r"^[a-z0-9_]+$")
            self.assertTrue(c["purpose"])

    def test_the_issue_s_categories_are_covered(self) -> None:
        texts = {c["name"]: c["text"] for c in gt.polypous_corpus()}
        self.assertEqual(texts["empty"], "")
        self.assertIn("\u0301", texts["nfd"])
        self.assertIn("\u200d", texts["emoji_zwj"])
        self.assertIn("\ufffd", texts["replacement_lone_surrogate"])
        self.assertIn("\u0000", texts["control_chars"])
        self.assertGreaterEqual(len(texts["long_repeat"]), 2000)
        self.assertTrue(any("'S" in t for t in texts.values()))
        for t in texts.values():  # a Rust str holds every case
            t.encode("utf-8")

    def test_tokenizer_files_list_every_corpus_case(self) -> None:
        names = [c["name"] for c in load("corpus.json")["cases"]]
        for fam in sorted(os.listdir(COMMITTED)):
            for source in ("hf", "gguf"):
                path = os.path.join(fam, f"{source}.json")
                if os.path.isfile(os.path.join(COMMITTED, path)):
                    self.assertEqual([c["case"] for c in load(path)["cases"]], names, path)


class LongCasesTest(unittest.TestCase):
    def test_committed_long_cases_are_the_generator_s(self) -> None:
        self.assertEqual(load("corpus.json")["long_cases"], gt.long_corpus())
        text = fixturelib.long_case_text(gt.LONG_CASES[0]["construction"])
        self.assertEqual((len(text), text[:3], text[-5:]), (1000004, "   ", " x yz"))
        self.assertEqual(gt.LONG_PIECES["long_whitespace"][-1][1], len(text))

    def test_every_tokenizer_file_has_the_long_cases(self) -> None:
        names = [c["name"] for c in load("corpus.json")["long_cases"]]
        for fam in sorted(os.listdir(COMMITTED)):
            for source in ("hf", "gguf"):
                path = os.path.join(fam, f"{source}.json")
                if os.path.isfile(os.path.join(COMMITTED, path)):
                    self.assertEqual([c["case"] for c in load(path)["long_cases"]], names, path)

    def test_run_lengths(self) -> None:
        self.assertEqual(fixturelib.run_lengths([]), [])
        self.assertEqual(fixturelib.run_lengths([5, 5, 5, 2, 5]), [[5, 3], [2, 1], [5, 1]])
        self.assertEqual(fixturelib.expand_run_lengths([[5, 3], [2, 1]]), [5, 5, 5, 2])
        self.assertEqual(fixturelib.decoded_summary("ab"), {"length": 2, "end": "ab"})
        self.assertEqual(fixturelib.decoded_summary("x" * 20 + "\U0001f600"), {"length": 21, "end": "x" * 15 + "\U0001f600"})

    def test_bad_constructions(self) -> None:
        for bad in ({"repeat": "", "count": 1, "suffix": ""}, {"repeat": " ", "count": 0, "suffix": ""},
                    {"repeat": " ", "count": True, "suffix": ""}, {"count": 1, "repeat": " ", "suffix": ""},
                    {"repeat": " ", "count": fixturelib.LONG_MAX_CHARS + 1, "suffix": ""}):
            with self.assertRaises(ValueError):
                fixturelib.long_case_text(bad)

    def test_the_regex_families_match_the_spec_s_patterns(self) -> None:
        """The families whose pieces are checked are the ones of pipelines.md §2.3.8's table."""
        self.assertEqual(set(gt.SPLIT_PRE), {"llama-bpe", "llama3", "llama-v3", "qwen2"})
        self.assertEqual(set(gt.HF_SPLIT_FAMILIES), {"llama3", "qwen25", "tiny"})


class FallbackTest(unittest.TestCase):
    def spec(self) -> str:
        with open(gt.SPEC_PIPELINES, encoding="utf-8") as fh:
            return fh.read()

    def test_the_spec_has_every_fallback(self) -> None:
        texts = fixturelib.spec_fallback_templates(self.spec())
        self.assertEqual(sorted(texts), sorted(gt.FALLBACK_CONVERSATIONS))
        self.assertTrue(texts["llama.polyp"].startswith("{{ bos_token }}"))
        self.assertIn("<|im_start|>", texts["qwen2.polyp"])
        self.assertIn("raise_exception", texts["mistral.polyp"])

    def test_the_test_data_copy_equals_the_spec(self) -> None:
        with open(gt.CHAT_FALLBACKS, encoding="utf-8") as fh:
            data = json.load(fh)
        self.assertEqual(fixturelib.chat_fallbacks_problems(self.spec(), data), [])
        data["definitions"]["phi3.polyp"]["fallback"]["template"] += " "
        self.assertTrue(fixturelib.chat_fallbacks_problems(self.spec(), data))
        del data["definitions"]["phi3.polyp"]
        self.assertTrue(fixturelib.chat_fallbacks_problems(self.spec(), data))

    def test_the_fixture_was_made_with_the_spec_s_texts(self) -> None:
        self.assertEqual(fixturelib.fallback_sources_problems(COMMITTED, gt.SPEC_PIPELINES, gt.CHAT_FALLBACKS), [])
        spec = self.spec().replace("<|im_start|>assistant\\n", "<|im_start|>assistant \\n", 1)
        self.assertNotEqual(spec, self.spec())
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "pipelines.md")
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(spec)
            problems = fixturelib.fallback_sources_problems(COMMITTED, path, gt.CHAT_FALLBACKS)
        self.assertTrue(any("qwen2.polyp" in p for p in problems), problems)

    def test_a_missing_block_is_an_error(self) -> None:
        with self.assertRaises(ValueError):
            fixturelib.spec_fallback_templates(self.spec().replace("\nGemma:\n", "\nGemma 2:\n", 1))

    def test_the_cases_cover_the_definitions(self) -> None:
        doc = load("fallbacks.json")
        self.assertEqual(len(doc["cases"]), 52)
        self.assertEqual(doc["cases"][0]["definition"], "llama.polyp")
        for d, convs in gt.FALLBACK_CONVERSATIONS.items():
            names = [c["name"] for c in doc["cases"] if c["definition"] == d]
            self.assertEqual(names, [f"{c}_{g}" for c in convs for g in ("gen", "nogen")], d)


class ChatCasesTest(unittest.TestCase):
    def test_committed_chat_files_have_the_generator_s_cases(self) -> None:
        want = [(c["name"], c["messages"], c["add_generation_prompt"]) for c in gt.chat_cases()]
        files = chat_files()
        self.assertEqual({fam for fam, s in files if s == "hf"}, {f.name for f in gt.FAMILIES if f.chat})
        self.assertEqual({fam for fam, s in files if s == "gguf"}, {f.name for f in gt.FAMILIES if f.chat and f.gguf})
        for fam, source in files:
            doc = load(f"{fam}/chat_{source}.json")
            got = [(c["name"], c["messages"], c["add_generation_prompt"]) for c in doc["cases"]]
            self.assertEqual(got, want, f"{fam}/chat_{source}.json")

    def test_both_modes_agree_without_special_text(self) -> None:
        """pipelines.md §2.2.1: contents without special-token text give the same ids in both modes
        (the conversation cases have none)."""
        for fam, source in chat_files():
            for c in load(f"{fam}/chat_{source}.json")["cases"]:
                if c["name"].startswith(("content_", "noncharacter_")) or "error" in c:
                    continue
                self.assertEqual(c["plain"]["ids"], c["parse_special"]["ids"], f"{fam}/{source}/{c['name']}")

    def test_the_family_s_own_marker_changes_the_ids(self) -> None:
        """A family's own end-of-turn marker in a user message: parsed with the opt-in, text by default."""
        own = {"llama3": "eot_id", "qwen25": "im_end", "gemma2": "end_of_turn", "phi3": "end", "mistral_v03": "inst_close"}
        for fam, source in chat_files():
            cases = {c["name"]: c for c in load(f"{fam}/chat_{source}.json")["cases"]}
            c = cases[f"content_{own[fam]}_middle"]
            self.assertNotEqual(c["plain"]["ids"], c["parse_special"]["ids"], f"{fam}/{source}")
            self.assertGreater(len(c["plain"]["ids"]), len(c["parse_special"]["ids"]), f"{fam}/{source}")

    def test_noncharacters_are_invalid_by_default(self) -> None:
        for fam, source in chat_files():
            for c in load(f"{fam}/chat_{source}.json")["cases"]:
                if c["name"].startswith("noncharacter_"):
                    self.assertEqual(c["plain"], {"error": "InvalidInput"})
                    self.assertIn("ids", c["parse_special"])


class PartitionTest(unittest.TestCase):
    """llama.cpp's special-token split (src/llama-vocab.cpp, tokenizer_st_partition)."""

    def test_longest_first_and_non_overlapping(self) -> None:
        specials = [(2, "<ab>", 8), (1, "<a", 8)]
        self.assertEqual(gt.llama_partition("x<ab>y<a<ab>", specials),
                         [(None, "x"), (2, "<ab>"), (None, "y"), (1, "<a"), (2, "<ab>")])

    def test_rstrip_and_lstrip_remove_ascii_whitespace(self) -> None:
        rstrip = [(7, "<|end|>", gt.ATTR_CONTROL | gt.ATTR_RSTRIP)]
        self.assertEqual(gt.llama_partition("a <|end|> \t\n b", rstrip), [(None, "a "), (7, "<|end|>"), (None, "b")])
        self.assertEqual(gt.llama_partition("<|end|>   ", rstrip), [(7, "<|end|>")])
        # Non-ASCII whitespace stays (C's isspace in the C locale).
        self.assertEqual(gt.llama_partition("<|end|>\u00a0x", rstrip), [(7, "<|end|>"), (None, "\u00a0x")])
        lstrip = [(9, "<m>", gt.ATTR_USER_DEFINED | gt.ATTR_LSTRIP)]
        self.assertEqual(gt.llama_partition("a  <m>b", lstrip), [(None, "a"), (9, "<m>"), (None, "b")])

    def test_empty_text_has_no_fragments(self) -> None:
        self.assertEqual(gt.llama_partition("", [(1, "<s>", 8)]), [])

    def test_occurrences_follow_the_same_rule(self) -> None:
        self.assertEqual(gt.find_occurrences("<ab><a", [(2, "<ab>"), (1, "<a")]), [(0, 4, 2), (4, 6, 1)])


class PlaceholderTest(unittest.TestCase):
    def test_format(self) -> None:
        self.assertEqual(gt.placeholder(0), "\ufdd0\ufde0\ufdd1")
        self.assertEqual(gt.placeholder(12), "\ufdd0\ufde1\ufde2\ufdd1")

    def test_mark_and_restore(self) -> None:
        messages = [{"role": "user", "content": "a<x>b<x>"}, {"role": "assistant", "content": "<x>"}]
        marked, restore = gt.mark_contents(messages, lambda t: [(s, e) for s, e, _ in gt.find_occurrences(t, [(1, "<x>")])])
        self.assertEqual(marked[0]["content"], "a" + gt.placeholder(0) + "b" + gt.placeholder(1))
        self.assertEqual(marked[1]["content"], gt.placeholder(2))
        joined = "".join(m["content"] for m in marked)
        self.assertEqual(gt.restore_placeholders(joined, restore), "a<x>b<x><x>")
        gt.check_placeholders(joined, restore)
        with self.assertRaises(SystemExit):
            gt.check_placeholders(joined + "\ufdd5", restore)


class VocabOnlyTest(unittest.TestCase):
    def _file(self) -> bytes:
        kvs = [("general.architecture", g.STRING, "llama"), ("tokenizer.ggml.model", g.STRING, "gpt2"),
               ("tokenizer.ggml.tokens", g.ARRAY, g.Array(g.STRING, ["a", "b", "ab"]))]
        return g.build_gguf(kvs, [g.TensorSpec("w", 0, [4], bytes(16))])

    def test_metadata_byte_for_byte_and_no_tensors(self) -> None:
        data = self._file()
        version, tensors, pairs, end = gt.parse_metadata(data)
        self.assertEqual((version, tensors, len(pairs)), (3, 1, 3))
        vocab = gt.vocab_only(data[:end])
        self.assertEqual(vocab[:4], b"GGUF")
        self.assertEqual(struct.unpack("<IQQ", vocab[4:24]), (3, 0, 3))
        self.assertEqual(vocab[24:], data[24:end])
        parsed = g.read_gguf(vocab)
        self.assertEqual(len(parsed.tensors), 0)
        self.assertEqual(gt.tokenizer_metadata(vocab), gt.tokenizer_metadata(data))
        self.assertEqual(gt.metadata_value(vocab, "tokenizer.ggml.tokens"), ["a", "b", "ab"])

    def test_a_short_prefix_is_truncated(self) -> None:
        data = self._file()
        _, _, _, end = gt.parse_metadata(data)
        with self.assertRaises(gt.Truncated):
            gt.parse_metadata(data[: end - 1])

    def test_differences_name_the_keys(self) -> None:
        a = g.build_gguf([("tokenizer.ggml.model", g.STRING, "gpt2")], [])
        b = g.build_gguf([("tokenizer.ggml.model", g.STRING, "gpt2"), ("tokenizer.chat_template", g.STRING, "x")], [])
        diff = gt.metadata_differences(a, b)
        self.assertEqual([d["key"] for d in diff], ["tokenizer.chat_template"])
        self.assertIsNone(diff[0]["vocabulary"])


class TokenTest(unittest.TestCase):
    """HF_TOKEN reaches the Hub and nothing else, also not a host the Hub redirects to."""

    def _server(self, handler_body) -> tuple[http.server.HTTPServer, list[dict[str, str]]]:
        seen: list[dict[str, str]] = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                seen.append({k.lower(): v for k, v in self.headers.items()})
                handler_body(self)

            def log_message(self, *args) -> None:
                pass

        server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return server, seen

    def test_the_token_is_not_sent_to_a_redirect_target(self) -> None:
        def cdn(h) -> None:
            h.send_response(200)
            h.end_headers()
            h.wfile.write(b"data")

        cdn_server, cdn_seen = self._server(cdn)
        cdn_url = f"http://127.0.0.1:{cdn_server.server_port}/signed"

        def hub(h) -> None:
            h.send_response(302)
            h.send_header("Location", cdn_url)
            h.end_headers()

        hub_server, hub_seen = self._server(hub)
        hub_root = f"http://127.0.0.1:{hub_server.server_port}/"
        with mock.patch.dict(os.environ, {"HF_TOKEN": "secret-test-token"}):
            with urllib.request.urlopen(gt.hf_request(hub_root + "repo/resolve/rev/file", hub=hub_root), timeout=10) as r:
                self.assertEqual(r.read(), b"data")
            self.assertEqual(hub_seen[0].get("authorization"), "Bearer secret-test-token")
            self.assertEqual(len(cdn_seen), 1)
            self.assertNotIn("authorization", cdn_seen[0])
            # A URL outside the Hub never gets the token.
            with urllib.request.urlopen(gt.hf_request(cdn_url, hub=hub_root), timeout=10) as r:
                r.read()
            self.assertNotIn("authorization", cdn_seen[1])

    def test_look_alike_hosts_and_no_token(self) -> None:
        with mock.patch.dict(os.environ, {"HF_TOKEN": "t"}):
            self.assertIsNone(gt.hf_request("https://huggingface.co.evil.example/x").get_header("Authorization"))
            self.assertEqual(gt.hf_request("https://huggingface.co/x").unredirected_hdrs.get("Authorization"), "Bearer t")
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(gt.hf_request("https://huggingface.co/x").get_header("Authorization"))
        with self.assertRaises(ValueError):
            gt.hf_request("https://huggingface.co/x", hub="https://huggingface.co")


class LayoutTest(unittest.TestCase):
    def test_layout(self) -> None:
        doc = {"schema_version": 1, "cases": [{"a": [1, 2]}, {"a": "\u00e9"}], "x": {"k": None}}
        self.assertEqual(fixturelib.tokenizer_fixture_text(doc),
                         '{\n  "schema_version": 1,\n  "cases": [\n    {"a":[1,2]},\n    {"a":"\\u00e9"}\n  ],\n'
                         '  "x": {"k":null}\n}\n')
        self.assertEqual(gt.fixture_text(doc), fixturelib.tokenizer_fixture_text(doc))


class FixtureCheckTest(unittest.TestCase):
    def test_committed_fixtures_pass(self) -> None:
        self.assertEqual(fixturelib.validate_tokenizer_dir(COMMITTED), [])

    def _broken(self, change) -> list[str]:
        with tempfile.TemporaryDirectory() as tmp:
            root = os.path.join(tmp, "tokenizer")
            shutil.copytree(COMMITTED, root)
            change(root)
            return fixturelib.validate_tokenizer_dir(root)

    def _rewrite(self, root: str, rel: str, edit) -> None:
        path = os.path.join(root, rel)
        with open(path, encoding="utf-8") as fh:
            doc = json.load(fh)
        edit(doc)
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(fixturelib.tokenizer_fixture_text(doc))

    def test_an_id_beyond_the_vocabulary(self) -> None:
        def edit(doc):
            doc["cases"][1]["ids"] = [doc["n_vocab"]]
        problems = self._broken(lambda r: self._rewrite(r, "tiny/hf.json", edit))
        self.assertTrue(any("n_vocab" in p for p in problems), problems)

    def test_a_changed_fallback_case(self) -> None:
        def edit(doc):
            doc["cases"][0]["text"] += " "
        problems = self._broken(lambda r: self._rewrite(r, "fallbacks.json", edit))
        self.assertTrue(any("differs from" in p for p in problems), problems)

    def test_a_fallback_case_against_the_wrong_template(self) -> None:
        def edit(doc):
            doc["cases"][0]["source"] = "gguf"
        problems = self._broken(lambda r: self._rewrite(r, "fallbacks.json", edit))
        self.assertTrue(any("tested against" in p for p in problems), problems)

    def test_a_bad_long_case(self) -> None:
        def runs(doc):
            doc["long_cases"][0]["ids"] = doc["long_cases"][0]["ids"][:1] * 2
        problems = self._broken(lambda r: self._rewrite(r, "llama3/gguf.json", runs))
        self.assertTrue(any("maximal" in p for p in problems), problems)

        def summary(doc):
            doc["long_cases"][0]["decoded"]["end"] = "x"
        problems = self._broken(lambda r: self._rewrite(r, "phi3/hf.json", summary))
        self.assertTrue(any("decoded must be" in p for p in problems), problems)

        def missing(doc):
            doc["long_cases"] = []
        problems = self._broken(lambda r: self._rewrite(r, "tiny/hf.json", missing))
        self.assertTrue(any("long_cases must be" in p for p in problems), problems)

    def test_a_noncharacter_case_with_plain_ids(self) -> None:
        def edit(doc):
            for c in doc["cases"]:
                if c["name"] == "noncharacter_0":
                    c["plain"] = {"ids": [1]}
        problems = self._broken(lambda r: self._rewrite(r, "llama3/chat_hf.json", edit))
        self.assertTrue(any("noncharacter" in p for p in problems), problems)

    def test_missing_corpus_case_layout_and_extra_file(self) -> None:
        def change(root):
            self._rewrite(root, "qwen25/gguf.json", lambda d: d["cases"].pop())
            with open(os.path.join(root, "qwen25", "gguf.json"), "a", encoding="utf-8") as fh:
                fh.write(" ")
            with open(os.path.join(root, "notes.txt"), "w", encoding="utf-8") as fh:
                fh.write("x")
        problems = self._broken(change)
        self.assertTrue(any("fixture layout" in p for p in problems), problems)
        self.assertTrue(any("notes.txt" in p for p in problems), problems)

    def test_wrong_key_order(self) -> None:
        def change(root):
            path = os.path.join(root, "phi3", "chat_gguf.json")
            with open(path, encoding="utf-8") as fh:
                doc = json.load(fh)
            doc = {"kind": doc.pop("kind"), **doc}
            with open(path, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(fixturelib.tokenizer_fixture_text(doc))
        problems = self._broken(change)
        self.assertTrue(any("keys" in p for p in problems), problems)


if __name__ == "__main__":
    unittest.main()
