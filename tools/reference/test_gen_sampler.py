#!/usr/bin/env python3
"""Tests for gen_sampler.py and the sampler fixture check (docs/testing-strategy.md §3.15).

Run with: python -m unittest discover -s tools/reference -v

Standard library only (CI runs them). The reference's rules on hand-computed cases, the draw
against polyrng, the committed fixtures against the generator, and the fixture check.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import fixturelib  # noqa: E402
import gen_sampler as gs  # noqa: E402
import polyrng  # noqa: E402

REPO = os.path.dirname(os.path.dirname(HERE))
COMMITTED = os.path.join(REPO, "fixtures", "small", "sampler")
INF = math.inf


def choose(logits, p, tokens=(), seed=0, step=0, sampler="standard"):
    return gs.sample([float(x) for x in logits], list(tokens), sampler, p, seed, step)[0]


def u(seed: int, step: int) -> float:
    return polyrng.u53(polyrng.draw(polyrng.stream_key(seed, step, "sample"), 0))


class RulesTest(unittest.TestCase):
    def test_greedy_breaks_ties_by_the_lower_id(self) -> None:
        self.assertEqual(choose([1, 3, 3, 2], gs.params(temperature=0.0)), 1)
        self.assertEqual(choose([1, 3, 3, 2], gs.params(temperature=5.0), sampler="greedy"), 1)

    def test_penalty_sign_rule_and_window(self) -> None:
        p = gs.params(temperature=0.0, repeat_penalty=2.0, repeat_last_n=2)
        # id 0 (4 → 2) and id 1 (-1 → -2) are in the window [5, 0, 1][-2:]; id 2 (3) wins.
        self.assertEqual(choose([4, -1, 3], p, tokens=[2, 0, 1]), 2)
        # id 2 is outside the window of 2: unchanged.
        self.assertEqual(choose([4, -1, 3], p, tokens=[2, 1, 1]), 0)
        # r < 1 raises a positive logit in the window: 1 / 0.25 = 4 > 3.
        self.assertEqual(choose([1, 0, 3], gs.params(temperature=0.0, repeat_penalty=0.25, repeat_last_n=8), tokens=[0]), 0)
        # A penalty of 1 or a window of 0 is off.
        self.assertEqual(choose([4, 0, 3], gs.params(temperature=0.0, repeat_penalty=1.0), tokens=[0]), 0)
        self.assertEqual(choose([4, 0, 3], gs.params(temperature=0.0, repeat_penalty=9.0, repeat_last_n=0), tokens=[0]), 0)

    def test_top_k(self) -> None:
        surv: list = []
        gs.sample([0.0, 5.0, 1.0, 5.0], [], "standard", gs.only(top_k=2), 0, 0, survivors=surv)
        self.assertEqual([i for i, _ in surv], [1, 3])
        for k in (0, 4, 5):
            surv = []
            gs.sample([0.0, 5.0, 1.0, 5.0], [], "standard", gs.only(top_k=k), 0, 0, survivors=surv)
            self.assertEqual(len(surv), 4)

    def test_top_p_exact_boundary(self) -> None:
        flat = [0.0] * 4 + [-INF] * 4
        for tp, n in ((0.5, 2), (0.5000000000000001, 3), (0.25, 1), (0.0, 1), (0.75, 3), (0.9999, 4)):
            surv: list = []
            gs.sample(flat, [], "standard", gs.only(top_p=tp), 0, 0, survivors=surv)
            self.assertEqual([i for i, _ in surv], list(range(n)), tp)

    def test_min_p(self) -> None:
        surv: list = []
        gs.sample([1.0, 1.0, 0.0, -INF], [], "standard", gs.only(min_p=1.0), 0, 0, survivors=surv)
        self.assertEqual([i for i, _ in surv], [0, 1])
        surv = []
        # ln(0.5) = -0.693…: 1 - 0.693 > 0, so 0.0 goes; -inf always goes.
        gs.sample([1.0, 0.5, 0.0, -INF], [], "standard", gs.only(min_p=0.5), 0, 0, survivors=surv)
        self.assertEqual([i for i, _ in surv], [0, 1])

    def test_temperature_scales_before_the_draw(self) -> None:
        surv: list = []
        gs.sample([2.0, 1.0], [], "standard", gs.only(temperature=0.5), 0, 0, survivors=surv)
        self.assertEqual(surv, [(0, 4.0), (1, 2.0)])

    def test_draw_against_the_generator(self) -> None:
        """Two equal weights: id 0 iff the running sum 1 ≥ u · 2, i.e. u ≤ 0.5."""
        for seed in range(20):
            for step in (0, 3):
                want = 0 if u(seed, step) <= 0.5 else 1
                self.assertEqual(choose([0.0, 0.0], gs.only(), seed=seed, step=step), want)

    def test_errors(self) -> None:
        for logits in ([1.0, math.nan], [1.0, INF], [-INF, -INF]):
            for sampler in ("standard", "greedy"):
                with self.assertRaises(gs.SamplerError) as e:
                    choose(logits, gs.params(), sampler=sampler)
                self.assertEqual(e.exception.kind, "Internal")
        self.assertEqual(choose([-INF, 2.0, -INF], gs.params(), seed=3), 1)

    def test_f32_rounding(self) -> None:
        self.assertEqual(gs.to_f32(0.1), 0.10000000149011612)
        self.assertEqual(gs.to_f32(3.4028234663852886e38), 3.4028234663852886e38)


class FixturesTest(unittest.TestCase):
    def test_committed_fixtures_match_the_generator(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            gs.generate(tmp)
            self.assertEqual(fixturelib.compare_trees(COMMITTED, tmp), [])

    def test_committed_fixtures_pass_the_check(self) -> None:
        self.assertEqual(fixturelib.validate_sampler_dir(COMMITTED), [])

    def test_every_rule_of_the_issue_has_a_run(self) -> None:
        runs = {(c.name, r.name) for c in gs.cases() for r in c.runs}
        for want in (("exact_boundaries", "top_p_exactly_half"), ("steps_small", "min_p_1.0"), ("steps_small", "top_k_1"),
                     ("steps_small", "top_k_1048576"), ("steps_small", "temperature_0"), ("penalties", "penalty_flips_argmax"),
                     ("penalty_empty_session", "empty_window"), ("ties", "greedy_lowest_id"), ("extreme", "greedy_max_f32")):
            self.assertIn(want, runs)
        self.assertIn(128256, {len(c.logits) for c in gs.cases()})

    def test_the_check_finds_problems(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = os.path.join(tmp, "sampler")
            shutil.copytree(COMMITTED, root)
            path = os.path.join(root, "ties.json")
            with open(path, encoding="utf-8") as fh:
                doc = json.load(fh)
            doc["runs"][0]["expect"] = {"id": doc["n_vocab"]}
            doc["runs"][1]["params"]["top_p"] = 1.5
            with open(path, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(fixturelib.tokenizer_fixture_text(doc))
            os.remove(os.path.join(root, "extreme.safetensors"))
            problems = fixturelib.validate_sampler_dir(root)
        self.assertTrue(any("expect must be" in p for p in problems), problems)
        self.assertTrue(any("outside" in p for p in problems), problems)
        self.assertTrue(any("extreme.json: no extreme.safetensors" in p for p in problems), problems)


if __name__ == "__main__":
    unittest.main()
