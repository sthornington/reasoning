import struct
import unittest
from unittest.mock import patch

import dense_three_lexicon_report as report

v = report.compact
alpha = report.alphabet
lex, u, t = v.lex, v.u, v.t


class VocabularyCuts(unittest.TestCase):
    def test_recursive_closure_keeps_multiple_derivations(self):
        words = [b"x", b"y", b"z", b"rare", b"yz", b"xy", b"xyz"]
        rules = [(0, 1, 5), (1, 2, 4), (5, 2, 6), (0, 4, 6)]
        self.assertEqual(lex.closure(words, [6], rules), {0, 1, 2, 4, 5, 6})
        self.assertEqual(
            lex.select(words, rules, [6], lex.USED, 6, 3), (0, 1, 2, 4, 5, 6)
        )
        self.assertEqual(lex.select(words, rules, [6], lex.LOW, 6, 3), tuple(range(6)))
        with self.assertRaises(ValueError):
            lex.select(words, rules, [6], lex.USED, 5, 3)
        with self.assertRaises(ValueError):
            lex.closure(words, [6], [(1, 1, 4)])
        with self.assertRaises(ValueError):
            lex.select(words, rules, [77], lex.LOW, 6, 3)

    def test_ascii_contents_and_exclusions(self):
        self.assertEqual(len(alpha.alphabet()), 128)
        self.assertTrue(set("abc?!09") <= alpha.alphabet())
        self.assertFalse("é" in alpha.alphabet())
        tokens = (
            [b"<special>"]
            + [x.encode() for x in sorted(alpha.alphabet())]
            + ["é".encode(), b"ab", "aé".encode()]
        )
        prior = len(tokens)
        with (
            patch.object(alpha.lex, "N", prior),
            patch.object(alpha.lex, "MANDATORY", 130),
            patch.object(alpha.lex, "SPECIAL", 1),
            patch.object(alpha, "SIZE", 131),
        ):
            i, j = tokens.index(b"a"), tokens.index(b"b")
            rules = [(i, j, 130), (i, 129, 131)]
            self.assertEqual(
                alpha.select(tokens, rules, [131], alpha.KEY), tuple(range(131))
            )
            self.assertEqual(
                alpha.select(tokens, rules, [], alpha.KEY), tuple(range(131))
            )
            with self.assertRaises(ValueError):
                alpha.select(tokens, [(i, j, 131)], [], alpha.KEY)

    def test_arrays_and_bounds(self):
        key = "some_key"
        values = [b"bpe", b"several words", b"x"]
        data = struct.pack("<Q", len(key)) + key.encode() + lex.strings(values)
        self.assertEqual(lex.read_strings(data, key), (8 + len(key), len(data), values))
        with self.assertRaises(ValueError):
            lex.read_strings(data[:-1], key)
        with self.assertRaises(ValueError):
            lex.read_strings(data + data, key)

    def test_tensor_alignment(self):
        self.assertEqual(lex.QROW * lex.N, 158597120)
        for k in [lex.K, alpha.SIZE]:
            self.assertEqual(lex.QROW * k % 32, 0)
        self.assertEqual((lex.N - lex.K) * lex.WIDTH, 357564416)
        self.assertEqual((lex.N - alpha.SIZE) * lex.WIDTH, 138231808)
        self.assertNotEqual(v.u.lib.native.BUILD, alpha.u.lib.native.BUILD)
        self.assertIn("llama_vocab_n_tokens(v)==4096", v.u.lib.native.program())
        self.assertIn("llama_vocab_n_tokens(v)==81984", alpha.lib.native.program())

    def test_compare_tokens_is_not_an_action_score(self):
        x = (1.0,) + (0.0,) * 8
        y = (0.0, 1.0) + (0.0,) * 7
        z = (0.0, 1.5) + (0.0,) * 7
        stats = v.compare_tokens([[4], [5], [7]], [[4], [6], [8]], [x, x, y], [x, y, z])
        self.assertEqual(stats, [[1, 1, 1, 0.0], [2, 1, 0, 1.0]])
        with self.assertRaises(ValueError):
            v.compare_tokens([[4]], [], [x], [x])

    def test_selection_inputs_do_not_use_evaluation(self):
        fake = [[3000, 128000, 44]]
        with (
            patch.object(lex.a, "checked") as checked,
            patch.object(lex.n, "check_rows", return_value=(fake, 1, 1)),
        ):
            self.assertEqual(lex.training.__wrapped__(), {44, 3000, 128000})
            self.assertEqual(
                [c.args[0] for c in checked.call_args_list], [lex.a.TRAIN, *lex.a.DEV]
            )
        self.assertEqual([len(u.panels()[g]) for g in (u.TRAIN, *u.h.ALL)], [1152] * 4)

    def test_packaged_prompt_matches_the_student(self):
        local = report.export.local
        self.assertEqual(local.ACTIONS, v.a.p.ACTIONS)
        for system, user in v.sample(v.CPU)[0]:
            self.assertEqual(
                local.encode({"system": system, "user": user}),
                bytes(v.n.prior.encode((system, user))),
            )
        with self.assertRaises(ValueError):
            local.encode({"system": "ok", "user": "bad\0"})
        with self.assertRaises(TypeError):
            local.encode({"system": "ok", "user": None})

    def test_isolated_action_decoder(self):
        local = report.export.local
        for i, action in enumerate(v.a.p.ACTIONS):
            scores = tuple(float(i == j) for j in range(9))
            self.assertEqual(local.decide(scores), {"action": action, "scores": scores})
        for bad in [(0.0,) * 9, (0.0,) * 8, (float("nan"),) + (0.0,) * 8]:
            with self.assertRaises(ValueError):
                local.decide(bad)
        env = report.export.environment(report.export.ROOT)
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "")
        self.assertNotIn("PYTHONPATH", env)
        self.assertIn(report.export.marker(9), set(report.milestones()))

    def test_exported_runs_and_queue(self):
        self.assertEqual(v.sample(v.GPU)[0], t.inputs(v.GPU))
        self.assertEqual(len(v.sample(v.CPU)[0]), 96)
        with self.assertRaises(ValueError):
            v.marker(v.CPU, 6, 0)
        with self.assertRaises(ValueError):
            v.marker(v.GPU, 9, 4)
        queue = list(v.jobs()) + list(alpha.jobs())
        self.assertEqual(len(queue), 28)
        self.assertEqual(len({j.key for j in queue}), 28)
        self.assertEqual(len({j.marker for j in queue}), 28)
        for mod in (v, alpha.v):
            self.assertEqual(mod.ORDER[0], mod.ORDER[-1])
            self.assertIn(mod.marker(mod.GPU, 9, 3), set(report.milestones()))
            self.assertEqual(mod.ORDER[1], mod.lex.USED)
            self.assertTrue(mod.u.lib.native.BUILD in {j.marker for j in queue})
