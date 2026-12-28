"""Offline checks for command recovery at a fixed deployment size."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch

import action_filter as af
import action_recovery as ar
import action_refit as ref
import gate_prefix
import gate_report


class Recovery(unittest.TestCase):
    def test_request_correction_preserves_verdict_and_guard(self):
        # Requests share a large component with verdicts and each has a
        # distinct direction available to recover the missing response.
        eye = torch.eye(10)
        states = torch.stack([eye[0], eye[1], eye[0] + eye[2], eye[1] + eye[3]])
        split = {"read": [0, 1], "request": [2, 3]}
        base = torch.zeros((2, 10))
        full = eye[:2].clone()
        full[:, 8:] = 0.5
        result = ref.corrections(base, full, base, states, eye[8:], split)
        for x in result.values():
            self.assertLessEqual(float(x.norm()), float(full.norm()) + 1e-6)
            self.assertEqual(int(x[:, [0, 1, 8, 9]].count_nonzero()), 0)
        self.assertTrue(torch.allclose(result["reverse"], -result["request"]))
        self.assertTrue(
            torch.allclose(result["average"].norm(), result["request"].norm())
        )
        self.assertTrue(
            torch.allclose(
                states[2:] @ result["request"].T, torch.eye(2) / (1 + ref.RIDGE)
            )
        )
        self.assertFalse(torch.allclose(result["average"], result["request"]))
        self.assertRaises(
            ValueError, ref.corrections, base, full, base, states, eye[2:], split
        )

    def test_fresh_triplets(self):
        cat = {
            f"2023-{i + 1:02d}": {"magnitude": 7.2 if i < 6 else 7.1, "id": str(i)}
            for i in range(12)
        }
        panels = ref.make_panels(cat)
        self.assertEqual(panels, ref.make_panels(cat))
        (first, x), (second, y) = panels.values()
        self.assertEqual(len(set(first + second)), 72)
        self.assertEqual(x[::3], ["FACT"] * 12)
        self.assertEqual(y[1::3], ["WEB"] * 12)
        self.assertTrue(
            all({i, j} == {"YES", "NO"} for i, j in zip(x[2::3], y[2::3], strict=True))
        )
        for cases in (first, second):
            for j, name in enumerate(ref.NAMES):
                lines = [set(user.splitlines()) for _, user in cases[j * 3 : j * 3 + 3]]
                self.assertEqual([len(lines[2] - s) for s in lines], [1, 1, 0])
                self.assertTrue(
                    next(iter(lines[2] - lines[0])).startswith(name + " exhibit.")
                )
                self.assertTrue(next(iter(lines[2] - lines[1])).startswith("USGS "))

    def test_restored_cases_exclude_shared_and_novel(self):
        self.assertEqual(
            af.restored_cases(set("abcd"), set("cdef"), set("adeg")), [2, 1, 2, 1, 1, 1]
        )

    def test_rule_targets_require_present_evidence(self):
        q = {
            "q": "check",
            "need": "both",
            "above": True,
            "name": "a",
            "month": "b",
            "card": "123",
        }
        training = [
            {"user": "check\nweb b", "gold": "FACT a"},
            {"user": "check\nfacts a\nweb c", "gold": "WEB b"},
            {"user": "check\nfacts a\nweb b", "gold": "YES 123 7.0"},
            {"user": "check\nfacts a\nweb b", "gold": "NO 123 7.0"},
        ]
        result = ar.rule_matches(
            training,
            [q],
            {"b": {"magnitude": 7.0}},
            lambda _, kind, key: kind + " " + key,
        )
        self.assertEqual(result, 3)

    def test_shared_gain_needs_two_new_successes(self):
        def record(wins):
            return (
                {
                    "first": {(n, "measurement", True) for n in wins},
                    "correct": set(),
                    "minimal": set(),
                    "reading": set(),
                },
                None,
            )

        rows = {
            ar.a.source("intact"): record("abd"),
            ar.a.source("cut"): record("b"),
            ar.arms("intact")[0]: record("ace"),
            ar.arms("cut")[0]: record("ac"),
        }
        lines = gate_report.width_changes(rows, 24)
        self.assertIn("| Full command | First | 2 | 2 | 1 | 2 | 1 | 1 |", lines)

    def test_conditioning_requires_same_exhibit_and_comparison(self):
        card = ("name", "measurement", True)
        web = ("name", "mismatch", True)
        read = ("name", "reading", True)
        scores = {
            "reading": {read, ("name", "reading", False)},
            "first": {card, ("name", "mismatch", False)},
            "minimal": {card},
        }
        self.assertEqual(
            list(map(len, gate_report.conditional_groups(scores))), [1, 1, 0, 0, 0]
        )
        scores["first"].add(web)
        self.assertEqual(
            list(map(len, gate_report.conditional_groups(scores))), [1, 2, 1, 1, 0]
        )
        scores["minimal"].add(web)
        self.assertEqual(gate_report.conditional_groups(scores)[-1], {("name", True)})
        scores["first"].remove(card)
        self.assertRaises(ValueError, gate_report.conditional_groups, scores)

    def test_remove_only_protected_response(self):
        labels = list(ar.a.LABELS) * 48
        split = af.groups(labels)
        self.assertEqual(set(split["request"]), set(range(192)) - set(split["read"]))
        self.assertTrue(
            all(sum(labels[i] == k for i in split["mixed"]) == 24 for k in ar.a.LABELS)
        )
        self.assertRaises(ValueError, af.groups, labels[:-1])
        x = torch.eye(200)
        w = torch.zeros((8, 200))
        b = torch.eye(8)
        updates, info = af.filter_layer((w, b), (w + 1, b), x[:192], x[192:], split)
        for mode in ("read", "request", "mixed"):
            result = updates[mode][0]
            self.assertEqual(int(result[:, split[mode]].count_nonzero()), 0)
            self.assertEqual(int(result[:, 192:].count_nonzero()), 0)
            self.assertEqual(int(result.count_nonzero()), 8 * 96)
        self.assertAlmostEqual(info["scale"]["norm"], info["read"]["norm"], places=5)
        self.assertEqual(info["read"]["request"], 1)
        self.assertEqual(info["request"]["read"], 1)
        self.assertTrue(w.equal(torch.zeros_like(w)))

    def test_reading_and_search_denominators(self):
        rows = [
            {
                "uid": q["uid"],
                "actions": [["web" if q["need"] != "read" else "cutoff", "", 0]],
            }
            for q in ar.g.panel()
        ]
        self.assertEqual(ar.first_actions(rows), [120, 0, 0, 0, 0, 24])
        rows[0]["uid"] = "wrong"
        self.assertRaises(ValueError, ar.first_actions, rows)

    def test_controls_keep_command_and_close(self):
        samples = [([1, 34], [8, 9], [5, 11, 2])] * ar.EXAMPLES
        for mode, work in (
            ("work", [8, 9]),
            ("empty", []),
            ("reverse", [9, 8]),
            ("random", [8, 9]),
        ):
            batch = ar.examples(samples, mode)
            self.assertEqual(len(batch), ar.p.STEPS)
            self.assertTrue(
                all(xs == [([1, 34, *work, 35], [5, 11, 2])] * 8 for xs in batch)
            )
        self.assertRaises(ValueError, ar.examples, samples, "unknown")
        seqs = [[[8, 9], 2, "closed"]] * ar.EXAMPLES
        self.assertEqual(ar.r.stats(seqs, ar.EXAMPLES)["kept"], 384)
        self.assertRaises(ValueError, ar.r.check_work, seqs[:-1], ar.EXAMPLES)

    def test_schedule(self):
        import campaign

        plan = list(campaign.plan())
        jobs = {job.key: i for i, job in enumerate(plan)}
        for kind in ar.f.MODELS:
            fit = ar.job(kind)
            self.assertLess(jobs[ar.r.job(kind).key], jobs[fit.key])
            self.assertEqual(len(ar.arms(kind)), 4)
            self.assertLess(jobs[fit.key], jobs[af.job(kind).key])
            self.assertLess(jobs[af.job(kind).key], jobs[ref.job(kind).key])
            for key in ar.arms(kind) + af.arms(kind) + ref.arms(kind):
                source = (
                    ref.job(kind)
                    if key in ar.f.REFIT
                    else af.job(kind)
                    if key in ar.f.FILTERED
                    else fit
                )
                self.assertEqual(ar.f.receipt(key), source.marker)
                for stage in (
                    "state-tool-direct-",
                    "independent-direct-",
                    "independent-deliberating-",
                    "layer-reserve-",
                ):
                    self.assertLess(jobs[source.key], jobs[stage + key])

    def test_lookup_subsets(self):
        panel = gate_prefix.g.panel()
        data = {"lengths": [17 if q["need"] == "web" else 16 for q in panel]}
        scores = {
            stage: ({q["uid"] for q in panel if q["need"] != "web"},)
            for stage in ("empty", "first4", "first16", "full", "reverse")
        }
        rows = gate_prefix.subsets(data, scores)
        self.assertEqual(
            [v[1:] for v in rows], [[72] * 6, [48] + [0] * 5, [48] + [0] * 5]
        )

    @torch.no_grad()
    def test_four_fits_reload_and_rollback(self):
        from transformers.models.ministral3.configuration_ministral3 import (
            Ministral3Config,
        )
        from transformers.models.ministral3.modeling_ministral3 import (
            Ministral3ForCausalLM,
        )

        model_cfg = Ministral3Config(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=160,
            num_hidden_layers=8,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            pad_token_id=0,
        )
        with torch.random.fork_rng(devices=[]), TemporaryDirectory() as tmp:
            torch.manual_seed(234)
            model = Ministral3ForCausalLM(model_cfg).eval().requires_grad_(False)
            engine = SimpleNamespace(model=model, tok=SimpleNamespace(pad_token_id=0))
            parent = [
                (torch.randn(8, 160).half() / 30, torch.randn(16, 8).half() / 30)
                for _ in range(8)
            ]
            source = ar.a.source("cut")
            cfg = {
                "width": 160,
                "adapter": "test",
                "source": source,
                "seed": 42,
                "steps": 2,
                "layers": {"best": [4, 5, 6, 7], "random": [0, 1, 2, 3]},
            }
            training = [([1, i + 3, 34], [9, 12, 13], [7, 8, 2]) for i in range(16)]

            def path(key):
                return Path(tmp) / (key + ".pt")

            def save(gg, dest, params):
                with dest.open("wb") as stream:
                    torch.save(params, stream)
                return torch.load(dest, weights_only=True)

            batch = ar.s.n.transfer.batch
            save(None, path(source), parent)
            with (
                patch.object(ar.f, "path", path),
                patch.object(
                    ar.f.r.b,
                    "load_adapter",
                    lambda gg, dest, *_: torch.load(dest, weights_only=True),
                ),
                patch.object(ar.d, "export", save),
                patch.object(
                    ar.s.n.transfer, "batch", lambda xs, pad, dev: batch(xs, pad, "cpu")
                ),
                patch.object(ar.p, "guards", lambda: None),
                patch.object(
                    ar.p, "encode", lambda *_: [[1, i, 12] for i in range(3, 11)]
                ),
                patch.object(ar.p, "STEPS", 2),
            ):
                edits = ar.train(engine, None, cfg, training)
                data = {
                    "work_digest": "2" * 64,
                    "work": {"closed": 192, "early": 0, "kept": 384, "capped": 0},
                    "edits": edits,
                }
                ar.validate(cfg, data)
                edits[ar.arms("cut")[0]]["layers"] = [2, 3, 4, 5]
                self.assertRaises(ValueError, ar.validate, cfg, data)
                cfg.update(full=ar.arms("cut")[0], full_sha="sample")
                train = [
                    ([1, *ids, 34], [9, 10], [7, 8, 2])
                    for ids in torch.randint(3, 60, (192, 3)).tolist()
                ]
                panels = {
                    k: (
                        (torch.randint(3, 60, (36, 5)), torch.full((36,), 4)),
                        None,
                        ["FACT", "WEB", "YES"] * 12,
                    )
                    for k in ar.a.SETS[1:]
                }
                tokens = {k: {i} for i, k in enumerate(ar.a.LABELS)}
                with patch.object(ar.a, "token_ids", lambda _: tokens):
                    filtered = af.evaluate(
                        engine, None, cfg, train, panels, list(ar.a.LABELS) * 48
                    )
                filtered.update(training_digest="1" * 64, work_digest="2" * 64)
                af.validate(cfg, filtered)
                cfg.update(protected=af.arms("cut")[0], protected_sha="sample")
                with patch.object(ar.a, "token_ids", lambda _: tokens):
                    refitted = ref.evaluate(
                        engine,
                        None,
                        cfg,
                        train,
                        dict(zip(ref.DIRECTIONS, panels.values(), strict=True)),
                        list(ar.a.LABELS) * 48,
                    )
                refitted.update(training_digest="3" * 64, work_digest="4" * 64)
                ref.validate(cfg, refitted)
                del refitted["held"]["first"]["average"]
                self.assertRaises(ValueError, ref.validate, cfg, refitted)
                del filtered["scores"]["transfer"]["read-last"]
                self.assertRaises(ValueError, af.validate, cfg, filtered)
            self.assertFalse(
                any(m._forward_hooks or m._forward_pre_hooks for m in model.modules())
            )
