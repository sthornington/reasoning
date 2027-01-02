import unittest
from unittest.mock import patch

import dense_three_frozen_report as r

m = r.m
panel = m.fresh


class FrozenTests(unittest.TestCase):
    def setUp(self):
        self.qs = panel.examples(["J" + str(i) for i in range(24)])

    def test_matched_paraphrases(self):
        panel.matched(self.qs)
        self.assertEqual(len(self.qs), 768)
        for i, q in enumerate(self.qs):
            self.assertEqual(q["gold"], self.qs[i ^ 8]["gold"])
            self.assertNotEqual(q["gold"], self.qs[i ^ 6]["gold"])
            self.assertEqual(
                "north of" in q["user"] or "south of" in q["user"], bool(i & 8)
            )
        self.qs[8]["user"] = self.qs[8]["user"].replace("north of", "south of")
        with self.assertRaises(ValueError):
            panel.matched(self.qs)

    def test_unique_drivers(self):
        self.assertEqual(
            panel.teacher_job().command[-2:], (panel.SCRIPT.name, "teacher")
        )
        self.assertEqual(panel.teacher_job().marker, panel.reference.LONG)
        self.assertIn(panel.READY, panel.teacher_job().requires)
        self.assertNotEqual(panel.READY, m.old.data.READY)
        self.assertNotEqual(panel.reference.LONG, r.prior.teacher.LONG)
        self.assertEqual(panel.job().command[-1], "--frozen-panel")
        self.assertEqual(panel.reference.panel.READY, panel.READY)
        self.assertIs(panel.reference.panel.exam, panel.exam)
        self.assertNotEqual(panel.panel.SEED, m.old.data.panel.SEED)

    def test_frozen_not_refitted(self):
        self.assertEqual(
            m.ORDER, ("labels", "factor", "teacher", "arbitrary", "rollback")
        )
        jobs = []
        for p, c in ((m.OLD, m.SMALL), (m.NEW, m.SOURCE), (m.NEW, m.SMALL)):
            stage = m.study(p).stage(c)
            target = list(m.jobs(p, c))
            self.assertEqual(len(target), 5)
            for a, j in zip(m.ORDER, target, strict=True):
                self.assertEqual(j.command[-4:], (m.SCRIPT.name, p, c, a))
                self.assertEqual(stage.gain.head(a), m.old.fit.head(m.SOURCE, a))
                self.assertEqual(stage.marker(p, a), j.marker)
                self.assertIn(m.old.fit.marker(m.SOURCE), j.requires)
                self.assertNotIn(m.old.fit.marker(m.SMALL), j.requires)
                self.assertIn(m.PANELS[p].READY, j.requires)
                self.assertIn(m.export.READY, j.requires)
                self.assertNotEqual(m.old.fit.head(m.SMALL, a), stage.gain.head(a))
            self.assertIn(target[0].marker, target[-1].requires)
            jobs.extend(target)
        self.assertEqual(15, len({j.marker for j in jobs}))
        self.assertTrue({j.marker for j in jobs} <= set(r.milestones()))
        with self.assertRaises(ValueError):
            list(m.jobs(m.OLD, m.SOURCE))
        self.assertIs(m.available(m.OLD, m.SOURCE), m.old.trial)
        with self.assertRaises(ValueError):
            m.head("other", m.BASE)
        with self.assertRaises(ValueError):
            m.head(m.SMALL, "negative")

    def test_held_input_only(self):
        data = {"prompts": [[1, 17, i] for i in range(768)]}
        inputs = m.study(m.NEW).inputs
        with patch.object(panel, "checked", return_value=data):
            try:
                self.assertEqual(
                    inputs(m.NEW), [[0, 0, *seq] for seq in data["prompts"]]
                )
                with self.assertRaises(ValueError):
                    inputs(m.OLD)
            finally:
                inputs.cache_clear()

    def test_effect_denominators(self):
        hits = set(range(768))
        self.assertEqual(r.counts(hits), (768, 384, 96, 48))
        self.assertEqual(r.wording(hits), (384, 384, 384, 0, 0, 24))
        self.assertEqual(r.wording(hits - {0, 9}), (383, 383, 382, 1, 1, 23))
        self.assertEqual(r.counts(hits - {0}), (767, 383, 95, 47))
        self.assertEqual(r.effect(self.qs, hits, hits), (768, 0, 0, 0, 0, 0))
        self.assertEqual(r.effect(self.qs, {0, 1, 2}, {1, 2, 3})[:4], (2, 1, 1, 0))
        self.assertEqual(
            r.overlap({0, 1, 2}, {1, 2, 3}, {0, 1, 3, 4}), (4, 2, 2, 1, 1, 2)
        )

    def test_pairing_and_attribution(self):
        hits = set(range(768))
        self.assertEqual(r.paired_hits(hits, 6), r.prior.units(hits)[1])
        self.assertEqual(r.paired_hits({0, 1, 6, 8}, 8), {0})
        self.assertEqual(r.paired_hits({0, 1, 6, 8}, 6), {0})
        self.assertEqual(r.paired_hits({0, 1, 6, 8}, 0), {0, 1, 6, 8})
        with self.assertRaises(ValueError):
            r.paired_hits(hits, 2)
        before = hits - {1, 2}
        after = hits - {0, 3}
        rows = list(
            r.diagnostics(self.qs, True, (hits - {1}, before), (hits - {3}, after))
        )
        self.assertEqual(rows[0][:9], ("Answers", 768, 766, 766, 1, 1, 1, 1, 0))
        self.assertEqual(rows[2][:9], ("Negation", 384, 382, 382, 1, 1, 1, 1, 0))
        self.assertEqual(rows[4][0], "Paraphrase")
        with self.assertRaises(ValueError):
            list(r.diagnostics(self.qs, False, (before, hits), (after, after)))

    def test_configuration_match(self):
        source = {
            "panel": m.NEW,
            "head": "a",
            "arm": m.BASE,
            "inputs": "x",
            "original": {"model": "wide"},
        }
        other = dict(source, original={"model": "small"})
        r.match(source, other)
        for k in ("head", "panel", "arm", "inputs"):
            with self.assertRaises(ValueError):
                r.match(source, dict(other, **{k: "invalid"}))
        with self.assertRaises(ValueError):
            r.match(source, source)

    def test_report_rejects_unpaired_rollbacks(self):
        arms = (m.BASE, m.RESET)
        files = {
            m.available(m.NEW, c).stage(c).marker(m.NEW, a)
            for a in arms
            for c in r.SIZES
        }
        with patch("pathlib.Path.is_file", lambda path: path in files):
            with self.assertRaises(ValueError):
                r.completed(m.NEW)
            files.remove(
                m.available(m.NEW, m.SMALL).stage(m.SMALL).marker(m.NEW, m.RESET)
            )
            self.assertEqual(r.completed(m.NEW), [m.BASE])


if __name__ == "__main__":
    unittest.main()
