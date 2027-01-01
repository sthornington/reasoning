"""Counterfactual continuation, coordinate controls, rollback and scoring tests."""

from collections import Counter
from unittest import TestCase

import numpy as np

import dense_three_tail_report as study

export, mute, fit = study.trial, study.mute, study.fit
states = fit.states


class ContinuationTests(TestCase):
    def test_offsetting_name_changes(self):
        change, same = study.score.QUERY, study.score.SAME
        key = (("parcel", 0), ("parcel", 0))
        alt = (("parcel", 1), ("parcel", 1))
        old = {change: {key: "wrong"}, same: {alt: "correct"}}
        new = {change: {key: "correct"}, same: {alt: "wrong"}}
        both = {change: new[change], same: old[same]}
        self.assertEqual(
            study.query_totals(old, new, both)[:8], [1, 1, 1, 0, 1, 1, 1, 0]
        )
        self.assertEqual(
            study.query_totals(old, new, old)[:8], [0, 0, 1, 0, 0, 0, 1, -1]
        )
        with self.assertRaises(ValueError):
            study.query_totals(old, new, {change: new[change], same: new[change]})

    def test_clustered(self):
        self.assertEqual(study.clustered([2] * 8), (16, 16, 16))
        self.assertEqual(study.clustered([-1, 1] * 4), (0, -6, 6))
        self.assertEqual(study.clustered([0] * 7 + [1]), (1, 0, 3))
        with self.assertRaises(ValueError):
            study.clustered([1] * 7)

    def test_counterfactuals(self):
        qs = states.data.questions()
        selected = [qs[i] for i in states.select(qs)]
        self.assertEqual(len(selected), 576)
        for attrs in [("query", "direction"), ("left", "right")]:
            counts = Counter(
                (q.kind, q.world, q.code, q.limit, *(getattr(q, k) for k in attrs))
                for q in selected
            )
            self.assertEqual(len(counts), 576)
        inputs = [[i] for i in range(len(qs))]
        a = states.suffixes(qs, inputs)
        self.assertEqual(
            a, states.suffixes([q._replace(answer="") for q in qs], inputs)
        )
        self.assertEqual(len(a), 1152)
        for left, right in zip(a[::2], a[1::2], strict=True):
            self.assertEqual(left[:-1], right[:-1])
            self.assertNotEqual(left[-1], right[-1])
        with self.assertRaises(ValueError):
            states.select(qs[:-1])

    def test_intervention_and_rollback(self):
        self.assertIn("bridge.patch=step>0;", mute.program())
        old = ([([11, 9, 2], "")], [0.5])
        new = ([([11, 2], "")], [0.5])
        mute.validate(fit.ROUTE, new, old)
        with self.assertRaises(ValueError):
            mute.validate(mute.RESTORE, new, old)
        with self.assertRaises(ValueError):
            mute.validate(fit.ROUTE, ([([12, 2], "")], [0.5]), old)
        with self.assertRaises(ValueError):
            mute.validate(fit.ROUTE, (old[0], [0.4]), old)
        self.assertEqual(mute.model(mute.OPEN), mute.model(mute.RESTORE))

    def test_project(self):
        rng = np.random.default_rng(744)
        x = {
            k: rng.normal(size=(n, 32))
            for k, n in (
                ("guard", 6),
                ("parcel", 8),
                ("inventory", 12),
                ("after", 24),
                ("prior", 13),
            )
        }
        route, wide = rng.normal(size=(2, 32, 8))
        labels = np.arange(24) % 4
        saved, stats = fit.project(x, route, wide, labels)
        blind, _ = fit.project(x, route, wide, rng.permutation(labels))
        self.assertTrue(all(0 <= s <= 1 for s in stats))
        for arm, d in saved.items():
            np.testing.assert_allclose(d, blind[arm])
            parent = wide if arm == fit.BOOST else route
            np.testing.assert_allclose(x["guard"] @ (d - parent), 0, atol=1e-10)
            if arm != fit.BALANCE:
                np.testing.assert_allclose(x["parcel"] @ (d - parent), 0, atol=1e-10)
        self.assertAlmostEqual(
            np.linalg.norm(saved[fit.QUIET] - route),
            np.linalg.norm(saved[fit.SHAM] - route),
        )
        self.assertFalse(np.allclose(saved[fit.QUIET], saved[fit.SHAM]))
        space = fit.null_space(np.vstack([x["guard"], x["parcel"]]))
        u = np.linalg.svd(x["after"] @ space, full_matrices=False)[0]
        for arm in (fit.QUIET, fit.BOOST):
            np.testing.assert_allclose(
                u[:, :4].T @ x["after"] @ saved[arm], 0, atol=1e-9
            )
        with self.assertRaises(ValueError):
            fit.project(x, route, wide, labels % 2)
        with self.assertRaises(ValueError):
            fit.null_space(np.ones((3, 8)))

    def test_fresh_contrasts(self):
        qs = export.fresh.questions()
        previous = {
            q.prompt for q in [*states.data.questions(), *states.data.cases.questions()]
        }
        self.assertFalse(previous.intersection(q.prompt for q in qs))
        raw = [([states.LABELS[q.answer], 2], q.answer) for q in qs]
        scores = study.counts(qs, raw)
        old = list(raw)
        i = next(
            i
            for i, q in enumerate(qs)
            if q.kind == "parcel" and q.limit == 1 and q.left != q.right
        )
        old[i] = ([states.LABELS[qs[i].answer]], qs[i].answer)
        a, b = study.changes(qs, "parcel", old, raw, scores["parcel"])
        previous = study.counts(qs, old)["parcel"]
        self.assertEqual(
            study.reply_delta(qs, "parcel", old, raw, previous, scores["parcel"]),
            (0, 1, 0, 1, 0, 1),
        )
        self.assertEqual(
            study.reply_delta(qs, "parcel", raw, old, scores["parcel"], previous),
            (0, 0, 1, 0, 1, 0),
        )
        wrong = list(old)
        wrong[i] = ([9], "")
        self.assertEqual(
            study.reply_delta(qs, "parcel", wrong, raw, previous, scores["parcel"]),
            (1, 1, 0, 0, 0, 0),
        )
        self.assertEqual(a, [1152, 1, 1, 1151, 1152, 1, 0, 1, 0])
        self.assertEqual(b, [1152, 1151, 1152, 1, 0, 96, 95, 96, 48])

    def test_files_and_jobs(self):
        jobs = [
            states.job(),
            *mute.jobs(),
            fit.job(),
            export.fresh.job(),
            export.fresh.reference_job(),
        ]
        for k in export.PANELS:
            jobs.extend(export.jobs(k))
            self.assertEqual(export.stage(k).runner, mute.native)
        self.assertEqual(len(jobs), len({j.marker for j in jobs}))
        self.assertTrue(set(study.milestones()) <= {j.marker for j in jobs})
        self.assertNotEqual(mute.runner().EXE, mute.native.EXE)
        self.assertIn(export.fresh.READY, [j.marker for j in jobs])
        self.assertEqual(
            export.stage(export.NEW).cases.questions(), export.fresh.questions()
        )
