"""Premise-response validation including suppression and attribution controls."""

import unittest

import torch

import writer_effect as e


class Effects(unittest.TestCase):
    def test_repeated_gains_and_losses(self):
        first = ({1, 2, 3}, {1, 4, 5, 6})
        second = ({1, 2, 5}, {1, 3, 4, 6})
        # Four gained twice, two lost twice, three and five disagree.
        teacher = {1, 2, 3, 4, 5}
        self.assertEqual(e.overlaps(teacher, first, second), [1, 1, 2])
        self.assertEqual(e.retained(teacher, first[1]), [3, 2])

    def test_oriented_response(self):
        true = torch.tensor([[[0.9, 0.1]], [[0.1, 0.9]]] * e.PAIRS)
        wrong = true.flip(0)
        aligned = e.moments(true, wrong, true, wrong)
        self.assertEqual(e.scores(aligned), (1, 1, 0))
        self.assertEqual(e.scores(e.moments(true, wrong, wrong, true)), (-1, 1, 2))
        flat = e.moments(true, wrong, true, true)
        self.assertEqual(e.scores(flat), (0, 0, 1))
        self.assertEqual(
            e.compare(flat, aligned, 100), ["+1.0000", "+1.0000 to +1.0000"] * 2
        )
        self.assertRaises(ValueError, e.moments, true[:-1], wrong, true, true)
        self.assertRaises(ValueError, e.compare, flat, [[], [], []])

    def test_distance_identity(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(51)
            p = [torch.rand(2 * e.PAIRS, 8, 100).softmax(-1) for _ in range(4)]
        parts = e.moments(*p)
        self.assertAlmostEqual(
            e.scores(parts)[2], e.w.average(e.w.distances(*p))[1], places=6
        )
        data = {"x": dict.fromkeys(e.TEACHERS, parts)}
        cfg = {"hashes": {"x": "a"}}

        def result():
            return e.verify(
                {"config": cfg, "data": data, "digest": e.digest(data)}, cfg
            )

        self.assertEqual(result(), data)
        parts[2][4] = 10**4
        self.assertRaises(ValueError, result)

    def test_replay(self):
        p = torch.tensor([[[0.9, 0.1]], [[0.1, 0.9]]] * (e.REPLAY // 2 + e.PAIRS))
        q = p.flip(0)
        targets = {"8B": {"guide": p, "partner": q}}
        previous = {"8B": {"a": e.w.distances(*(a[: e.REPLAY] for a in (p, q, p, q)))}}
        values = e.measure(p, q, targets, previous, "a")
        self.assertEqual(len(values["8B"][0]), e.PAIRS)
        self.assertRaises(ValueError, e.measure, q, p, targets, previous, "a")

    def test_disjoint_plan(self):
        import campaign

        self.assertEqual(len(e.fresh()), 2 * e.PAIRS)
        jobs = list(campaign.plan())
        order = [j.key for j in jobs]
        for k in (e.w.pg.base(24), e.d.keys(24)[0], e.w.keys(24)[0]):
            trial = "work-repeat-" + k
            self.assertEqual(order.count(trial), 1)
            self.assertLess(order.index("layer-reserve-" + k), order.index(trial))
            self.assertLess(order.index(trial), order.index(e.y.job(24).key))
        for n in e.t.WIDTHS:
            self.assertEqual(e.job(n).requires, (e.d.marker(n), e.y.marker(n)))
            self.assertLess(jobs.index(e.y.job(n)), jobs.index(e.job(n)))
            self.assertEqual(
                len({k for group in e.files(n).values() for k in group}), 8
            )
