import unittest

import dense_three_receipts_report as report
import dense_three_receipts_retrieve as r

fit, t, k = r.fit, r.t, r.k


class AttentionTest(unittest.TestCase):
    def test_training_only(self):
        self.assertEqual(
            fit.location([10, 11, 12, 13, 10], [11, 12, 13, 2]), [1, 2, 3, k.MAXLEN]
        )
        for v in ([1, 2, 3], [10, 11, 12, 13, 11, 12, 13]):
            with self.assertRaises(ValueError):
                fit.location(v, [11, 12, 13, 2])
        with self.assertRaises(ValueError):
            fit.location([11, 12, 13], [11, 12, 13, 17])

    def test_cost(self):
        self.assertEqual(fit.COUNT, 90176)
        self.assertEqual(fit.SIZE, 360720)
        self.assertEqual(fit.flags(fit.CARRY), (16, 9, 6, 0))
        self.assertEqual(fit.flags(fit.MEAN), (16, 9, 6, 1))
        self.assertEqual(fit.flags(fit.ROLL), (16, 9, 6, 2))
        self.assertEqual(fit.flags(fit.LATE), (16, 9, 0, 0))
        self.assertEqual(fit.flags(fit.EARLY), (16, 4, 0, 0))
        with self.assertRaises(ValueError):
            fit.head("bad")

    def test_generation(self):
        program = r.b.program(r.n.runner.TOOLS)
        self.assertIn("check(!capture && depth==11", program)
        self.assertIn("for(int i=0;i<vocab;++i)", program)
        self.assertIn("tok=i==ids.size() ? 2 : ids[i]", program)
        self.assertIn("p.apply(changed)", program)
        self.assertNotIn("Missing prompt positions", program)
        capture = k.program(r.n.runner.TOOLS)
        self.assertIn("capture && depth==11 && !gpu", capture)
        self.assertIn("for(int site:{9,10})", capture)
        m = r.stage()
        self.assertIs(m.trace.b, r.b)
        self.assertIsNot(t.trace.b, r.b)
        self.assertEqual(m.mode(t.RESTORE), m.mode(t.SHORT))
        self.assertEqual({m.variant(a) for a in r.ORDER}, {t.z.EDGE})
        for a in fit.ARMS:
            self.assertEqual(m.mode(a), fit.head(a))

    def test_four_decision_requirement(self):
        q = t.q
        d = {}
        for s in q.TEST:
            for device, a in (("120B", "t"), (t.GPU, "x"), (t.CPU, "x")):
                count = 3 if device == t.CPU else 4
                scores = {
                    (q.CALL, i, j): (True, True) for i in range(count) for j in (0, 1)
                }
                if device == "120B":
                    scores[q.CALL, 2, 1] = (False, False)
                elif s == q.SHIFT:
                    scores[q.CALL, 1, 0] = (True, False)
                d[device, a, s] = (scores,)
        self.assertEqual(
            report.pair_retention(d, t.GPU, "x", "t", q.CALL), (3, 2, 1, 1)
        )
        self.assertEqual(
            report.pair_retention(d, t.CPU, "x", "t", q.CALL), (2, 1, 1, 1)
        )

    def test_jobs(self):
        jobs = list(r.jobs())
        self.assertEqual(len(jobs), 12)
        self.assertEqual(len({j.marker for j in jobs}), len(jobs))
        self.assertEqual(jobs[3].command[-1], "--receipt-attention")
        self.assertEqual(jobs[-2].marker, r.stage().marker(t.GPU, t.RESTORE))
        self.assertEqual(jobs[-1].marker, r.stage().marker(t.CPU, t.RESTORE))
        for i, job in enumerate(jobs[4:-1], 4):
            self.assertIn(jobs[i - 1].marker, job.requires)
            self.assertIn(r.b.native.BUILD, job.requires)

    def test_query_donors(self):
        qfit = report.refit.fit
        normal, paired, other = [qfit.donors(a) for a in qfit.ARMS]
        self.assertEqual(normal, list(range(160)))
        for donors in (paired, other):
            self.assertEqual(sorted(donors), normal)
        for i in normal:
            self.assertEqual(paired[i], i ^ 4)
            self.assertEqual(other[i] % 8, paired[i] % 8)
            self.assertNotEqual(other[i] // 8, i // 8)
        self.assertEqual(report.refit.head(t.RESTORE), fit.head(fit.LATE))
        with self.assertRaises(ValueError):
            qfit.donors("bad")

    def test_duplicate_and_switch(self):
        ids = [[13, 14, 15, 19, 20, 21]] * 160
        gold = [[13, 14, 15, 2] if i % 8 < 4 else [19, 20, 21, 2] for i in range(160)]
        alt = report.refit.fit.paired(ids, gold)
        self.assertEqual(alt[:8], [0, 3, 3, 3, 3, 0, 0, 0])
        gold[5] = gold[1]
        with self.assertRaises(ValueError):
            report.refit.fit.paired(ids, gold)

    def test_replay_has_no_target_channel(self):
        h = report.swap.held
        code = h.program(r.n.runner.TOOLS)
        self.assertNotIn("gold", code)
        self.assertNotIn(">>target", code)
        self.assertIn("probe.values[10]", code)
        self.assertEqual(len(h.prompts()), 384)
        self.assertEqual(len(set(h.prompts())), 384)
        self.assertEqual(report.swap.job().requires, (report.refit.fit.DONE, h.DONE))
        self.assertEqual(
            list(report.refit.jobs())[-2].marker,
            report.refit.stage().marker(t.GPU, t.RESTORE),
        )

    def test_attention_swap(self):
        import torch

        key = torch.eye(fit.RANK)[:3].expand(2, 3, -1)
        query = torch.eye(fit.RANK)[:2]
        mask = torch.ones(2, 3, dtype=torch.bool)

        def selected(q):
            return report.swap.scores(q, key, mask).argmax(1).tolist()

        self.assertEqual(selected(query), [0, 1])
        self.assertEqual(selected(query.flip(0)), [1, 0])
        self.assertEqual(selected(query), [0, 1])
        mask[1, 1] = False
        self.assertNotEqual(selected(query)[1], 1)

    def test_same_question_and_evidence(self):
        p = report.layout.p
        self.assertEqual(len(p.validate()), 64)
        self.assertEqual(len(set(p.prompts())), 192)
        self.assertFalse(p.old_codes() & {int(v.target) for v in p.panel(p.TEST[0])})
        for j, (before, after) in enumerate(p.PAIRS):
            for i, case in enumerate(p.panel(before)):
                listing, question = p.phrases(p.problems()[i], bool(j))
                self.assertEqual(case.prompt[1], listing + " " + question)
                other = p.panel(after)[i]
                self.assertEqual(other.prompt[1], question + " " + listing)
                self.assertEqual(case._replace(prompt=other.prompt), other)
                self.assertNotEqual(case.target, p.panel(before)[i ^ 1].target)

    def test_key_exchange(self):
        import torch

        p = report.layout.pos
        keys = torch.arange(18).reshape(2, 9)
        sites = torch.tensor([[1, 4], [6, 3]])
        swapped = p.replace_keys(keys, sites, 0)
        self.assertEqual(int(swapped[0, 1]), int(keys[1, 3]))
        self.assertEqual(int(swapped[0, 4]), int(keys[1, 6]))
        self.assertTrue(torch.equal(p.replace_keys(swapped, sites, 0), keys))
        self.assertTrue(torch.equal(keys[:, [0, 2, 5, 7]], swapped[:, [0, 2, 5, 7]]))
        self.assertTrue(
            torch.equal(keys[:, [1, 4]], p.replace_keys(keys, sites, -1)[:, [1, 4]])
        )
        with self.assertRaises(ValueError):
            p.replace_keys(keys, sites, 2)

    def test_order_jobs(self):
        layout = report.layout
        jobs = list(layout.jobs())
        self.assertEqual(len(jobs), 9)
        for dev in t.BACKENDS:
            self.assertEqual(layout.stage().arms(dev)[0], fit.LATE)
            self.assertEqual(layout.stage().arms(dev)[-1], t.RESTORE)
            self.assertEqual(
                layout.stage().mode(fit.LATE), layout.stage().mode(t.RESTORE)
            )
            for form in layout.p.TEST:
                self.assertEqual(len(layout.stage().cases(dev, form)), 48)
        self.assertIn(layout.p.DONE, jobs[-1].requires)
        self.assertEqual(
            jobs[-1].marker,
            layout.p.study().reference(layout.p.TEST[-1]).marker(t.q.p.ref.LONG),
        )
        self.assertEqual(jobs[1].marker, layout.pos.DONE)
        self.assertIn(report.channels.DONE, jobs[1].requires)
        self.assertIn(jobs[-2].marker, set(report.milestones()))

    def test_order_change(self):
        self.assertEqual(report.order_change({0, 1}, {1, 2, 3})[:4], (1, 2, 1, 1))
        self.assertEqual(report.order_change({2}, {2}), (1, 0, 0, 0, 0, 0))
        self.assertEqual(
            report.order_change(set(), set(range(24))), (0, 24, 0, 24, 24, 24)
        )
        with self.assertRaises(ValueError):
            report.order_change({24}, set())

    def test_repeated_selection(self):
        q = t.q
        for split in q.TEST:
            rows = q.panel(split)
            replies = [(r.key or r.target, 4, True) for r in rows]
            for kind in (q.ROUTE, q.CALL, q.READ):
                self.assertEqual(
                    report.selection_counts(rows, replies, kind), (24, 24, 0, 0, 24)
                )
            for i in range(0, len(rows), 8):
                replies[i + 5] = replies[i + 1]
            counts = report.selection_counts(rows, replies, q.ROUTE)
            self.assertEqual(counts[2:], (0, 24, 0))
            self.assertEqual(sum(counts[:2]), 48)
            with self.assertRaises(ValueError):
                report.selection_counts(rows[:-1], replies[:-1], q.CALL)
