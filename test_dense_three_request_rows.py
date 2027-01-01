import unittest

import numpy as np

import dense_three_request_rows_report as r

s, p = r.study, r.p


class RequestTests(unittest.TestCase):
    def test_complete_source_counterfactuals(self):
        self.assertEqual(p.schedule(p.FACT), (0,))
        self.assertEqual(p.schedule(p.WEB), (1,))
        self.assertEqual(p.schedule(p.THREE), (0, 3, 4, 14, 18, 22))
        self.assertEqual(p.schedule(p.DATE), (1, 5, 6, 7, 8, 9, 10, 11, 12, 13, 22))
        self.assertEqual(p.schedule(p.BASE), p.schedule(p.RESET))
        ids = [1, 17, 23, 19, 13, 7]
        event = (11, 11, 19, 0, 14, 2, 3, len(ids), 3, 0.91)
        p.validate(event, 3, ids, 19, p.schedule(p.THREE))
        with self.assertRaises(ValueError):
            p.validate(event, 3, ids, 19, p.schedule(p.ONE))
        with self.assertRaises(ValueError):
            p.validate((11, 11, 71, *event[3:]), 3, ids, 71, p.schedule(p.THREE))

    def test_oracle_lengths_do_not_count_as_natural(self):
        keys = [
            ("first", "both", "Example", "1999-01"),
            ("second", "web", "Other", "1999-02"),
            ("second", "read", "Other", "1999-02"),
        ]
        raw = {
            a: [
                ((p.FACT_TOKEN, 2), "FACT Wrong"),
                ((p.WEB_TOKEN, 2), "WEB 1999-01"),
                ((2,), ""),
            ]
            for a in p.ORDER
        }
        raw[p.ONE][0] = ((p.FACT_TOKEN, 2), "FACT Example")
        raw[p.TWO][0] = raw[p.ONE][0]
        raw[p.DATE][1] = ((p.WEB_TOKEN, 2), "WEB 1999-02")
        scores = r.score(keys, raw)
        self.assertEqual(len(scores), 2)
        for k in scores.values():
            self.assertEqual(
                [k[j] for j in ("source", "natural", "given", "any")], [1, 0, 0, 1]
            )
        self.assertFalse(r.exact(((1, 20), "FACT Example"), "FACT Example"))

    def test_row_isolation(self):
        f = s.f
        parent = bytes(f.LENGTH + 8 + 9 * 4 * f.source.W)
        direct = b"".join(bytes([i + 1]) * f.WIDTH for i in range(23))
        paired = b"p" * (3 * f.WIDTH)
        data = s.install(parent, direct, paired)
        for v in data.values():
            self.assertEqual(v[: s.NEW.start], parent[: s.NEW.start])
            self.assertEqual(v[s.NEW.stop :], parent[s.NEW.stop :])
            self.assertEqual(len(v), len(parent))
        self.assertEqual(data[s.SOURCE][s.NEW][: 3 * f.WIDTH], direct[: 3 * f.WIDTH])
        self.assertEqual(data[s.ARGS][s.NEW][: 3 * f.WIDTH], bytes(3 * f.WIDTH))
        self.assertEqual(data[s.PAIRS][s.NEW][3 * f.WIDTH :], direct[3 * f.WIDTH :])
        self.assertEqual(data[s.SWAP][s.NEW][: f.WIDTH], direct[f.WIDTH : 2 * f.WIDTH])
        with self.assertRaises(ValueError):
            s.install(parent, direct, paired[1:])

    def test_pair_roles_and_groups(self):
        roles = np.tile([0, 0, 0, 1, 1, 2, 1, 2, 2, 2], 96)
        self.assertEqual(len(s.pairs(len(roles), s.CHANGES)), 480)
        for key, change in ((s.CHANGES, True), (s.SAME, False)):
            for a, b in s.pairs(len(roles), key):
                self.assertEqual(a // 10, b // 10)
                self.assertEqual(bool(roles[a] != roles[b]), change)
        with self.assertRaises(ValueError):
            s.pairs(119, s.CHANGES)

    def test_plan(self):
        self.assertEqual(len(set(r.milestones())), 12)
        self.assertNotEqual(p.native.BUILD, p.diag.native.BUILD)
        for c in s.f.cap.CUTS:
            jobs = list(s.jobs(c))
            self.assertIn(s.capture.marker(c), jobs[0].requires)
            self.assertIn(p.job(c).marker, jobs[1].requires)
            self.assertEqual(jobs[7].marker, s.sessions.engine.marker(c))
            self.assertIn(jobs[7].marker, jobs[-1].requires)
            self.assertEqual(s.head(c, s.BASE), s.head(c, s.RESET))
