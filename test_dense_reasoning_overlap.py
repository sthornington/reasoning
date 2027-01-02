import unittest

import dense_reasoning_overlap as audit
from dense_reasoning_overlap import files, p, q


class Independent(unittest.TestCase):
    def test_selection(self):
        policies = set()
        for s in p.SOURCES:
            group = tuple(
                p.donor("layers.5.mlp." + key + ".weight", s) for key in p.PROJECTIONS
            )
            self.assertEqual(tuple(v == p.c.UNIFORM for v in group), p.switches(s))
            policies.add(group)
            for key in (
                "embed_tokens.weight",
                "layers.4.self_attn.v_proj.weight",
                "norm.weight",
            ):
                self.assertEqual(p.donor(key, s), p.c.BASE)
        self.assertEqual(len(policies), 8)
        self.assertNotEqual(p.study().DONE, p.c.DONE)
        with self.assertRaises(ValueError):
            p.donor("layers.5.mlp.extra_proj.weight", p.SOURCES[0])

    def test_disjoint(self):
        paths = []
        for arm in files.ARMS:
            study = files.study(arm)
            paths.append(study.marker(arm, files.MODE))
            for s in files.b.FORMS:
                t = study.stage(arm, s)
                self.assertEqual(t.panel.panel(), files.repeat.cohort().panel(s))
                self.assertNotEqual(
                    t.marker(files.MODE),
                    files.source(arm).stage(arm, s).marker(files.MODE),
                )
                paths.append(t.marker(files.MODE))
        self.assertEqual(len(set(paths)), 20)

    def test_direction(self):
        for seed in (17983, 77013):
            panel = q.build(seed)
            groups = audit.partition(panel)
            for v in panel:
                if v.skill != q.ORDER:
                    continue
                self.assertEqual(
                    (q.ORDER, v.pair) in groups["forward"],
                    ("finishes before" in v.user) == (v.target == "YES"),
                )
                self.assertEqual(
                    audit.direction(v), audit.direction(v._replace(target=""))
                )
            with self.assertRaises(ValueError):
                audit.partition([v for v in panel if v.version == 1])
            row = next(v for v in panel if v.skill == q.ORDER)
            with self.assertRaises(ValueError):
                audit.direction(
                    row._replace(user=row.user.replace("finish before", "follow"))
                )
