"""Deployment identity, token boundaries, counts and controls for hybrid widths."""

import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import answer_adapters as routes
import digit_export as h
import digit_unaided as u


class Deployment(unittest.TestCase):
    def test_size_and_paths(self):
        self.assertEqual(len(h.WIDTHS), 26)
        self.assertEqual([i for i, v in enumerate(h.WIDTHS) if v != 2048], [21])
        self.assertEqual(h.WIDTHS[21], 6144)
        got = h.budget({"parameters": 1711438848, "bytes": 1063762848})
        self.assertEqual(
            got,
            {
                "parameters": 1749187584,
                "adapter_parameters": 1097728,
                "before_header": 1083325344,
            },
        )
        self.assertEqual(set(h.FILES), set(h.MODES))
        self.assertEqual(len({routes.base(k) for k in h.FILES}), 4)
        for k in h.FILES:
            self.assertEqual(routes.source(k), h)
            self.assertEqual(routes.executable(k), h.layer_runtime.SERVER)
            self.assertEqual(u.d.state_tools.adapter_files(k), (h.model(k), h.ADAPTER))
            self.assertEqual(u.z.adapter_base(k), h.model(k))
        self.assertEqual(routes.base("units-real"), h.b.path(h.b.BASE))
        self.assertIsNone(routes.executable("units-real"))
        self.assertRaises(ValueError, h.path, "unknown")

    def test_complete_arms_with_distinct_bases_and_pinned_runtime(self):
        item = {"model": "specific-model", "sha256": "adapter-sha"}
        key = "block-match"
        with (
            patch.object(h, "checked", return_value={"edits": {key: item}}),
            patch.object(
                h.layer_runtime, "checked", return_value={"library": "custom"}
            ),
        ):
            spec = routes.deployment(key)
            self.assertEqual(
                spec,
                {
                    "model": item["model"],
                    "adapter": item["sha256"],
                    "runtime": {"library": "custom"},
                },
            )
            for conf in (u.d.config(key), u.d.sc.config(key)):
                self.assertEqual({k: conf[k] for k in spec}, spec)

    def test_changed_weights_and_measurements_are_rejected(self):
        out = {"full": [[30, 5]] * 4, "digits": [[35, 8]] * 4, "nondigits": 20}
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(h, "ROOT", Path(tmp)),
            patch.object(h, "ADAPTER", Path(tmp) / "adapter"),
            patch.object(
                h, "read", return_value={"data": {"wide": dict.fromkeys(h.a.ARMS, out)}}
            ),
        ):
            h.ADAPTER.write_bytes(b"lora")
            info = {}
            for i, k in enumerate(h.FILES):
                h.model(k).write_bytes(bytes([i]) * 160)
                info[k] = {
                    "raw": out,
                    "encoded": out,
                    "model": h.checksum(h.model(k)),
                    "model_bytes": 160,
                    "header_growth": 128,
                    "sha256": h.checksum(h.ADAPTER),
                    "bytes": 4,
                }
            data = {"edits": info}
            cfg = {"before_header": 32}
            h.validate(cfg, data)
            broken = deepcopy(data)
            broken["edits"]["block-wide"]["encoded"] = {**out, "nondigits": 21}
            with self.assertRaises(ValueError):
                h.validate(cfg, broken)
            h.model("block-match").write_bytes(bytes([73]) * 160)
            with self.assertRaises(ValueError):
                h.validate(cfg, data)
            with self.assertRaises(ValueError):
                h.a.validate_score({**out, "nondigits": 19})

    def test_no_answer_or_solution_in_request(self):
        def rows(lo):
            return [
                ([i, 34, 981, 35, 1051], (1, 3, 4), 1054) for i in range(lo, lo + 400)
            ]

        with patch.object(u.d, "cached", side_effect=[rows(0), rows(400)]):
            self.assertEqual(list(u.inputs().values()), [[i, 34] for i in range(800)])
        with patch.object(u.d, "cached", side_effect=[rows(0), rows(0)]):
            self.assertRaises(ValueError, u.inputs)

    def test_trials_and_dependencies(self):
        import campaign

        tasks = list(campaign.plan())
        self.assertEqual(len({t.key for t in tasks}), len(tasks))
        positions = {t.marker: i for i, t in enumerate(tasks)}
        self.assertEqual(len(positions), len(tasks))
        self.assertLess(positions[h.a.REPEAT], positions[h.DONE])
        for k in h.FILES:
            for file in (
                u.marker(k),
                u.d.marker(k),
                u.z.marker(k),
                u.d.sc.marker(k),
                u.d.state_tools.marker(k, "direct"),
                u.t.marker(k),
            ):
                self.assertLess(positions[h.DONE], positions[file])
            self.assertLess(positions[u.teacher.DONE], positions[u.marker(k)])
            self.assertLess(positions[u.z.marker(k)], positions[u.t.marker(k)])
