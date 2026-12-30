from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import dense_tile_balance as balance
import dense_tile_compose as x
import dense_tile_mixed as mixed
from binding_portable import checksum


class Assembly(TestCase):
    def test_sensitivity_removes_whole_groups(self):
        import numpy as np

        weights = np.ones((4, 32))
        gap = np.zeros_like(weights)
        gap[:3, 5] = -1
        self.assertEqual(balance.sensitivity(gap, weights)[:3], (1, 0, 39))
        gap.fill(0)
        gap[3, 12:16] = -1
        self.assertEqual(balance.sensitivity(gap, weights)[:3], (0, 1, 39))
        with self.assertRaises(ValueError):
            balance.sensitivity(weights, weights * 0)

    def test_mixed_deployment_dependencies_and_restore(self):
        for mode in mixed.MODES:
            tasks = list(mixed.jobs(mode))
            self.assertEqual(len(tasks), 4)
            for idx, k in enumerate(mixed.ORDER):
                self.assertIn(x.DONE, tasks[idx].requires)
                self.assertEqual(tasks[idx].marker, mixed.marker(k, mode))
                if idx:
                    self.assertIn(tasks[idx - 1].marker, tasks[idx].requires)
                if mode == mixed.THINK:
                    self.assertIn(
                        mixed.marker(mixed.RESET, mixed.TOOLS), tasks[idx].requires
                    )
        self.assertEqual(mixed.model(mixed.RESET), x.b.path(x.b.BASE))
        with self.assertRaises(ValueError):
            mixed.marker(x.b.BASE, mixed.THINK)

    def test_use_same_normalizer_for_both_criteria(self):
        import numpy as np

        rng = np.random.default_rng(12)
        wide = rng.normal(size=(512, 2, 3072))
        # Preserve the original output state by compensating a changed input.
        repair = wide.copy()
        repair[:, 0] += wide[:, 1] - wide[:, 0]
        np.testing.assert_allclose(x.scores(wide, repair), [0, 0, 1, 1])
        # Preserve just the original branch, so the input error passes through.
        repair[:, 1] += wide[:, 1] - wide[:, 0]
        np.testing.assert_allclose(x.scores(wide, repair), [1, 1, 0, 0], atol=1e-12)
        with self.assertRaises(ValueError):
            x.scores(wide[:256], repair[:256])

    def test_choose_and_rotate(self):
        rows = [{k: [1, 1, 1, 1] for k in x.i.SMALL} for j in range(26)]
        rows[1]["pair"][0] = 0
        rows[2]["shift"][3] = 0
        result = x.choose(rows)
        self.assertEqual(result[x.CORRECT][1], "pair")
        self.assertEqual(result[x.BRANCH][2], "shift")
        self.assertEqual(result[x.ROTATE][14], "pair")
        for arm in result:
            self.assertEqual(result[arm].count(x.b.BASE), 25)
        with self.assertRaises(ValueError):
            x.choose(rows[1:])

    def test_restore_and_check_all_bytes(self):
        with TemporaryDirectory() as folder:
            files = {k: Path(folder) / k for k in x.i.SMALL}
            for n, z in enumerate(files.values()):
                z.write_bytes(bytes([10 + n]) * 53)
            base = files[x.b.BASE]
            table = [(10, 4, "blk.0.ffn_down.weight"), (31, 4, "blk.2.ffn_up.weight")]
            specs = SimpleNamespace(WIDTH=256, HIDDEN=2, PACKED=2)
            choices = ["pair", "local", "shift"] + ["local"] * 23
            dest = Path(folder) / "new"
            with (
                patch.object(x.b, "path", side_effect=files.get),
                patch.object(x.b, "f", specs),
                patch.object(x.b.p, "SIZE", 53),
            ):
                self.assertEqual(
                    x.export(dest, table, choices, checksum(base)), checksum(dest)
                )
                expected = bytearray(base.read_bytes())
                expected[10:14] = bytes([11]) * 4
                expected[31:35] = bytes([13]) * 4
                self.assertEqual(dest.read_bytes(), expected)
                with self.assertRaises(ValueError):
                    x.export(dest, table, choices, checksum(files["pair"]))
                with self.assertRaises(ValueError):
                    list(x.segments(table[::-1], choices))

    def test_held_rows_are_not_candidates(self):
        self.assertEqual(x.cal.ROWS, 512)
        jobs = list(x.cal.jobs())
        self.assertEqual({j.marker for j in jobs}, set(x.job().requires))
        for j in jobs[2:]:
            self.assertIn(x.cal.marker(x.b.BASE), j.requires)
        with patch.object(x.i, "STRIDE", 53), patch.object(x.i, "VECTOR", 1):
            x.cal.verify_input(bytes(53), bytes(53))
            for j in (0, 10, 50):
                row = bytearray(53)
                row[j] = 1
                with self.assertRaises(ValueError):
                    x.cal.verify_input(row, bytes(53))
