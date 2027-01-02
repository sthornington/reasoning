import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import teacher_cache as c


class CacheTests(unittest.TestCase):
    def test_teacher_only_reclaims_more_cached_pages(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i in range(3):
                with (root / f"large{i}.bin").open("wb") as out:
                    out.truncate(2**25)
            with (
                patch.object(c, "available", return_value=c.FLOOR),
                patch.object(os, "posix_fadvise") as drop,
            ):
                self.assertEqual(c.release(root, lambda: 21 * c.GIB), 0)
                readings = iter([21, 21, 50, 67])
                self.assertEqual(
                    c.prepare_teacher(root, lambda: next(readings) * c.GIB), 2
                )
                self.assertEqual(c.prepare_teacher(root, lambda: 60 * c.GIB), 0)
                self.assertEqual(drop.call_count, 2)
                self.assertTrue(all(p.stat().st_size == 2**25 for p in root.iterdir()))

    def test_release_clean_cache_before_free_pages_fall_to_eight_gib(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with (root / "probe.bin").open("wb") as out:
                out.truncate(2**25)
            with (
                patch.object(c, "available", return_value=c.FLOOR),
                patch.object(os, "posix_fadvise") as drop,
            ):
                self.assertEqual(c.release(root, lambda: 11 * c.GIB), 1)
                self.assertEqual(c.release(root, lambda: 15 * c.GIB), 0)
                drop.assert_called_once()
                self.assertEqual((root / "probe.bin").stat().st_size, 2**25)

    def test_only_large_regular_project_buffers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            f = root / "probe.bin"
            with f.open("wb") as out:
                out.truncate(2**26)
            (root / "alias.gguf").symlink_to(f)
            (root / "file.gguf").write_bytes(b"small")
            (root / "private.json").hardlink_to(f)
            with (
                patch.object(c, "available", return_value=c.FLOOR),
                patch.object(os, "posix_fadvise") as drop,
            ):
                self.assertEqual(c.release(root, lambda: 0), 1)
                self.assertEqual(
                    drop.call_args.args[1:], (0, 0, os.POSIX_FADV_DONTNEED)
                )
                self.assertEqual(c.release(root, lambda: c.START), 0)
                drop.assert_called_once()
                self.assertEqual(f.stat().st_size, 2**26)
                self.assertTrue((root / "alias.gguf").is_symlink())

    def test_respects_target_and_host_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i in range(2):
                with (root / f"{i}.gguf").open("wb") as out:
                    out.truncate(2**25)
            with (
                patch.object(c, "available", return_value=c.FLOOR - 1),
                patch.object(os, "posix_fadvise") as drop,
            ):
                self.assertEqual(c.release(root, lambda: 0), 0)
                drop.assert_not_called()
            readings = iter([0, 0, c.TARGET])
            with (
                patch.object(c, "available", return_value=c.FLOOR),
                patch.object(os, "posix_fadvise") as drop,
            ):
                self.assertEqual(c.release(root, lambda: next(readings)), 1)
                drop.assert_called_once()
