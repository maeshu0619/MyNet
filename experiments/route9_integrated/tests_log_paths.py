import os
from datetime import datetime, timezone
from pathlib import Path
import tempfile
import unittest

from .log_paths import new_run, publish_logs


class Tests(unittest.TestCase):
    def test_dated_alias_preserves_old_run_and_tracks_log_replacement(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            run = base / "old"
            (run / "steps").mkdir(parents=True)
            (run / "monitor").mkdir()
            initial = run / "steps/000000.pth"
            initial.write_bytes(b"initial checkpoint")
            timestamp = datetime(
                2026, 12, 12, 16, 4, 42, tzinfo=timezone.utc
            ).timestamp()
            os.utime(initial, (timestamp, timestamp))
            log = run / "monitor/console.log"
            log.write_text("first")
            folder, link = publish_logs(run, base / "logs")
            self.assertEqual(link.name, "010442_route9_integrated.txt")
            self.assertEqual(
                link.parent, base / "logs/20261213/MyNetwork_train/SparsePCGC"
            )
            self.assertEqual(folder.resolve(), run)
            self.assertEqual(link.read_text(), "first")
            pending = log.with_suffix(".tmp")
            pending.write_text("next")
            pending.replace(log)
            self.assertEqual(link.read_text(), "next")
            self.assertEqual(publish_logs(run, base / "logs"), (folder, link))
            self.assertEqual(initial.read_bytes(), b"initial checkpoint")

    def test_default_is_saved_under_date_and_preserves_conflicting_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            log_root = Path(tmp)
            run = new_run(log_root)
            (run / "monitor").mkdir()
            (run / "monitor/console.log").write_text("step")
            self.assertEqual(run.parent.name, "SparsePCGC")
            self.assertEqual(run.parent.parent.name, "MyNetwork_train")
            conflict = run.with_suffix(".txt")
            conflict.write_text("old")
            folder, link = publish_logs(run, log_root, remember_start=True)
            self.assertTrue(run.is_dir() and not run.is_symlink())
            self.assertEqual(folder.resolve(), run)
            self.assertEqual(link.read_text(), "step")
            self.assertEqual(conflict.read_text(), "old")
            self.assertEqual(publish_logs(run, log_root), (folder, link))
