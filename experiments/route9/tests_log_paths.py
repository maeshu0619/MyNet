"""日付配置・既存run互換・参照の追従と衝突保護を確認する。"""
from datetime import datetime,timezone
from pathlib import Path
import tempfile
import unittest
from .log_paths import default_run_root,allowed_root,publish


class Tests(unittest.TestCase):
    def test_default_uses_jst_date_and_does_not_resume_a_collision(self):
        with tempfile.TemporaryDirectory() as td:
            logs=Path(td);when=datetime(2026,12,8,18,0,tzinfo=timezone.utc)
            root=default_run_root(logs,when)
            self.assertEqual(root,logs/'20261209/MyNetwork_train/SparsePCGC/030000_route9')
            root.mkdir(parents=True);sentinel=root/'old';sentinel.write_text('keep')
            self.assertEqual(default_run_root(logs,when).name,'030000_route9_01')
            self.assertEqual(sentinel.read_text(),'keep');self.assertTrue(allowed_root(root,logs))
            self.assertTrue(allowed_root('/data/maejima/log/independent_experiments/old'))
            # テスト用TMPDIR自体は従来の実験領域内なので、領域外の不正配置も確認する。
            self.assertFalse(allowed_root('/tmp/route9_unrelated',logs))
            self.assertTrue(allowed_root('/tmp/custom_logs/20261209/MyNetwork_train/SparsePCGC/run','/tmp/custom_logs'))

    def test_legacy_run_is_published_without_moving_and_links_follow_replacement(self):
        with tempfile.TemporaryDirectory() as td:
            parent=Path(td);root=parent/'old/route9_20261209_130303';monitor=root/'monitor';monitor.mkdir(parents=True)
            (monitor/'console.log').write_text('first')
            paths=publish(root,parent/'logs');link=Path(paths['console'])
            self.assertEqual(link.parent,parent/'logs/20261209/MyNetwork_train/SparsePCGC')
            self.assertEqual(link.read_text(),'first');self.assertEqual(Path(paths['dated_run']).resolve(),root)
            pending=monitor/'replacement';pending.write_text('second');pending.replace(monitor/'console.log')
            self.assertEqual(link.read_text(),'second');self.assertEqual(publish(root,parent/'logs'),paths)
            self.assertTrue(root.is_dir())

    def test_existing_dated_files_are_never_overwritten(self):
        with tempfile.TemporaryDirectory() as td:
            base=Path(td);root=base/'old/route9_20261209_130303';root.mkdir(parents=True)
            parent=base/'logs/20261209/MyNetwork_train/SparsePCGC';parent.mkdir(parents=True)
            old=parent/'130303_route9.txt';old.write_text('original')
            paths=publish(root,base/'logs')
            self.assertEqual(Path(paths['console']).name,'130303_route9_01.txt')
            self.assertEqual(old.read_text(),'original')

    def test_new_dated_run_is_the_real_output_directory(self):
        with tempfile.TemporaryDirectory() as td:
            logs=Path(td);root=default_run_root(logs);root.mkdir(parents=True)
            paths=publish(root,logs)
            self.assertEqual(Path(paths['dated_run']),root);self.assertFalse(root.is_symlink())
            self.assertTrue(Path(paths['episode_plot']).is_symlink())


if __name__=='__main__':unittest.main()
