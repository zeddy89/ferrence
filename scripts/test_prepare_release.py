"""Exercise the release CLI on temporary Cargo projects."""

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.script = self.root / "scripts" / "prepare_release.py"
        self.script.parent.mkdir()
        shutil.copyfile(Path(__file__).with_name(self.script.name), self.script)
        self.paths = []
        for project in (self.root, self.root / "tp2"):
            project.mkdir(exist_ok=True)
            manifest = project / "Cargo.toml"
            lock = project / "Cargo.lock"
            self.paths.extend((manifest, lock))
            manifest.write_bytes(b'[package]\nname = "ferrence"\nversion = "0.2.9" # keep\n'
                                 b'[dependencies.other]\nversion = "0.2.9"\n')
            lock.write_bytes(b'version = 4\r\n[[package]]\r\nname = "other"\r\nversion = "0.2.9"\r\n'
                             b'[[package]]\r\nname = "ferrence"\r\nversion = "0.2.9"\r\n')

    def contents(self):
        return [path.read_bytes() for path in self.paths]

    def invoke(self, *args, failure=None):
        before = self.contents()
        run = subprocess.run([sys.executable, self.script, *args], cwd=self.root,
                             capture_output=True, text=True)
        if failure:
            self.assertNotEqual(run.returncode, 0)
            self.assertIn(failure, run.stderr)
            self.assertNotIn("Traceback", run.stderr)
        else:
            self.assertEqual(run.returncode, 0, run.stderr)
        if failure or "--check" in args:
            self.assertEqual(before, self.contents())

    def test_update_only_ferrence_and_check(self):
        expected = []
        for text in self.contents():
            start = text.index(b"0.2.9", text.index(b"ferrence"))
            expected.append(text[:start] + b"0.2.10" + text[start + 5:])
        self.invoke("--check", "0.2.10", failure="found 0.2.9")
        self.invoke("0.2.10")
        self.invoke("0.2.10", "--check")
        self.invoke("0.2.10")
        self.assertEqual(expected, self.contents())

    def test_invalid_or_older_version(self):
        for value in ("0.2", "0.02.1", "v0.3.0", "0.3.0-rc1", "1.2.3.4"):
            with self.subTest(value=value):
                self.invoke(value, failure="Expected a release version")
        self.invoke("0.2.8", failure="downgrade")

    def test_disagreement_in_either_project(self):
        for path in self.paths:
            with self.subTest(path=path):
                original = path.read_bytes()
                path.write_bytes(original.replace(b"0.2.9", b"0.2.8"))
                self.invoke("0.3.0", failure="disagree")
                self.invoke("0.2.9", "--check", failure="disagree")
                path.write_bytes(original)

    def test_missing_or_duplicate_package(self):
        lock = self.paths[-1]
        original = lock.read_bytes()
        lock.write_bytes(original.replace(b"ferrence", b"another"))
        self.invoke("0.3.0", failure="Expected one ferrence package")
        lock.write_bytes(original + original)
        self.invoke("0.3.0", failure="Expected one ferrence package")


if __name__ == "__main__":
    unittest.main()
