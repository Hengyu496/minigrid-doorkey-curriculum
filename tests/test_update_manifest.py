import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class StagedManifestTest(unittest.TestCase):
    def test_generation_and_check_use_staged_bytes(self):
        source = Path(__file__).resolve().parents[1] / "scripts"
        env = {k: v for k, v in os.environ.items() if not k.upper().startswith("GIT_")}

        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)
            scripts = repo / "scripts"
            scripts.mkdir()
            for name in ("update_manifest.py", "project_paths.py"):
                shutil.copyfile(source / name, scripts / name)

            def run(*args, check=True):
                return subprocess.run(args, cwd=repo, env=env, capture_output=True, check=check)

            manifest = repo / "artifacts" / "SHA256SUMS.txt"
            manifest.parent.mkdir()
            manifest.write_bytes(b"previous manifest\n")
            data = repo / "sample.txt"
            staged = b"first edit\n"
            data.write_bytes(staged)
            run("git", "init", "--quiet")
            run("git", "add", "sample.txt", "artifacts/SHA256SUMS.txt")
            data.write_bytes(staged + b"second, unstaged edit\n")

            command = (sys.executable, scripts / "update_manifest.py")
            run(*command)
            expected = hashlib.sha256(staged).hexdigest() + "  sample.txt\n"
            self.assertEqual(manifest.read_bytes(), expected.encode("ascii"))

            self.assertNotEqual(run(*command, "--check", check=False).returncode, 0)
            run("git", "add", "artifacts/SHA256SUMS.txt")
            run(*command, "--check")


if __name__ == "__main__":
    unittest.main()
