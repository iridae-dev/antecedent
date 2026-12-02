"""Bash option forwarding with stubbed commands; no measurement is run."""
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1].joinpath("assurance", "measurement.sh")


class CalibrationShellArrays(unittest.TestCase):
    def test_option_forwarding_and_owed_selection_under_nounset(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, content in {"git": "#!/bin/sh\nexit 0\n", "python3": "#!/bin/sh\nprintf 'ARG<%s>\\n' \"$@\"\n"}.items():
                path = root / name
                path.write_text(content, encoding="utf-8")
                path.chmod(0o755)
            env = dict(os.environ, PATH=str(root) + os.pathsep + os.environ.get("PATH", ""))

            def dry_run(*args):
                return subprocess.run(["/bin/bash", str(SCRIPT), "--dry-run", "--jobs", "1", *args], env=env, capture_output=True, text=True, check=False)

            for args, expected in [([], []), (["--group", "two words", "--replicates", "17"], ["ARG<--group>", "ARG<two words>", "ARG<--replicates>", "ARG<17>"])]:
                with self.subTest(case="forwarding", args=args):
                    result = dry_run(*args)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    for token in expected:
                        self.assertIn(token, result.stdout)

            with self.subTest(case="owed forwards the owed selection and nothing else"):
                owed = dry_run("--owed")
                plain = dry_run()
                self.assertEqual(owed.returncode, 0, owed.stderr)
                self.assertIn("ARG<plan>", owed.stdout)
                self.assertIn("ARG<--owed>", owed.stdout)
                self.assertNotIn("ARG<--all>", owed.stdout)
                self.assertNotIn("ARG<--owed>", plain.stdout)

            for other in ("--all", "--missing-only"):
                with self.subTest(case="owed refuses to combine", other=other):
                    result = subprocess.run(["/bin/bash", str(SCRIPT), "--owed", other, "--dry-run"], capture_output=True, text=True, check=False)
                    self.assertNotEqual(result.returncode, 0)


if __name__ == "__main__":
    unittest.main()
