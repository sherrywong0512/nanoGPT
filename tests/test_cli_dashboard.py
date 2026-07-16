import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


REPO_ROOT = Path(__file__).resolve().parents[1]


class DashboardCommandTest(unittest.TestCase):
    def test_dashboard_is_generated_from_complete_runs(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            workspace = Path(temporary_directory)
            runs_directory = workspace / "runs"
            self.create_run(runs_directory, "baseline", 64, 3.2, 10.0)
            self.create_run(runs_directory, "context-128", 128, 3.0, 14.0)
            output = workspace / "dashboard" / "index.html"

            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "learning_lab",
                    "dashboard",
                    str(runs_directory),
                    "--output",
                    str(output),
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            html = output.read_text(encoding="utf-8")
            self.assertIn("<title>nanoGPT Learning Lab</title>", html)
            self.assertIn("baseline", html)
            self.assertIn("context-128", html)
            self.assertIn("3.2000", html)
            self.assertIn("3.0000", html)
            self.assertIn("Generated only from complete run artifacts", html)
            self.assertIn('"block_size": 64', html)
            self.assertIn('"block_size": 128', html)

    def create_run(self, runs_directory, name, block_size, val_loss, iteration_ms):
        run_directory = runs_directory / name
        run_directory.mkdir(parents=True)
        (run_directory / "config.py").write_text(
            f"block_size = {block_size}\nmax_iters = 10\n", encoding="utf-8"
        )
        (run_directory / "manifest.json").write_text(
            json.dumps({"name": name, "status": "completed", "exit_code": 0}),
            encoding="utf-8",
        )
        (run_directory / "summary.json").write_text(
            json.dumps(
                {
                    "name": name,
                    "status": "completed",
                    "exit_code": 0,
                    "final_val_loss": val_loss,
                    "mean_iteration_ms": iteration_ms,
                    "median_iteration_ms": iteration_ms,
                }
            ),
            encoding="utf-8",
        )
        (run_directory / "metrics.jsonl").write_text(
            json.dumps(
                {
                    "type": "eval",
                    "step": 10,
                    "train_loss": val_loss - 0.1,
                    "val_loss": val_loss,
                }
            )
            + "\n",
            encoding="utf-8",
        )
        (run_directory / "stdout.log").write_text("verified fixture\n", encoding="utf-8")


if __name__ == "__main__":
    unittest.main()
