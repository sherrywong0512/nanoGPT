import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


REPO_ROOT = Path(__file__).resolve().parents[1]


class CompareCommandTest(unittest.TestCase):
    def test_compare_reports_config_and_observed_metric_differences(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            workspace = Path(temporary_directory)
            baseline = self.create_run(
                workspace,
                "baseline",
                block_size=64,
                val_loss=3.2,
                iteration_ms=10.0,
            )
            context = self.create_run(
                workspace,
                "context-128",
                block_size=128,
                val_loss=3.0,
                iteration_ms=14.0,
            )
            output = workspace / "comparison.json"

            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "learning_lab",
                    "compare",
                    str(baseline),
                    str(context),
                    "--output",
                    str(output),
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            comparison = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(comparison["run_a"]["name"], "baseline")
            self.assertEqual(comparison["run_b"]["name"], "context-128")
            self.assertEqual(
                comparison["config_differences"],
                {"block_size": {"baseline": 64, "context-128": 128}},
            )
            self.assertAlmostEqual(comparison["observed_differences"]["final_val_loss"], -0.2)
            self.assertAlmostEqual(comparison["observed_differences"]["mean_iteration_ms"], 4.0)
            self.assertAlmostEqual(comparison["observed_differences"]["median_iteration_ms"], 4.0)
            self.assertNotIn("winner", comparison)

    def create_run(self, workspace, name, block_size, val_loss, iteration_ms):
        run_directory = workspace / name
        run_directory.mkdir()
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
        (run_directory / "metrics.jsonl").write_text("", encoding="utf-8")
        (run_directory / "stdout.log").write_text("", encoding="utf-8")
        return run_directory


if __name__ == "__main__":
    unittest.main()
