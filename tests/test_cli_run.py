import json
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import unittest

from learning_lab.__main__ import fingerprint_files, portable_path, working_tree_state


REPO_ROOT = Path(__file__).resolve().parents[1]


class RunCommandTest(unittest.TestCase):
    def test_source_dirty_excludes_only_generated_outputs(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            repo_root = Path(temporary_directory)
            subprocess.run(
                ["git", "init", "-q"], cwd=repo_root, check=True, capture_output=True
            )
            generated = repo_root / "experiments" / "runs" / "demo" / "summary.json"
            generated.parent.mkdir(parents=True)
            generated.write_text("{}\n", encoding="utf-8")

            generated_state = working_tree_state(repo_root)

            self.assertTrue(generated_state["dirty"])
            self.assertFalse(generated_state["source_dirty"])

            (repo_root / "model_change.py").write_text("changed = True\n", encoding="utf-8")
            self.assertTrue(working_tree_state(repo_root)["source_dirty"])

    def test_data_fingerprints_record_size_and_sha256(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            data_directory = Path(temporary_directory)
            for filename in ("train.bin", "val.bin", "meta.pkl"):
                (data_directory / filename).write_bytes(f"fixture-{filename}".encode())

            fingerprints = fingerprint_files(data_directory)

            self.assertEqual(
                set(fingerprints), {"meta.pkl", "train.bin", "val.bin"}
            )
            for fingerprint in fingerprints.values():
                self.assertGreater(fingerprint["size_bytes"], 0)
                self.assertEqual(len(fingerprint["sha256"]), 64)

    def test_portable_path_does_not_follow_virtualenv_symlink(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            repo_root = Path(temporary_directory)
            virtualenv_python = repo_root / ".venv" / "bin" / "python"
            virtualenv_python.parent.mkdir(parents=True)
            virtualenv_python.symlink_to(sys.executable)

            self.assertEqual(
                portable_path(virtualenv_python, repo_root), ".venv/bin/python"
            )

    def test_repo_paths_in_manifest_are_portable(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            runs_directory = Path(temporary_directory) / "runs"
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "learning_lab",
                    "run",
                    "--name",
                    "portable-run",
                    "--config",
                    "tests/fixtures/fake_config.py",
                    "--trainer",
                    "tests/fixtures/fake_train.py",
                    "--runs-dir",
                    str(runs_directory),
                    "--no-prepare",
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            manifest = json.loads(
                (runs_directory / "portable-run" / "manifest.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(
                manifest["config_source"], "tests/fixtures/fake_config.py"
            )
            self.assertEqual(manifest["trainer"], "tests/fixtures/fake_train.py")
            self.assertNotIn(str(REPO_ROOT), manifest["command"])
            self.assertNotIn(str(REPO_ROOT), manifest["python"])
            stdout_log = (
                runs_directory / "portable-run" / "stdout.log"
            ).read_text(encoding="utf-8")
            self.assertNotIn(str(REPO_ROOT), stdout_log)
            self.assertIn("tests/fixtures/fake_train.py", stdout_log)

    def test_successful_run_preserves_command_log_metrics_and_summary(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            workspace = Path(temporary_directory)
            trainer = workspace / "fake_train.py"
            trainer.write_text(
                textwrap.dedent(
                    """
                    print("step 0: train loss 4.0000, val loss 4.1000")
                    print("iter 0: loss 4.0000, time 12.50ms, mfu -100.00%")
                    print("step 10: train loss 3.0000, val loss 3.1000")
                    print("iter 10: loss 3.0000, time 10.00ms, mfu 1.25%")
                    """
                ).strip()
                + "\n",
                encoding="utf-8",
            )
            config = workspace / "experiment.py"
            config.write_text("block_size = 64\nmax_iters = 10\n", encoding="utf-8")
            runs_directory = workspace / "runs"

            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "learning_lab",
                    "run",
                    "--name",
                    "baseline",
                    "--config",
                    str(config),
                    "--trainer",
                    str(trainer),
                    "--runs-dir",
                    str(runs_directory),
                    "--no-prepare",
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            run_directory = runs_directory / "baseline"
            self.assertEqual(
                (run_directory / "config.py").read_text(encoding="utf-8"),
                config.read_text(encoding="utf-8"),
            )
            self.assertIn(
                "step 10: train loss 3.0000, val loss 3.1000",
                (run_directory / "stdout.log").read_text(encoding="utf-8"),
            )

            manifest = json.loads(
                (run_directory / "manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(manifest["name"], "baseline")
            self.assertEqual(manifest["exit_code"], 0)
            self.assertIn("fake_train.py", manifest["command"])
            self.assertIn("python", manifest["python"].lower())
            self.assertEqual(
                set(manifest["package_versions"]), {"numpy", "requests", "torch"}
            )
            self.assertIsInstance(manifest["git_dirty"], bool)
            self.assertIsInstance(manifest["source_git_dirty"], bool)
            self.assertIsInstance(manifest["data_files"], dict)

            metrics = [
                json.loads(line)
                for line in (run_directory / "metrics.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            self.assertEqual([event["type"] for event in metrics], ["eval", "iteration", "eval", "iteration"])

            summary = json.loads(
                (run_directory / "summary.json").read_text(encoding="utf-8")
            )
            self.assertEqual(summary["status"], "completed")
            self.assertEqual(summary["final_val_loss"], 3.1)
            self.assertEqual(summary["best_val_loss"], 3.1)
            self.assertEqual(summary["mean_iteration_ms"], 11.25)
            self.assertEqual(summary["median_iteration_ms"], 11.25)

    def test_run_prepares_data_and_preserves_prepare_log(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            workspace = Path(temporary_directory)
            prepare_script = workspace / "prepare.py"
            prepare_script.write_text(
                'print("prepared 42 learning tokens")\n', encoding="utf-8"
            )
            trainer = workspace / "fake_train.py"
            trainer.write_text(
                'print("step 0: train loss 4.0000, val loss 4.1000")\n',
                encoding="utf-8",
            )
            config = workspace / "experiment.py"
            config.write_text("block_size = 64\n", encoding="utf-8")
            runs_directory = workspace / "runs"

            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "learning_lab",
                    "run",
                    "--name",
                    "prepared-run",
                    "--config",
                    str(config),
                    "--trainer",
                    str(trainer),
                    "--runs-dir",
                    str(runs_directory),
                    "--prepare-script",
                    str(prepare_script),
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            run_directory = runs_directory / "prepared-run"
            self.assertEqual(
                (run_directory / "prepare.log").read_text(encoding="utf-8"),
                "prepared 42 learning tokens\n",
            )
            manifest = json.loads(
                (run_directory / "manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(manifest["prepare_exit_code"], 0)
            self.assertIn("prepare.py", manifest["prepare_command"])

    def test_missing_prepare_script_does_not_create_a_running_run(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            workspace = Path(temporary_directory)
            runs_directory = workspace / "runs"
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "learning_lab",
                    "run",
                    "--name",
                    "missing-prepare",
                    "--config",
                    "tests/fixtures/fake_config.py",
                    "--trainer",
                    "tests/fixtures/fake_train.py",
                    "--runs-dir",
                    str(runs_directory),
                    "--prepare-script",
                    str(workspace / "missing.py"),
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
            )

            self.assertEqual(result.returncode, 2)
            self.assertFalse((runs_directory / "missing-prepare").exists())

    def test_failed_trainer_preserves_failure_evidence(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            workspace = Path(temporary_directory)
            trainer = workspace / "failed_train.py"
            trainer.write_text(
                'print("intentional failure")\nraise SystemExit(7)\n', encoding="utf-8"
            )
            config = workspace / "config.py"
            config.write_text("block_size = 64\n", encoding="utf-8")
            runs_directory = workspace / "runs"

            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "learning_lab",
                    "run",
                    "--name",
                    "failed-run",
                    "--config",
                    str(config),
                    "--trainer",
                    str(trainer),
                    "--runs-dir",
                    str(runs_directory),
                    "--no-prepare",
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
            )

            self.assertEqual(result.returncode, 7)
            run_directory = runs_directory / "failed-run"
            self.assertIn(
                "intentional failure",
                (run_directory / "stdout.log").read_text(encoding="utf-8"),
            )
            self.assertEqual(
                json.loads(
                    (run_directory / "manifest.json").read_text(encoding="utf-8")
                )["status"],
                "failed",
            )
            self.assertEqual(
                json.loads(
                    (run_directory / "summary.json").read_text(encoding="utf-8")
                )["exit_code"],
                7,
            )


if __name__ == "__main__":
    unittest.main()
