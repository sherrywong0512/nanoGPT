import argparse
import ast
from datetime import datetime, timezone
import hashlib
import html
from importlib import metadata
import json
from pathlib import Path
import platform
import re
import shlex
import shutil
import statistics
import subprocess
import sys


EVAL_PATTERN = re.compile(
    r"^step (?P<step>\d+): train loss (?P<train>\d+\.\d+), val loss (?P<val>\d+\.\d+)$"
)
ITERATION_PATTERN = re.compile(
    r"^iter (?P<step>\d+): loss (?P<loss>\d+\.\d+), "
    r"time (?P<time>\d+\.\d+)ms, mfu (?P<mfu>-?\d+\.\d+)%$"
)
RUN_NAME_PATTERN = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
REQUIRED_RUN_FILES = {
    "config.py",
    "manifest.json",
    "metrics.jsonl",
    "stdout.log",
    "summary.json",
}
DATA_FILENAMES = ("train.bin", "val.bin", "meta.pkl")


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def portable_path(path, repo_root):
    resolved = Path(path).absolute()
    try:
        return str(resolved.relative_to(repo_root))
    except ValueError:
        return str(resolved)


def portable_output(value, repo_root):
    root = str(repo_root)
    return value.replace(f"{root}/", "").replace(root, ".")


def parse_metric(line):
    match = EVAL_PATTERN.match(line)
    if match:
        return {
            "type": "eval",
            "step": int(match.group("step")),
            "train_loss": float(match.group("train")),
            "val_loss": float(match.group("val")),
        }

    match = ITERATION_PATTERN.match(line)
    if match:
        return {
            "type": "iteration",
            "step": int(match.group("step")),
            "loss": float(match.group("loss")),
            "time_ms": float(match.group("time")),
            "mfu_percent": float(match.group("mfu")),
        }
    return None


def current_commit(repo_root):
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo_root,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def working_tree_state(repo_root):
    result = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=all"],
        cwd=repo_root,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return {"dirty": None, "source_dirty": None}
    entries = [line for line in result.stdout.splitlines() if line]
    generated_prefixes = (
        "docs/dashboard/",
        "experiments/comparison.json",
        "experiments/runs/",
    )
    source_entries = [
        line for line in entries if not line[3:].startswith(generated_prefixes)
    ]
    return {"dirty": bool(entries), "source_dirty": bool(source_entries)}


def fingerprint_files(directory):
    fingerprints = {}
    for filename in DATA_FILENAMES:
        path = directory / filename
        if not path.is_file():
            continue
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
        fingerprints[filename] = {
            "size_bytes": path.stat().st_size,
            "sha256": digest.hexdigest(),
        }
    return fingerprints


def package_versions():
    versions = {}
    for package in ("torch", "numpy", "requests"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def build_summary(name, exit_code, metrics):
    evaluations = [event for event in metrics if event["type"] == "eval"]
    iterations = [event for event in metrics if event["type"] == "iteration"]
    iteration_times = [event["time_ms"] for event in iterations]
    return {
        "name": name,
        "status": "completed" if exit_code == 0 else "failed",
        "exit_code": exit_code,
        "final_step": evaluations[-1]["step"] if evaluations else None,
        "final_train_loss": evaluations[-1]["train_loss"] if evaluations else None,
        "final_val_loss": evaluations[-1]["val_loss"] if evaluations else None,
        "best_val_loss": min(
            (event["val_loss"] for event in evaluations), default=None
        ),
        "mean_iteration_ms": (
            round(sum(iteration_times) / len(iteration_times), 6)
            if iteration_times
            else None
        ),
        "median_iteration_ms": (
            round(statistics.median(iteration_times), 6)
            if iteration_times
            else None
        ),
        "metric_events": len(metrics),
    }


def run_experiment(args):
    if not RUN_NAME_PATTERN.fullmatch(args.name):
        raise ValueError(
            "run name must contain lowercase letters or numbers separated by single hyphens"
        )

    repo_root = Path.cwd().resolve()
    config = Path(args.config).expanduser().resolve()
    trainer = Path(args.trainer).expanduser().resolve()
    runs_directory = Path(args.runs_dir).expanduser().resolve()
    data_directory = repo_root / "data" / "shakespeare_char"
    if not config.is_file():
        raise ValueError(f"config file does not exist: {config}")
    if not trainer.is_file():
        raise ValueError(f"trainer file does not exist: {trainer}")

    data_ready = all((data_directory / filename).is_file() for filename in DATA_FILENAMES)
    should_prepare = not args.no_prepare and (
        args.prepare_script is not None or not data_ready
    )
    prepare_script = None
    if should_prepare:
        prepare_script = Path(
            args.prepare_script or data_directory / "prepare.py"
        ).expanduser().resolve()
        if not prepare_script.is_file():
            raise ValueError(f"prepare script does not exist: {prepare_script}")

    run_directory = runs_directory / args.name
    if run_directory.exists():
        raise ValueError(f"run already exists and will not be overwritten: {run_directory}")

    git_commit = current_commit(repo_root)
    git_state = working_tree_state(repo_root)
    run_directory.mkdir(parents=True)
    checkpoint_directory = run_directory / "checkpoint"
    shutil.copyfile(config, run_directory / "config.py")

    command = [
        portable_path(sys.executable, repo_root),
        portable_path(trainer, repo_root),
        portable_path(config, repo_root),
        f"--out_dir={portable_path(checkpoint_directory, repo_root)}",
    ]
    started_at = utc_now()
    manifest = {
        "name": args.name,
        "status": "running",
        "command": shlex.join(command),
        "config_source": portable_path(config, repo_root),
        "trainer": portable_path(trainer, repo_root),
        "git_commit": git_commit,
        "git_dirty": git_state["dirty"],
        "source_git_dirty": git_state["source_dirty"],
        "python": f"Python {platform.python_version()}",
        "package_versions": package_versions(),
        "platform": platform.platform(),
        "started_at": started_at,
        "finished_at": None,
        "exit_code": None,
        "prepare_command": None,
        "prepare_exit_code": None,
        "data_files": {},
    }
    write_json(run_directory / "manifest.json", manifest)

    if should_prepare:
        prepare_command = [
            portable_path(sys.executable, repo_root),
            portable_path(prepare_script, repo_root),
        ]
        prepare_result = subprocess.run(
            prepare_command,
            cwd=repo_root,
            capture_output=True,
            text=True,
        )
        prepare_output = prepare_result.stdout + prepare_result.stderr
        sys.stdout.write(prepare_output)
        (run_directory / "prepare.log").write_text(
            portable_output(prepare_output, repo_root), encoding="utf-8"
        )
        manifest.update(
            prepare_command=shlex.join(prepare_command),
            prepare_exit_code=prepare_result.returncode,
        )
        write_json(run_directory / "manifest.json", manifest)
        if prepare_result.returncode != 0:
            (run_directory / "stdout.log").write_text("", encoding="utf-8")
            (run_directory / "metrics.jsonl").write_text("", encoding="utf-8")
            summary = build_summary(args.name, prepare_result.returncode, [])
            write_json(run_directory / "summary.json", summary)
            manifest.update(
                status="failed",
                finished_at=utc_now(),
                exit_code=prepare_result.returncode,
            )
            write_json(run_directory / "manifest.json", manifest)
            return prepare_result.returncode

    manifest["data_files"] = fingerprint_files(data_directory)
    write_json(run_directory / "manifest.json", manifest)

    metrics = []
    with (run_directory / "stdout.log").open("w", encoding="utf-8") as log_file:
        process = subprocess.Popen(
            command,
            cwd=repo_root,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        for line in process.stdout:
            sys.stdout.write(line)
            log_file.write(portable_output(line, repo_root))
            event = parse_metric(line.rstrip("\n"))
            if event is not None:
                metrics.append(event)
        exit_code = process.wait()

    (run_directory / "metrics.jsonl").write_text(
        "".join(json.dumps(event, ensure_ascii=False) + "\n" for event in metrics),
        encoding="utf-8",
    )
    summary = build_summary(args.name, exit_code, metrics)
    write_json(run_directory / "summary.json", summary)

    manifest.update(
        status=summary["status"], finished_at=utc_now(), exit_code=exit_code
    )
    write_json(run_directory / "manifest.json", manifest)
    return exit_code


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_config_assignments(path):
    assignments = {}
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if not isinstance(target, ast.Name):
            continue
        try:
            assignments[target.id] = ast.literal_eval(node.value)
        except (ValueError, TypeError):
            continue
    return assignments


def load_complete_run(path):
    run_directory = Path(path).expanduser().resolve()
    missing = sorted(
        filename
        for filename in REQUIRED_RUN_FILES
        if not (run_directory / filename).is_file()
    )
    if missing:
        raise ValueError(
            f"incomplete run {run_directory}; missing: {', '.join(missing)}"
        )
    manifest = load_json(run_directory / "manifest.json")
    summary = load_json(run_directory / "summary.json")
    if manifest.get("status") != "completed" or summary.get("status") != "completed":
        raise ValueError(f"run is not completed: {run_directory}")
    if (
        manifest.get("exit_code") != 0
        or summary.get("exit_code") != 0
        or manifest.get("name") != summary.get("name")
    ):
        raise ValueError(f"manifest and summary disagree: {run_directory}")
    metrics = [
        json.loads(line)
        for line in (run_directory / "metrics.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    expected_summary = build_summary(summary["name"], 0, metrics)
    if summary != expected_summary:
        raise ValueError(f"summary does not match metrics: {run_directory}")
    return {
        "directory": run_directory,
        "summary": summary,
        "config": load_config_assignments(run_directory / "config.py"),
        "metrics": metrics,
    }


def numeric_difference(value_a, value_b):
    if not isinstance(value_a, (int, float)) or not isinstance(
        value_b, (int, float)
    ):
        return None
    return round(value_b - value_a, 6)


def compare_runs(args):
    run_a = load_complete_run(args.run_a)
    run_b = load_complete_run(args.run_b)
    name_a = run_a["summary"]["name"]
    name_b = run_b["summary"]["name"]
    config_differences = {}
    for key in sorted(set(run_a["config"]) | set(run_b["config"])):
        value_a = run_a["config"].get(key)
        value_b = run_b["config"].get(key)
        if value_a != value_b:
            config_differences[key] = {name_a: value_a, name_b: value_b}

    observed_differences = {
        key: numeric_difference(run_a["summary"].get(key), run_b["summary"].get(key))
        for key in (
            "final_val_loss",
            "mean_iteration_ms",
            "median_iteration_ms",
        )
    }
    comparison = {
        "run_a": run_a["summary"],
        "run_b": run_b["summary"],
        "config_differences": config_differences,
        "observed_differences": observed_differences,
        "interpretation": (
            "Observed differences describe run_b minus run_a. "
            "They do not establish a universal winner."
        ),
    }
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, comparison)
    print(f"wrote comparison to {output}")
    return 0


def format_metric(value, digits=4):
    return "n/a" if value is None else f"{value:.{digits}f}"


def build_dashboard(args):
    runs_directory = Path(args.runs_directory).expanduser().resolve()
    if not runs_directory.is_dir():
        raise ValueError(f"runs directory does not exist: {runs_directory}")

    runs = []
    excluded_runs = []
    for candidate in sorted(runs_directory.iterdir()):
        if not candidate.is_dir():
            continue
        try:
            run = load_complete_run(candidate)
        except ValueError:
            excluded_runs.append(candidate.name)
            continue
        runs.append(run)
    if not runs:
        raise ValueError(f"no complete runs found in: {runs_directory}")

    cards = []
    serializable_runs = []
    for run in runs:
        summary = run["summary"]
        config = run["config"]
        name = html.escape(summary["name"])
        cards.append(
            f"""
            <article class="run-card">
              <p class="eyebrow">verified run</p>
              <h2>{name}</h2>
              <dl>
                <div><dt>Final validation loss</dt><dd>{format_metric(summary.get('final_val_loss'))}</dd></div>
                <div><dt>Typical iteration (median)</dt><dd>{format_metric(summary.get('median_iteration_ms'), 2)} ms</dd></div>
                <div><dt>Mean iteration</dt><dd>{format_metric(summary.get('mean_iteration_ms'), 2)} ms</dd></div>
                <div><dt>Block size</dt><dd>{html.escape(str(config.get('block_size', 'n/a')))}</dd></div>
              </dl>
            </article>
            """.strip()
        )
        serializable_runs.append(
            {"summary": summary, "config": config, "metrics": run["metrics"]}
        )

    embedded_data = json.dumps(serializable_runs, indent=2, ensure_ascii=False).replace(
        "</", "<\\/"
    )
    excluded_note = ""
    if excluded_runs:
        excluded_names = ", ".join(html.escape(name) for name in excluded_runs)
        excluded_note = f" Excluded non-complete runs: {excluded_names}."

    document = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>nanoGPT Learning Lab</title>
  <style>
    :root {{ color-scheme: light; --ink: #18212f; --muted: #667085; --paper: #f5f1e8; --card: #fffdf8; --accent: #d45732; }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; font: 16px/1.55 ui-sans-serif, system-ui, sans-serif; color: var(--ink); background: var(--paper); }}
    main {{ width: min(1080px, calc(100% - 32px)); margin: 0 auto; padding: 64px 0; }}
    header {{ max-width: 760px; margin-bottom: 36px; }}
    h1 {{ margin: 6px 0 12px; font: 700 clamp(2.4rem, 7vw, 5.5rem)/.95 ui-serif, Georgia, serif; letter-spacing: -.05em; }}
    .lede {{ font-size: 1.1rem; color: var(--muted); }}
    .eyebrow {{ margin: 0; color: var(--accent); font-size: .75rem; font-weight: 800; letter-spacing: .12em; text-transform: uppercase; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 18px; }}
    .run-card {{ padding: 24px; border: 1px solid #ddd5c5; border-radius: 18px; background: var(--card); box-shadow: 0 12px 36px rgb(24 33 47 / .07); }}
    h2 {{ margin: 4px 0 20px; font-size: 1.45rem; }}
    dl {{ margin: 0; }}
    dl div {{ display: flex; justify-content: space-between; gap: 16px; padding: 10px 0; border-top: 1px solid #ece6da; }}
    dt {{ color: var(--muted); }}
    dd {{ margin: 0; font-variant-numeric: tabular-nums; font-weight: 700; }}
    footer {{ margin-top: 30px; color: var(--muted); font-size: .9rem; }}
  </style>
</head>
<body>
  <main>
    <header>
      <p class="eyebrow">evidence before claims</p>
      <h1>nanoGPT Learning Lab</h1>
      <p class="lede">Small, reproducible experiments for understanding how training choices change observed model behavior and cost.</p>
    </header>
    <section class="grid" aria-label="Experiment runs">
      {''.join(cards)}
    </section>
    <footer>Generated only from complete run artifacts. No metric on this page is entered by hand.{excluded_note}</footer>
  </main>
  <script type="application/json" id="run-data">
{embedded_data}
  </script>
</body>
</html>
"""
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(document, encoding="utf-8")
    print(f"wrote dashboard with {len(runs)} runs to {output}")
    return 0


def build_parser():
    parser = argparse.ArgumentParser(
        prog="python -m learning_lab",
        description="Run and compare evidence-first nanoGPT learning experiments.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser(
        "run", help="Run a trainer and preserve its evidence as a named experiment."
    )
    run_parser.add_argument("--name", required=True)
    run_parser.add_argument("--config", required=True)
    run_parser.add_argument("--trainer", default="train.py")
    run_parser.add_argument("--runs-dir", default="experiments/runs")
    run_parser.add_argument(
        "--prepare-script",
        help="Use this data preparation script before training.",
    )
    run_parser.add_argument(
        "--no-prepare",
        action="store_true",
        help="Do not prepare the Shakespeare dataset before training.",
    )
    run_parser.set_defaults(handler=run_experiment)
    compare_parser = subparsers.add_parser(
        "compare", help="Compare two complete experiment run directories."
    )
    compare_parser.add_argument("run_a")
    compare_parser.add_argument("run_b")
    compare_parser.add_argument("--output", default="experiments/comparison.json")
    compare_parser.set_defaults(handler=compare_runs)
    dashboard_parser = subparsers.add_parser(
        "dashboard", help="Build a static dashboard from complete runs."
    )
    dashboard_parser.add_argument("runs_directory")
    dashboard_parser.add_argument("--output", default="docs/dashboard/index.html")
    dashboard_parser.set_defaults(handler=build_dashboard)
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    try:
        return args.handler(args)
    except (OSError, ValueError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
