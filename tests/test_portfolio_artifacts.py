import json
from pathlib import Path
import unittest


REPO_ROOT = Path(__file__).resolve().parents[1]


class PortfolioArtifactTest(unittest.TestCase):
    def test_portfolio_entry_points_and_evidence_are_present(self):
        required_paths = [
            "docs/course/index.html",
            "docs/course/README.md",
            "docs/dashboard/index.html",
            "docs/experiment-report.md",
            "docs/interview-story.md",
            "docs/learning-journal.md",
            "docs/guide/nanogpt_model_line_by_line.md",
            "experiments/comparison.json",
            "experiments/runs/verified-baseline/summary.json",
            "experiments/runs/verified-context-128/summary.json",
        ]
        for relative_path in required_paths:
            self.assertTrue((REPO_ROOT / relative_path).is_file(), relative_path)

        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertTrue(readme.startswith("# nanoGPT Learning Lab"))
        self.assertIn("What I changed", readme)
        self.assertIn("docs/dashboard/index.html", readme)
        self.assertIn("docs/course/index.html", readme)
        self.assertIn("karpathy/nanoGPT", readme)

        provenance = (REPO_ROOT / "docs/course/README.md").read_text(
            encoding="utf-8"
        )
        self.assertIn("AI-assisted", provenance)
        self.assertIn("not a line-for-line mirror", provenance)
        course = (REPO_ROOT / "docs/course/index.html").read_text(encoding="utf-8")
        self.assertIn("AI-assisted MiniGPT intuition material", course)
        self.assertIn("../guide/README.md", course)

        comparison = json.loads(
            (REPO_ROOT / "experiments/comparison.json").read_text(encoding="utf-8")
        )
        report = (REPO_ROOT / "docs/experiment-report.md").read_text(
            encoding="utf-8"
        )
        self.assertIn(
            f"{comparison['observed_differences']['final_val_loss']:+.4f}", report
        )
        self.assertIn(
            f"{comparison['observed_differences']['median_iteration_ms']:+.3f} ms",
            report,
        )


if __name__ == "__main__":
    unittest.main()
