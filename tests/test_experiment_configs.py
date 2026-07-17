import ast
from pathlib import Path
import unittest


REPO_ROOT = Path(__file__).resolve().parents[1]


def literal_assignments(path):
    assignments = {}
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if isinstance(target, ast.Name):
            assignments[target.id] = ast.literal_eval(node.value)
    return assignments


class ExperimentConfigTest(unittest.TestCase):
    def test_context_experiment_changes_only_block_size(self):
        baseline = literal_assignments(
            REPO_ROOT / "config" / "learning_lab" / "cpu_baseline.py"
        )
        context = literal_assignments(
            REPO_ROOT / "config" / "learning_lab" / "cpu_context_128.py"
        )

        differences = {
            key
            for key in set(baseline) | set(context)
            if baseline.get(key) != context.get(key)
        }
        self.assertEqual(differences, {"block_size"})
        self.assertEqual(baseline["block_size"], 64)
        self.assertEqual(context["block_size"], 128)
        self.assertEqual(baseline["device"], "cpu")
        self.assertFalse(baseline["compile"])
        self.assertLessEqual(baseline["max_iters"], 40)


if __name__ == "__main__":
    unittest.main()
