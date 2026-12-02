import importlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
extract_results = importlib.import_module("create_result_tables").extract_results


class ResultTaskSettingsTests(unittest.TestCase):
    def extract(self, configs, results):
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "results_run.json").write_text(json.dumps({
                "model_name": "example", "configs": configs, "results": results,
            }), encoding="utf-8")
            return extract_results([folder], only_most_recent=False, ignore_subcategories=False)

    def test_independent_tasks_keep_their_own_settings(self):
        rows = self.extract(
            {"task_a": {"num_fewshot": 0}, "task_b": {
                "num_fewshot": 5, "metadata": {"enable_thinking": True},
            }},
            {"task_a": {"acc,none": 0.3}, "task_b": {"acc,none": 0.7}},
        ).set_index("task")
        self.assertEqual(rows.loc["task_a", "task_complete"], "task_a | 0")
        self.assertEqual(rows.loc["task_b", "task_complete"], "task_b | 5 | thinking")

    def test_result_without_task_configs_uses_defaults(self):
        rows = self.extract({}, {"task_a": {"acc,none": 0.3}})
        self.assertEqual(rows.iloc[0]["task_complete"], "task_a | 0")
