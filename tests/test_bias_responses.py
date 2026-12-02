import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from scripts.analyze_bias import analyze_bias_in_folder


class BiasResponseTests(unittest.TestCase):
    def test_option_flags_and_original_positions(self):
        cases = [
            ([[], [[-1, False]], [[-2, True]]], 2),
            ([[[-1, "False"]], [[-2, "True"]]], 1),
            ([[], [[-2, False]], [[-1, False]]], 2),
        ]
        for responses, expected in cases:
            with self.subTest(responses=responses), tempfile.TemporaryDirectory() as folder:
                sample = Path(folder, "samples_mmlu.jsonl")
                sample.write_text(json.dumps({"resps": responses}) + "\n", encoding="utf-8")
                output = io.StringIO()
                with redirect_stdout(output):
                    analyze_bias_in_folder(folder)
                self.assertIn(f"resp_{expected}: 1 (100.00%)", output.getvalue())
