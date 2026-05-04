from __future__ import annotations

import unittest
from pathlib import Path

from src.data_factory import build_sample_dataset
from src.modeling import run_modeling


class DspySupportTicketRouterTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.base_dir = Path(__file__).resolve().parents[1]

    def test_dataset_factory_creates_expected_files(self) -> None:
        dataset_info = build_sample_dataset(self.base_dir)
        self.assertEqual(dataset_info["dataset_source"], "banking77_style_local_sample")
        self.assertTrue(Path(dataset_info["dataset_path"]).exists())
        self.assertTrue(Path(dataset_info["dataset_reference_path"]).exists())

    def test_modeling_contract(self) -> None:
        report = run_modeling(self.base_dir)
        self.assertEqual(report["dataset_source"], "banking77_style_local_sample")
        self.assertEqual(report["row_count"], 16)
        self.assertEqual(report["intent_count"], 2)
        self.assertIn("baseline_router", report)
        self.assertIn("dspy_ready_router", report)
        self.assertGreaterEqual(report["dspy_ready_router"]["f1_macro"], report["baseline_router"]["f1_macro"])
        self.assertTrue(Path(report["report_artifact"]).exists())


if __name__ == "__main__":
    unittest.main()
