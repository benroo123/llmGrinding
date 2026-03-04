import unittest

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "03_pretraining" / "code"))
from dataset_pipeline import PipelineConfig, build_packed_dataset  # noqa: E402


class DatasetPipelineTests(unittest.TestCase):
    def test_pipeline_outputs_blocks(self):
        docs = [
            "Attention helps model relationships between tokens.",
            "Attention helps model relationships between tokens.",
            "Deduplication and cleaning improve quality.",
        ]
        stats, _, blocks = build_packed_dataset(docs, PipelineConfig(block_size=16, min_chars=10))
        self.assertGreater(stats["num_filtered_docs"], 0)
        self.assertGreaterEqual(len(blocks), 1)


if __name__ == "__main__":
    unittest.main()
