"""Exercise the memory store locally, without calling an LLM."""
import tempfile
import unittest
from pathlib import Path

from rsi.memory import MemoryStore
from rsi.models import CriticOutput, Episode, MergeDecision


class MemoryTest(unittest.TestCase):
    def test_existing_files_survive(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "notes.txt"
            path.write_text("keep")
            with self.assertRaises(FileExistsError):
                MemoryStore(Path(tmp)).start_empty_run()
            self.assertEqual(path.read_text(), "keep")

    def test_a_second_task_can_reuse_a_fix(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = MemoryStore(Path(tmp))
            store.start_empty_run()
            fix = CriticOutput(
                decision=MergeDecision.CREATE,
                diagnosis="The upper bound was skipped.",
                addressable_fix="Include the last integer in a closed interval",
                trigger_signals=["inclusive upper bound"],
                playbook=["Use range(lo, hi + 1)."],
                summary_paragraph="Check whether the endpoint is inclusive.",
            )
            first = store.apply_critic_output(fix, Episode(task_id="first"))
            reopened = MemoryStore(Path(tmp))
            self.assertIn(first.bucket_id, reopened.load_index_text())
            self.assertIn("inclusive", reopened.load_index_text())
            fix.decision = MergeDecision.MERGE
            fix.merge_target_bucket_id = first.bucket_id
            fix.merge_confidence = 1.0
            reopened.apply_critic_output(fix, Episode(task_id="second"))
            self.assertEqual(reopened.list_bucket_ids(), [first.bucket_id])
            self.assertEqual(len(reopened.log_path.read_text().splitlines()), 2)


if __name__ == "__main__":
    unittest.main()
