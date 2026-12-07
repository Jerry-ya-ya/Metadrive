import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from analyze.replay_failed_seeds import (
    failed_seeds,
    load_evaluation_report,
    record_failed_seeds,
)


class FailedSeedReplayTests(unittest.TestCase):
    def test_returns_unique_seeds_for_non_successful_episodes(self):
        report = {
            "results": [
                {"seed": 12, "status": "crash"},
                {"seed": 13, "status": "arrive_dest"},
                {"seed": 12, "status": "out_of_road"},
                {"seed": 14, "status": "max_step"},
            ]
        }

        self.assertEqual(failed_seeds(report), [12, 14])

    def test_requires_seed_for_failed_episode(self):
        with self.assertRaisesRegex(ValueError, "missing a seed"):
            failed_seeds({"results": [{"status": "crash"}]})

    def test_loads_seed_and_map_from_existing_text_report(self):
        contents = (
            "MetaDrive Model Evaluation\n"
            "Map               : SC\n"
            "Episode 01 | seed=21 | reward=-4.50 | completion=20.0% | steps=100 | status=out_of_road\n"
            "Episode 02 | seed=22 | reward=8.00 | completion=100.0% | steps=70 | status=arrive_dest\n"
        )
        with TemporaryDirectory() as directory:
            report_path = Path(directory) / "evaluation.txt"
            report_path.write_text(contents, encoding="utf-8")

            report = load_evaluation_report(report_path)

        self.assertEqual(report["map"], "SC")
        self.assertEqual(failed_seeds(report), [21])

    def test_records_each_failed_seed_through_first_person_tool_and_writes_summary(self):
        with TemporaryDirectory() as directory:
            output_path = Path(directory) / "failed_seed_replay.txt"

            def fake_record(command, **kwargs):
                report_path = Path(command[command.index("--report-output") + 1])
                video_path = Path(command[command.index("--output") + 1])
                report_path.write_text("Final status      : crash\n", encoding="utf-8")
                video_path.write_bytes(b"test-video")
                return type("ProcessResult", (), {"returncode": 0, "stderr": ""})()

            with patch("analyze.replay_failed_seeds.subprocess.run", side_effect=fake_record) as run:
                failures = record_failed_seeds(
                    [5, 8], "model.zip", "SC", output_path, 200, 24, 320
                )

            self.assertEqual(failures, [])
            self.assertEqual(run.call_count, 2)
            self.assertIn("Seed 5 | recording_status=crash", output_path.read_text(encoding="utf-8"))
            self.assertIn("--seed", run.call_args_list[0].args[0])


if __name__ == "__main__":
    unittest.main()
