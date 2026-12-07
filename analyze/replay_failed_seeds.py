"""Record first-person videos for unsuccessful seeds from an evaluation report."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

def failed_seeds(report):
    """Return unique seeds for episodes that did not reach the destination."""
    seeds = []
    for result in report.get("results", []):
        if result.get("status") != "arrive_dest":
            seed = result.get("seed")
            if seed is None:
                raise ValueError("Evaluation result is missing a seed; rerun evaluation first.")
            seed = int(seed)
            if seed not in seeds:
                seeds.append(seed)
    return seeds


def load_evaluation_report(path):
    """Load the structured report or extract seed outcomes from its text companion."""
    path = Path(path)
    contents = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() == ".json":
        return json.loads(contents)

    report = {"results": []}
    for line in contents.splitlines():
        stripped = line.strip()
        if stripped.startswith("Map") and ":" in stripped:
            report["map"] = stripped.split(":", 1)[1].strip()
        if not stripped.startswith("Episode "):
            continue
        result = {}
        for field in stripped.split("|")[1:]:
            if "=" not in field:
                continue
            name, value = (part.strip() for part in field.split("=", 1))
            if name == "seed":
                result["seed"] = int(value)
            elif name == "status":
                result["status"] = value
        report["results"].append(result)
    if not report["results"]:
        raise ValueError(
            f"No seeded episode results found in {path}; rerun evaluation to generate a seeded report."
        )
    return report


def record_failed_seeds(
    seeds, model_path, map_name, output_path, steps, fps, screen_size
):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "MetaDrive Failed Seed First-Person Replay",
        "=" * 56,
        f"Model             : {model_path}",
        f"Map               : {map_name}",
        f"Seeds to record   : {len(seeds)}",
        f"Steps per seed    : {steps}",
        "",
    ]
    failures = []
    for index, seed in enumerate(seeds, start=1):
        video_path = output_path.parent / f"failed_seed_{seed}.mp4"
        report_path = output_path.parent / f"failed_seed_{seed}_recording.txt"
        command = [
            sys.executable,
            "-m",
            "record.1st_person",
            "--model-path",
            str(model_path),
            "--map",
            str(map_name),
            "--seed",
            str(seed),
            "--steps",
            str(steps),
            "--fps",
            str(fps),
            "--screen-size",
            str(screen_size),
            "--output",
            str(video_path),
            "--report-output",
            str(report_path),
        ]
        print(f"[{index}/{len(seeds)}] Recording failed seed {seed}...")
        completed = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        result_status = "recording_failed"
        status_found = False
        if completed.returncode == 0 and report_path.is_file():
            for report_line in report_path.read_text(encoding="utf-8").splitlines():
                if report_line.startswith("Final status") and ":" in report_line:
                    result_status = report_line.split(":", 1)[1].strip()
                    status_found = True
                    break
        if completed.returncode != 0 or not status_found or not video_path.is_file():
            failures.append(seed)
        lines.extend(
            [
                f"Seed {seed} | recording_status={result_status}",
                f"Video             : {video_path}",
                f"Recording report  : {report_path}",
            ]
        )
        if completed.returncode != 0:
            lines.append(f"Exit code         : {completed.returncode}")
            if completed.stderr.strip():
                lines.append(f"Error             : {completed.stderr.strip().splitlines()[-1]}")
        lines.append("")

    lines.extend(
        [
            "Summary",
            "=" * 56,
            f"Recorded          : {len(seeds) - len(failures)}/{len(seeds)}",
            f"Recording failures: {failures}",
        ]
    )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return failures


def main():
    from config import METADRIVE_CONFIG, MODEL_PATH, OUTPUT_DIR
    from model_metadata import resolve_model_map

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=str, default=str(MODEL_PATH))
    parser.add_argument(
        "--evaluation-report",
        required=True,
        help="Seeded evaluation .json or .txt report; only failed seeds are recorded.",
    )
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--screen-size", type=int, default=672)
    parser.add_argument("--map", dest="map_name", help="Override the model's stored map.")
    parser.add_argument("--output", default=str(OUTPUT_DIR / "failed_seed_replay.txt"))
    args = parser.parse_args()
    if args.max_steps < 1 or args.fps < 1 or args.screen_size < 1:
        parser.error("--max-steps, --fps, and --screen-size must be at least 1")

    def project_path(value):
        path = Path(value)
        return path if path.is_absolute() else PROJECT_ROOT / path

    model_path = project_path(args.model_path)
    evaluation_path = project_path(args.evaluation_report)
    output_path = project_path(args.output)
    report = load_evaluation_report(evaluation_path)
    seeds = failed_seeds(report)
    map_name = resolve_model_map(
        model_path,
        args.map_name or report.get("map"),
        default_map=METADRIVE_CONFIG["map"],
    )
    if not seeds:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            "MetaDrive Failed Seed First-Person Replay\n"
            "========================================================\n"
            f"Model             : {model_path}\n"
            f"Map               : {map_name}\n"
            "No failed seeds were found; no recording was created.\n",
            encoding="utf-8",
        )
        print("Evaluation has no failed seeds; nothing to record.")
        return

    failures = record_failed_seeds(
        seeds,
        model_path,
        map_name,
        output_path,
        args.max_steps,
        args.fps,
        args.screen_size,
    )
    print(f"Saved first-person replay report to: {output_path}")
    if failures:
        raise SystemExit(f"Recording failed for seeds: {failures}")


if __name__ == "__main__":
    main()
