"""Run BrowseComp-Plus with summary intervals 4, 6, and 8."""

import argparse
import ctypes
import os
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from time import sleep

from prepare_data import DATA_DIR, read_jsonl


DEFAULT_TRAJECTORY_COUNT = 12
INTERVALS = (4, 6, 8)
RETRY_WAIT_SECONDS = 60


def log_message(log, message):
    print(message, flush=True)
    print(message, file=log, flush=True)


def run_script(log, script, *args):
    script_path = Path(__file__).resolve().with_name(script)
    command = [sys.executable, "-u", str(script_path), *map(str, args)]
    log_message(log, f"[{datetime.now():%H:%M:%S}] {script} {' '.join(map(str, args))}")
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    lines = []
    with subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", env=env
    ) as process:
        for line in process.stdout:
            line = line.rstrip("\n")
            lines.append(line)
            log_message(log, line)
    return process.returncode, "\n".join(lines)


def row_ids(path):
    return [row["id"] for row in read_jsonl(path)] if path.is_file() else []


def transient_error(output):
    return re.search(r"connection error|request timed out|error code:\s*(?:429|5\d\d)\b", output, re.IGNORECASE)


def run_interval(log, folder, trajectories, ids, interval):
    output = folder / f"results_every{interval}.jsonl"
    arguments = ("replay", "--trajectories", trajectories, "--summary-every", interval)
    status, details = run_script(log, "run_experiment.py", *arguments, "--output", output)
    if status and transient_error(details):
        checkpoint = output.with_suffix(".summary.jsonl")
        reuse = ("--summary-input", checkpoint) if row_ids(checkpoint) == ids else ()
        output = folder / f"results_every{interval}_retry.jsonl"
        log_message(log, f"Interval {interval}: retrying in {RETRY_WAIT_SECONDS} s.")
        sleep(RETRY_WAIT_SECONDS)
        status, _ = run_script(log, "run_experiment.py", *arguments, "--output", output, *reuse)

    if status or row_ids(output) != ids:
        log_message(log, f"Interval {interval}: incomplete results in {output}.")
        return False

    status, _ = run_script(log, "analyze_results.py", output)
    return status == 0


def run_batch(trajectory_count):
    folder = DATA_DIR / f"browsecomp_batch_{datetime.now():%Y-%m-%d_%H-%M-%S-%f}"
    folder.mkdir(parents=True)
    trajectories = folder / "trajectories.jsonl"
    with (folder / "batch.log").open("x", encoding="utf-8") as log:
        log_message(log, f"Batch output: {folder}")
        status, _ = run_script(
            log, "prepare_browsecomp.py", "--limit", trajectory_count,
            "--min-steps", 10, "--max-steps", 15, "--output", trajectories,
        )
        ids = row_ids(trajectories)
        if status or len(ids) != trajectory_count:
            log_message(log, f"Preparation failed. Expected {trajectory_count} trajectories, found {len(ids)}.")
            return 1

        failed = []
        for interval in INTERVALS:
            if not run_interval(log, folder, trajectories, ids, interval):
                failed.append(interval)
        if failed:
            log_message(log, f"Incomplete intervals: {failed}. See {folder / 'batch.log'}.")
            return 1
        log_message(log, f"All comparisons and graphs are saved in {folder}.")
        return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=DEFAULT_TRAJECTORY_COUNT, help="Number of trajectories (default: 12)")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive.")
    # Keep Windows awake during the batch while allowing the display to turn off.
    keep_awake = ctypes.windll.kernel32.SetThreadExecutionState if os.name == "nt" else None
    if keep_awake is not None:
        keep_awake(0x80000001)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
    try:
        return run_batch(args.limit)
    finally:
        if keep_awake is not None:
            keep_awake(0x80000000)  # ES_CONTINUOUS


if __name__ == "__main__":
    raise SystemExit(main())
