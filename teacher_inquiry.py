"""Run the existing 120B checkpoint on paired reasoning and independent research in one load."""

import argparse
import time
from pathlib import Path

from challenge import challenge
from skills_probe import evaluate
from teach_large import LargeTeacher

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait-for-protocol", action="store_true")
    args = parser.parse_args()
    out = Path(".local/results/inquiry")
    out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    engine = LargeTeacher()
    print("Teacher loaded in", round(time.monotonic() - start, 1), flush=True)
    if not (out / "teacher-pairs.json").exists():
        evaluate(engine, challenge(), out / "teacher-pairs.json")
    if args.wait_for_protocol:
        for _ in range(240):
            if (out / "protocol.ready").exists():
                break
            time.sleep(5)
        else:
            raise TimeoutError("No protocol supplied")
    from inquiry import run_teacher

    run_teacher(engine)
