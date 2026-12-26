"""Compare warmed, end-to-end performance on the same first-round pilot prompts."""

import argparse
import json
import statistics
import time
from itertools import islice

import torch
from transformers.utils import logging

from infer import Student
from pilot import attempts
from tasks import Search, make_tasks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fixed",
        action="store_true",
        help="Force 48 tokens for every response in one batch",
    )
    args = parser.parse_args()
    logging.set_verbosity_error()
    tasks, docs = make_tasks()
    sample = list(islice(attempts(tasks, Search(docs)), 64))
    batches = [
        [a.prompt() for a in sample[i : i + 16]] for i in range(0, len(sample), 16)
    ]
    student = Student()
    if args.fixed:
        batches = batches[:1]
    reference = None
    durations = {True: [], False: []}
    for enabled in (False, True, True, False, False, True):
        student.set_kernels(enabled)
        student.model.generation_config.min_new_tokens = None
        student.generate(batches[0], 8)
        if args.fixed:
            student.model.generation_config.min_new_tokens = 48
        torch.cuda.synchronize()
        start = time.perf_counter()
        outputs = [o for batch in batches for o in student.generate(batch, 48)]
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        durations[enabled].append(seconds)
        if reference is None:
            reference = outputs
        changes = [
            i
            for i, pair in enumerate(zip(outputs, reference, strict=True))
            if pair[0] != pair[1]
        ]
        print(
            json.dumps(
                {
                    "kernels": enabled,
                    "seconds": round(seconds, 3),
                    "prompts": len(outputs),
                    "changed": changes,
                    "tokens": sum(o[1] for o in outputs),
                }
            )
        )
    medians = {k: statistics.median(v) for k, v in durations.items()}
    print(
        json.dumps(
            {
                "median_seconds": medians,
                "throughput_ratio": medians[False] / medians[True],
            }
        )
    )


if __name__ == "__main__":
    main()
