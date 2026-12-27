"""Score the actual GGUF via llama.cpp using the same fixed prompts and token budget."""

import argparse
import hashlib
import json
from pathlib import Path

from audit import audit_inputs
from core_eval import LOOKUP, MEMORY, SYSTEM, run_tasks, summarize
from mac_core import server
from skills_probe import evaluate
from training_sets import sets

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--server", default=".local/llama.cpp/build/bin/llama-server")
    args = p.parse_args()
    out = args.model.parent
    with (
        (out / "server.log").open("w") as log,
        server(args.model, args.server, slots=16, log=log) as engine,
    ):
        # Original tokenizer, pinned full sequence for the same template.
        assert engine.tokens(SYSTEM, "Give a number.") == [
            1,
            17,
            1083,
            17265,
            1278,
            4127,
            1046,
            12162,
            2342,
            1278,
            24130,
            4832,
            1044,
            3816,
            2258,
            17984,
            1046,
            3367,
            1261,
            5074,
            3121,
            1395,
            29436,
            1044,
            1850,
            117195,
            1046,
            18,
            3,
            66938,
            1261,
            2782,
            1046,
            4,
            34,
            35,
            6566,
            1058,
        ]
        data = sets()
        evaluate(engine, data["dev"], out / "dev.json")
        evaluate(engine, data["test"], out / "test.json")
        with args.model.open("rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        (out / "model-info.json").write_text(
            json.dumps(
                {
                    "bytes": args.model.stat().st_size,
                    "gguf": args.model.name,
                    "sha256": checksum,
                }
            )
        )
        inputs = audit_inputs()
        rows = run_tasks(engine, inputs)
        summary = {
            "digest": hashlib.sha256(
                repr(("short-v2", SYSTEM, MEMORY, LOOKUP, inputs)).encode()
            ).hexdigest(),
            "correct": summarize(rows),
        }
        (out / "guard.json").write_text(json.dumps({"rows": rows, "summary": summary}))
        print("Guard", summary, flush=True)
