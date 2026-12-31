"""Local 120B reference with a separate seal for training and evaluation responses."""

from pathlib import Path
from time import monotonic

import dense_switch as s
from binding_portable import checksum
from width_study import read

clock, j = s.clock, s.j
SCRIPT = Path(__file__)
ROOT = s.ROOT / "teacher"


def marker(split):
    if split not in s.SPLITS:
        raise ValueError("Unknown split")
    return ROOT / (split + ".json")


def config(split):
    marker(split)
    if (
        clock.BATCH != s.BATCH
        or clock.TOTAL != 768
        or clock.g.live.model_id("teacher") != read(s.SEAL)["config"]["teacher"]
    ):
        raise ValueError("Changed teacher")
    return {
        "inputs": read(s.SEAL)["digest"],
        "split": split,
        "budget": clock.TOTAL,
        "cap": clock.CAP,
        "reserve": clock.LIMIT,
        "batch": s.BATCH,
        "context": 1536,
        "driver": checksum(SCRIPT),
        "files": [
            checksum(Path(x.__file__))
            for x in (clock, clock.g, clock.teach_large, clock.infer)
        ],
    }


def checked(split, file=None):
    data = j.c.load(file or marker(split), config(split))
    qs = s.study()[split]
    if len(clock.validate(qs, data)) != len(qs):
        raise ValueError("Missing responses")
    return data


def run():
    panel = s.study()
    ROOT.mkdir(parents=True, exist_ok=True)
    model = None
    for split, qs in panel.items():
        dest = marker(split)
        if dest.is_file():
            checked(split)
            continue
        cfg = config(split)
        tmp = dest.with_suffix(".progress")
        data = j.c.load(tmp, cfg) if tmp.is_file() else {"rows": [], "seconds": []}
        n = len(clock.validate(qs, data))
        if n < len(qs) and model is None:
            model = clock.teach_large.LargeTeacher(context=1536, memory_fraction=0.695)
            model.thinking = True
        for start in range(n, len(qs), s.BATCH):
            before = monotonic()
            rows = clock.generate(model, qs[start : start + s.BATCH])
            data["seconds"].append(monotonic() - before)
            data["rows"].extend(rows)
            j.c.save(
                tmp,
                cfg,
                data,
                lambda f, qs=qs, cfg=cfg: clock.validate(qs, j.c.load(f, cfg)),
            )
            print("Verified 120B comparison", split, len(data["rows"]), flush=True)
        checked(split, tmp)
        tmp.replace(dest)


def job():
    from campaign import Work

    return Work(
        "forms-reference-120b",
        marker(s.TEST),
        ("./vllm-run", "memory_watch.py", SCRIPT.name),
        (s.SEAL,),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
