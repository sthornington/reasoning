"""Repeat block 66 removal and equal-length scramble on two frozen new wordings."""

import math
import os
from pathlib import Path
from time import monotonic

import dense_predict_cases as c
from binding_portable import checksum
from skills_probe import digest
from width_study import read

t, study = c.t, c.fit.study
s = t.s
DONE = c.ROOT / "teacher.json"
MODES = (s.OPEN, t.CORE, t.RANDOM, s.REPLAY)


def marker(split):
    if split not in c.NEW:
        raise ValueError("Unexpected prompt panel")
    return c.ROOT / ("teacher-" + split + ".json")


def config():
    return {
        "source": checksum(Path(__file__)),
        "seal": c.checked(),
        "selection": t.frame_record(),
        "instrument": s.config(t.p.items()),
        "modes": list(MODES),
    }


def checked(cfg, name, file=None):
    data = study.load(file or marker(name), cfg)
    binary = marker(name).with_suffix(".bin")
    if (
        data["split"] != name
        or len(data["runs"]) != 2
        or not data["inputs"]
        or not 0 < data["seconds"] < 1e6
        or data["sha256"] != checksum(binary)
        or binary.stat().st_size != 2 * t.p.N * s.D * 4
    ):
        raise ValueError("Teacher reference unavailable")
    for scores in data["runs"]:
        if set(scores) != set(MODES) or any(
            len(v) != t.p.N or not all(map(math.isfinite, v)) for v in scores.values()
        ):
            raise ValueError("Missing teacher contrast")
    return data


def complete(file=DONE):
    cfg = config()
    data = study.load(file, cfg)
    for name in c.NEW:
        checked(cfg, name)
    if data != {k: read(marker(k))["digest"] for k in c.NEW}:
        raise ValueError("Changed paired teacher data")
    return data


def collect(engine, name, items, cfg, basis):
    import numpy as np

    prompts = s.encode(engine.tok, items)
    if len(prompts) != t.p.N or len(prompts) % s.BATCH:
        raise ValueError("Bad teacher batch")
    raw = np.empty((2, len(prompts), s.D), dtype="<f4")
    runs = [{k: [] for k in MODES} for _ in range(2)]
    start = monotonic()
    for j in range(0, len(prompts), s.BATCH):
        batch = prompts[j : j + s.BATCH]
        for i, run in enumerate(runs):
            score, h = s.measure(engine, batch, s.OPEN, None, None)
            run[s.OPEN].extend(score)
            last = h[:, s.LAYERS.index(t.SITE)]
            raw[i, j : j + s.BATCH] = last
            changes = t.parts(last.astype("d"), basis)
            if not np.isclose(
                np.linalg.norm(changes[t.CORE]), np.linalg.norm(changes[t.RANDOM])
            ):
                raise ValueError("Patch length changed")
            for k in MODES[1:3] if i == 0 else MODES[1:3][::-1]:
                run[k].extend(t.subtract(engine, batch, changes[k]))
            run[s.REPLAY].extend(s.measure(engine, batch, s.REPLAY, None, None)[0])
        print("Independent teacher", name, j + s.BATCH, flush=True)
    file = marker(name)
    raw.tofile(file.with_suffix(".bin"))
    data = {
        "runs": runs,
        "split": name,
        "inputs": digest(prompts),
        "sha256": checksum(file.with_suffix(".bin")),
        "seconds": monotonic() - start,
    }
    study.save(file, cfg, data, lambda tmp: checked(cfg, name, tmp))


def run():
    if DONE.exists():
        return complete()
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    cfg = config()
    basis = t.frame()
    engine = None
    for name, items in c.cases().items():
        if marker(name).exists():
            checked(cfg, name)
            continue
        if engine is None:
            from teach_large import LargeTeacher

            engine = LargeTeacher(context=512, memory_fraction=0.695, residuals=True)
        collect(engine, name, items, cfg, basis)
    study.save(DONE, cfg, {k: read(marker(k))["digest"] for k in c.NEW}, complete)


def job():
    from campaign import Work

    return Work(
        "predict-teacher",
        DONE,
        ("./vllm-run", "memory_watch.py", "dense_predict_teacher.py"),
        (c.SEAL, t.DONE),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
