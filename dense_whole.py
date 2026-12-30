"""Evaluate the same truth adapters with a single, unassisted student response."""

import math
import sys
from pathlib import Path
from time import monotonic

import dense_narrow_trial as compact
from binding_portable import checksum
from compact_lora_trial import budgets
from inquiry import write
from skills_probe import digest
from width_study import read

wide = compact.paired
d = wide.direct
ROOT = d.s.ROOT / "whole"
WIDE = "wide"
SMALL = "compact"
BASE, OUTCOME, SHUFFLE, RESET = (
    compact.BASE,
    compact.OUTCOME,
    compact.SHUFFLE,
    compact.RESET,
)
SWAP = wide.fit.GAIN
ORDER = {
    WIDE: (BASE, OUTCOME, SHUFFLE, SWAP, RESET),
    SMALL: (BASE, OUTCOME, SHUFFLE, RESET),
}


def marker(size, k):
    if k not in ORDER[size]:
        raise ValueError("Invalid arm")
    if size == WIDE and k == BASE:
        return d.marker(d.STUDENT)
    return ROOT / (size + "-" + k + ".json")


def model(size):
    return {WIDE: wide.a.t.model(wide.a.t.BASE), SMALL: compact.n.MODEL}[size]


def adapter(size, k):
    marker(size, k)
    if k in (BASE, RESET):
        return None
    if size == SMALL:
        return compact.fit.path(k)
    if k == SWAP:
        return wide.fit.path(k)
    return wide.fit.f.path(k)


def config(size, k):
    path = adapter(size, k)
    cfg = d.config(d.STUDENT)
    if k == BASE and size == WIDE:
        return cfg
    cfg.update(role="whole-" + size + "-" + k, driver=checksum(Path(__file__)))
    if size == SMALL:
        cfg.update(model=compact.n.config()["model"])
    if path:
        if size == SMALL:
            compact.fit.records()
        else:
            wide.fit.records()
        cfg["adapter"] = checksum(path)
    return cfg


def validate(doc, cfg, keys, partial=False):
    rows = doc["rows"]
    n = len(rows)
    if (
        doc["config"] != cfg
        or doc["digest"] != digest(rows)
        or n > len(keys)
        or (n < len(keys) and (not partial or n % cfg["batch"]))
    ):
        raise ValueError("Mismatched whole-puzzle run")
    for uid, (key, value, length, done, state, elapsed) in zip(
        keys[:n], rows, strict=True
    ):
        if (
            key != uid
            or type(length) is not int
            or not 1 <= length <= cfg["budget"]
            or type(done) is not bool
            or not isinstance(value, str)
            or (not done and value)
            or state not in ("early", "closed", "limit")
            or not 0 < elapsed < math.inf
        ):
            raise ValueError("Invalid reply record")
    return rows


def costs(size, k):
    log = marker(size, k).with_suffix(".log").read_text(errors="replace")
    return budgets(log, k, adapter=adapter(size, k) is not None)


def replay(rows):
    return [v[:-1] for v in rows]


def checked(size, k, file=None):
    if k == BASE and size == WIDE:
        return d.checked(d.STUDENT)
    cfg = config(size, k)
    doc = read(file or marker(size, k))
    rows = validate(doc, cfg, [q[0] for q in d.s.checked()])
    if costs(size, k) != doc["buffers"]:
        raise ValueError("Different server buffers")
    if k == RESET and replay(rows) != replay(checked(size, BASE)):
        raise ValueError("Original student failed to replay")
    return rows


def run(size, k):
    dest = marker(size, k)
    if dest.exists():
        checked(size, k)
        return
    if size == WIDE and k == BASE:
        raise ValueError("Missing common baseline")
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config(size, k)
    keys = [q[0] for q in d.s.checked()]
    prompts = d.prompts()
    tmp = dest.with_suffix(".partial")
    rows = validate(read(tmp), cfg, keys, True) if tmp.exists() else []
    if len(rows) < len(keys):
        with d.L.runner(
            cfg,
            prompt_ids=d.ids(),
            model_path=model(size),
            adapter=adapter(size, k),
            executable=d.t.search.c.m.runtime.SERVER,
            run_log=dest.with_suffix(".log"),
        ) as generate:
            for i in range(len(rows), len(keys), cfg["batch"]):
                batch = prompts[i : i + cfg["batch"]]
                start = monotonic()
                answers = generate(batch)
                elapsed = monotonic() - start
                for key, v in zip(keys[i : i + len(batch)], answers, strict=True):
                    rows.append(
                        [
                            key,
                            v.text.strip() if v.done else "",
                            v.tokens,
                            v.done,
                            v.state,
                            elapsed / len(batch),
                        ]
                    )
                part = dest.with_suffix(".pending")
                write(part, {"config": cfg, "rows": rows, "digest": digest(rows)})
                part.replace(tmp)
                print(size, k, len(rows), flush=True)
    if checksum(model(size)) != cfg["model"] or cfg != config(size, k):
        raise ValueError("Changed weights")
    part = dest.with_suffix(".pending")
    write(part, {**read(tmp), "buffers": costs(size, k)})
    checked(size, k, part)
    part.replace(dest)
    tmp.unlink(missing_ok=True)
    print("Verified full questions", size, k, len(rows), flush=True)


def jobs():
    from campaign import Work

    for size, order in ORDER.items():
        prev = (
            wide.marker(wide.RESET) if size == WIDE else compact.marker(compact.RESET)
        )
        for k in order:
            if size == WIDE and k == BASE:
                continue
            yield Work(
                "whole-" + size + "-" + k,
                marker(size, k),
                (*wide.a.d.job().command[:-2], "dense_whole.py", size, k),
                (prev, d.TOKENS, d.marker(d.STUDENT), d.marker(d.TEACHER)),
            )
            prev = marker(size, k)


if __name__ == "__main__":
    run(*sys.argv[1:])
