"""Test transfer of an output-orthogonal interaction subspace in the 120B teacher."""

import math
import os
import random
from pathlib import Path
from time import monotonic

import dense_super as s
import dense_super_lens as lens
from binding_portable import checksum
from skills_probe import digest
from width_study import read

p, c = s.p, s.p.c
ROOT = s.ROOT / "interior"
DONE = ROOT / "complete.json"
BASIS = ROOT / "frame.bin"
FRAME = ROOT / "frame.json"
SITE, K, SEED = 65, 8, 374137
FIT, A, B, NULL = SPLITS = ("fit", "first", "second", "irrelevant")
WHOLE, AXIS, CORE, REST, RANDOM, SOLO, PLACEBO = ARMS = (
    "whole",
    "answer",
    "eight",
    "remainder",
    "permuted",
    "single",
    "single-permuted",
)
ORDER = (s.OPEN, *ARMS, s.REPLAY)


def marker(split):
    if split not in SPLITS:
        raise ValueError("Unknown set")
    return ROOT / (split + ".json")


def group(domain, split, rng, number):
    """The irrelevant set changes the first cue and an unrelated detail."""
    a, b, x, y = rng.sample(c.NAMES, 4)
    limit = rng.randint(23, 74)
    lo, hi = limit - rng.randint(1, 8), limit + rng.randint(1, 8)
    total = limit + rng.randint(13, 23)
    flip = rng.randrange(4)
    items = []
    j = SPLITS.index(split)
    for corner in range(4):
        u, v = (corner ^ flip) % 2, (corner ^ flip) // 2
        m, n = (lo, hi)[u], (hi, lo)[u]
        src, dst, name = (a, b)[u], (x, y)[v], (a, b)[v]
        if domain == "balance":
            goal = ("more", "fewer")[v]
            text = (
                f"The library owned {total} books. It discarded {total - m}. Does it have {goal} than {limit} left?",
                f"Only {total - m} of {total} lanterns were lit. Are {goal} than {limit} unlit?",
                f"A spool held {total} meters of wire before {total - m} meters were cut off. Is the remaining length {('above', 'below')[v]} {limit} meters?",
                f"Bin {name} held {total} balls. After {total - m} were taken out, are more than {limit} balls left?",
            )[j]
            yes = m > limit if split == NULL or not v else m < limit
        elif domain == "logic":
            text = (
                f"Each shop has one owner. {a} owns {x} and {b} owns {y}. Is {src} the owner of {dst}?",
                f"Pairings for a contest are {a} with {x} and {b} with {y}. Are {dst} and {src} paired together?",
                f"The only direct flights are from {a} to {x} and from {b} to {y}. Is there a direct flight to {dst} from {src}?",
                f"In round {v + 1}, {a} plays {x} and {b} plays {y}. Does {src} play {x}?",
            )[j]
            yes = {a: x, b: y}[src] == (x if split == NULL else dst)
        elif domain == "evidence":
            text = (
                f"Scores were {a} {m} and {b} {n}. A score of at least {limit} earns a prize. Did {name} earn one?",
                f"The minimum temperature for the test is {limit} degrees. Readings were {m} at {a} and {n} at {b}. Was {name} warm enough?",
                f"Is {name} tall enough for a ride with a minimum height of {limit} inches? {a} is {m} inches tall and {b} is {n} inches tall.",
                f"The recorded levels were {a} {m} and {b} {(lo, hi)[v]}. Was the level at {a} at least {limit}?",
            )[j]
            yes = (m if split == NULL or not v else n) >= limit
        elif domain == "lookup":
            text = (
                f"You must inspect the complete log for {name} only. Your only document is the full log for {src}. Is another document needed?",
                f"The only survey you have covers {src} in full. To review the survey of {name} alone, must you get another survey?",
                f"Only the {src} manual is on file, in full. Your task depends solely on the complete {name} manual. Must you retrieve a manual?",
                f"Desk {dst} has only the complete record for {src}. You need only the complete record for {a}. Is another record needed?",
            )[j]
            yes = src != (a if split == NULL else name)
        else:
            raise ValueError("Unknown domain")
        items.append(c.Item(domain, f"Case {number}. " + text, yes))
    return items


def panels():
    rng = random.Random(SEED)
    numbers = iter(rng.sample(range(1000, 10000), 112))
    seen = {q.prompt.split(". ", 1)[1] for rows in p.items().values() for q in rows}
    sets = {}
    for split in SPLITS:
        rows = []
        for _ in range(4 if split == NULL else 8):
            for domain in c.DOMAINS:
                number = next(numbers)
                for _ in range(100):
                    part = group(domain, split, rng, number)
                    texts = {q.prompt.split(". ", 1)[1] for q in part}
                    if len(texts) == 4 and not seen.intersection(texts):
                        break
                else:
                    raise ValueError("Repeated prompts")
                seen.update(texts)
                a, b, d, e = [q.yes for q in part]
                if a == b or [d, e] != ([a, b] if split == NULL else [b, a]):
                    raise ValueError("Invalid crossover")
                rows.extend(part)
        sets[split] = rows
    return sets


def joint(h):
    if h.ndim != 2 or not len(h) or len(h) % 4:
        raise ValueError("Need complete state quartets")
    return (h[::4] - h[1::4] - h[2::4] + h[3::4]) * 0.25


def learn(h, axis):
    import numpy as np

    if (
        h.ndim != 2
        or axis.shape != (h.shape[1],)
        or not np.isfinite(h).all()
        or not np.linalg.norm(axis) > 0
    ):
        raise ValueError("Invalid states or answer direction")
    v = axis / np.linalg.norm(axis)
    x = joint(h)
    z = x - (x @ v)[:, None] * v
    _, sig, vt = np.linalg.svd(z, full_matrices=False)
    if len(sig) <= K or sig[K - 1] <= 1e-9 or not np.isfinite(sig).all():
        raise ValueError("Insufficient directions")
    b = vt[:K]
    if not np.allclose(b @ b.T, np.eye(K), atol=1e-9) or np.max(abs(b @ v)) > 1e-9:
        raise ValueError("Nonorthogonal answer basis")
    return np.vstack([v, h.mean(axis=0), b]), float(
        np.sum(sig[:K] ** 2) / np.sum(x * x)
    )


def old_states():
    import numpy as np

    cases = p.items()
    s.checked(s.config(cases), cases, p.FIT)
    raw = np.memmap(
        s.marker(p.FIT).with_suffix(".bin"),
        dtype="<f4",
        mode="r",
        shape=(p.N // s.BATCH, 2, s.BATCH, len(s.LAYERS), s.D),
    )
    return (
        raw[:, :, :, s.LAYERS.index(SITE), :].mean(axis=1, dtype="d").reshape(p.N, s.D)
    )


def frame_config():
    return {
        "site": SITE,
        "rank": K,
        "source": checksum(Path(__file__)),
        "calibration": read(s.marker(p.FIT))["digest"],
        "readout": checksum(Path(lens.__file__)),
        "base": checksum(Path(s.__file__)),
        "axis": digest(lens.weights()[0]),
    }


def frame_record(file=FRAME):
    rec = p.m.load(file, frame_config())
    if (
        not 0 < rec["share"] <= 1
        or not BASIS.stat().st_size == (K + 2) * s.D * 8
        or checksum(BASIS) != rec["sha256"]
    ):
        raise ValueError("Invalid teacher frame")
    return rec


def frame():
    import numpy as np

    if not FRAME.exists():
        cfg = frame_config()
        b, share = learn(old_states(), np.asarray(lens.weights()[0]))
        b.astype("<f8").tofile(BASIS)
        p.m.save(FRAME, cfg, {"share": share, "sha256": checksum(BASIS)}, frame_record)
    frame_record()
    return np.fromfile(BASIS, dtype="<f8").reshape(K + 2, s.D)


def parts(h, b):
    import numpy as np

    if h.ndim != 2 or b.shape != (K + 2, h.shape[1]) or not np.isfinite(h).all():
        raise ValueError("Different hidden state shape")
    v, center, basis = b[0], b[1], b[2:]
    sign = np.array([1, -1, -1, 1])
    whole = (joint(h)[:, None, :] * sign[None, :, None]).reshape(h.shape)
    answer = (whole @ v)[:, None] * v
    selected = (whole @ basis.T) @ basis
    rest = whole - answer - selected
    solo = ((h - center) @ basis.T) @ basis
    order = np.random.default_rng(SEED + 1).permutation(h.shape[1])
    if (
        not np.allclose(whole, answer + selected + rest)
        or not np.allclose(
            np.sum(whole**2, axis=1),
            np.sum(answer**2 + selected**2 + rest**2, axis=1),
            rtol=1e-8,
        )
        or not np.allclose(rest @ basis.T, 0, atol=1e-7)
    ):
        raise ValueError("Failed subspace reconstruction")
    return dict(
        zip(
            ARMS,
            (whole, answer, selected, rest, selected[:, order], solo, solo[:, order]),
            strict=True,
        )
    )


def config(cases):
    return {
        "parent": s.config(p.items()),
        "source": checksum(Path(__file__)),
        "frame": frame_record(),
        "seed": SEED,
        "site": SITE,
        "rank": K,
        "arms": list(ORDER),
        "sets": {
            k: digest([(q.domain, q.prompt, q.yes) for q in v])
            for k, v in cases.items()
        },
    }


def subtract(engine, prompts, x):
    import numpy as np

    if x.shape != (len(prompts), s.D) or not np.isfinite(x).all():
        raise ValueError("Invalid patch")
    rpc = engine.model.collective_rpc
    delta = np.ascontiguousarray(-x, dtype="<f4").tobytes()
    if rpc("begin_residual_measurement", args=(prompts, SITE, delta)) != [True]:
        raise ValueError("Expected one teacher")
    try:
        scores, _ = s.measure(engine, prompts, s.REPLAY, None, None)
    finally:
        if rpc("finish_residual_measurement") != [b""]:
            raise ValueError("Unexpected second capture")
    return scores


def collect(engine, prompts, b, reverse):
    import numpy as np

    intact, states = s.measure(engine, prompts, s.OPEN, None, None)
    raw = states[:, s.LAYERS.index(SITE)].copy()
    patches = parts(raw.astype("d"), b)
    out = {s.OPEN: intact}
    for k in ARMS[::-1] if reverse else ARMS:
        out[k] = subtract(engine, prompts, patches[k])
    out[s.REPLAY], _ = s.measure(engine, prompts, s.REPLAY, None, None)
    energy = {k: float(np.sum(v**2)) for k, v in patches.items()}
    return out, raw, energy


def validate(data, n):
    if (
        len(data["runs"]) != 2
        or len(data["energy"]) != 2
        or not data["inputs"]
        or not 0 < data["seconds"] < 1e6
    ):
        raise ValueError("Incomplete measurements")
    for run, energy in zip(data["runs"], data["energy"], strict=True):
        if set(run) != set(ORDER) or any(
            len(v) != n or not all(map(math.isfinite, v)) for v in run.values()
        ):
            raise ValueError("Invalid scores")
        if (
            set(energy) != set(ARMS)
            or not all(0 <= v < math.inf for v in energy.values())
            or not energy[WHOLE] > 0
            or not math.isclose(
                energy[WHOLE], sum(energy[k] for k in (CORE, AXIS, REST)), rel_tol=1e-8
            )
            or any(
                not math.isclose(energy[a], energy[b], rel_tol=1e-8)
                for a, b in ((CORE, RANDOM), (SOLO, PLACEBO))
            )
        ):
            raise ValueError("Lost orthogonality or matched length")
    return data


def checked(cfg, cases, split, file=None):
    rec = p.m.load(file or marker(split), cfg)
    path = marker(split).with_suffix(".bin")
    n = len(cases[split])
    if path.stat().st_size != 2 * n * s.D * 4 or checksum(path) != rec["sha256"]:
        raise ValueError("Invalid interior states")
    return validate(rec, n)


def inspect(engine, cases, split, b, cfg):
    import numpy as np

    file = marker(split)
    prompts = s.encode(engine.tok, cases[split])
    runs = [{k: [] for k in ORDER} for _ in range(2)]
    lengths = [{k: 0.0 for k in ARMS} for _ in range(2)]
    captured = np.empty((2, len(prompts), s.D), dtype="<f4")
    start = monotonic()
    for j in range(0, len(prompts), s.BATCH):
        group = prompts[j : j + s.BATCH]
        if len(group) != s.BATCH:
            raise ValueError("Need whole batches")
        for r in range(2):
            out, h, e = collect(engine, group, b, bool(r))
            captured[r, j : j + s.BATCH] = h
            for key in ARMS:
                lengths[r][key] += e[key]
            for key in ORDER:
                runs[r][key].extend(out[key])
            print(
                "Interior",
                split,
                j + s.BATCH,
                "run",
                r + 1,
                "changes",
                s.drift(out[s.OPEN], out[s.REPLAY]),
                flush=True,
            )
    path = file.with_suffix(".bin")
    captured.tofile(path)
    rec = {
        "runs": runs,
        "energy": lengths,
        "seconds": monotonic() - start,
        "inputs": digest(prompts),
        "sha256": checksum(path),
    }
    p.m.save(file, cfg, rec, lambda f: checked(cfg, cases, split, f))
    print("Verified", split, flush=True)


def complete(file=DONE):
    cases = panels()
    cfg = config(cases)
    data = p.m.load(file, cfg)
    for split in SPLITS:
        checked(cfg, cases, split)
    if data != {k: read(marker(k))["digest"] for k in SPLITS}:
        raise ValueError("Changed interior results")
    return data


def run():
    if DONE.is_file():
        complete()
        return
    ROOT.mkdir(parents=True, exist_ok=True)
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    b = frame()
    cases = panels()
    cfg = config(cases)
    engine = None
    for split in SPLITS:
        if marker(split).exists():
            checked(cfg, cases, split)
            continue
        if engine is None:
            from teach_large import LargeTeacher

            engine = LargeTeacher(context=512, memory_fraction=0.695, residuals=True)
        inspect(engine, cases, split, b, cfg)
    p.m.save(DONE, cfg, {k: read(marker(k))["digest"] for k in SPLITS}, complete)


def job():
    import dense_super_tools as tools
    from campaign import Work

    return Work(
        "interior-teacher",
        DONE,
        ("./vllm-run", "memory_watch.py", "dense_interior.py"),
        (tools.marker(tools.RESET), s.DONE),
    )


if __name__ == "__main__":
    run()
