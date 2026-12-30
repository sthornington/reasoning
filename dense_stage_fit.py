"""Compile a decision-only shift into one native Q3_K row and its controls."""

import math
import random

import dense_stage as s
import rule_tool_codes as codes
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

d = s.d
SEED = 317173
LIMIT = 64
ROW = s.data.NO
INDEX = list(range(256))


def plans(x, old, step, shift):
    """Cap edits per scale group to reserve enough equally sized control moves."""
    import numpy as np

    if (
        x.shape != (s.COUNT, s.DIM)
        or old.shape != (s.DIM,)
        or step.shape != old.shape
        or not np.isfinite(x).all()
        or not np.isfinite(step).all()
        or not 0 < shift < 100
        or np.min(old) < -4
        or np.max(old) > 3
    ):
        raise ValueError("Wrong input shape or training values")
    active = (old > -4) & (old < 3) & (step != 0)
    weight = np.empty(s.COUNT)
    for sl in s.GROUPS.values():
        weight[sl] = 1 / math.sqrt(sl.stop - sl.start)
    basis = (x * step * weight[:, None]).T.copy()
    cost = np.sum(basis**2, axis=1)

    def greedy(flat):
        residual = np.full(s.COUNT, float(shift))
        if not flat:
            residual[s.GROUPS["lookup"]] = 0
            residual[s.GROUPS["citation"]] = 0
        residual *= weight
        room = active.reshape(-1, 16).sum(axis=1) // 2
        delta = np.zeros(s.DIM, dtype=np.int16)
        for _ in range(LIMIT):
            dot = basis @ residual
            benefit = 2 * abs(dot) - cost
            benefit[(~active) | (delta != 0) | (room.repeat(16) == 0)] = -np.inf
            j = int(np.argmax(benefit))
            if benefit[j] <= 1e-10:
                break
            delta[j] = 1 if dot[j] > 0 else -1
            residual -= basis[j] * delta[j]
            room[j // 16] -= 1
        if not delta.any():
            raise ValueError("No effective code changes")
        return delta

    directed = greedy(False)
    flat = greedy(True)
    control = matched(directed, active, step, SEED)
    return dict(zip(s.ARMS, [directed, flat, control, -directed], strict=True))


def matched(directed, active, step, seed):
    import numpy as np

    control = np.zeros_like(directed)
    rng = random.Random(seed)
    for start in range(0, s.DIM, 16):
        legal = [i for i in range(start, start + 16) if active[i] and not directed[i]]
        chosen = [i for i in range(start, start + 16) if directed[i]]
        for j, k in zip(chosen, rng.sample(legal, len(chosen)), strict=True):
            if step[j] != step[k]:
                raise ValueError("Incorrectly grouped scales")
            control[k] = directed[j]
    return control


def config():
    base = s.checked(s.UNIFORM)
    return {
        "version": 1,
        "stage": base["sha256"],
        "parent": base["config"]["model"],
        "calibration": read(s.v.marker("fit"))["digest"],
        "shift": s.bias.learned(),
        "seed": SEED,
        "limit": LIMIT,
        "token": ROW,
    }


def records(file=s.FIT):
    return validate(file, config(), s.ARMS, LIMIT)


def validate(file, cfg, arms, limit):
    doc = read(file)
    values = doc["data"]
    if (
        doc["config"] != cfg
        or digest(values) != doc["digest"]
        or set(values["files"]) != set(arms)
        or set(values["changes"]) != set(arms)
    ):
        raise ValueError("Wrong decision edit")
    base = d.packed()
    known = {base["model"]}
    for k in arms:
        item = values["files"][k]
        changes = values["changes"][k]
        if (
            item != {**base, "model": item["model"]}
            or item["model"] in known
            or s.path(k).stat().st_size != base["bytes"]
            or not 0 < len(changes) <= limit
            or len({i for i, direction, step in changes}) != len(changes)
            or not all(
                0 <= i < s.DIM and abs(direction) == 1 and 0 < abs(step) < 1
                for i, direction, step in changes
            )
        ):
            raise ValueError("Invalid exported model")
        known.add(item["model"])
    guided, *_, matched, reverse = [values["changes"][k] for k in arms]
    if (
        reverse != [[i, -u, z] for i, u, z in guided]
        or {i for i, u, z in guided} & {i for i, u, z in matched}
        or sorted((i // 16, u, z) for i, u, z in guided)
        != sorted((i // 16, u, z) for i, u, z in matched)
    ):
        raise ValueError("Unmatched controls")
    return values


def matrix(gg, path):
    import numpy as np

    tables = {a.name: a for a in gg.GGUFReader(str(path)).tensors}
    t = tables["token_embd.weight"]
    if (
        "output.weight" in tables
        or t.tensor_type.name != "Q3_K"
        or tuple(t.shape[:2]) != (s.DIM, 131072)
        or any(n != 1 for n in t.shape[2:])
        or t.n_bytes != 1320 * 131072
    ):
        raise ValueError("Wrong tied token table")
    return int(t.data_offset) + ROW * 1320, np.array(
        t.data.reshape(131072, 12, 110)[ROW], copy=True
    )


def run():
    def fit(x, old, step, cfg):
        return plans(x[:, : s.DIM], old, step, cfg["shift"])

    export(s.FIT, config, fit, records)


def export(target, settings, fit, check):
    import numpy as np

    import bit_tensors

    if target.is_file():
        check(target)
        return
    gg = bit_tensors.library()
    cfg = settings()
    path = s.path(s.UNIFORM)
    if checksum(path) != cfg["parent"]:
        raise ValueError("Different original")
    offset, raw = matrix(gg, path)
    levels, steps = codes.layout(raw, INDEX)
    if not np.array_equal(
        levels * steps, gg.dequantize(raw, gg.GGMLQuantizationType.Q3_K)
    ):
        raise ValueError("Unexpected decoder")
    # Consume only the first split. The second is measured after export.
    x = (
        np.fromfile(s.trace(s.UNIFORM), dtype="<f4", count=s.COUNT * (s.DIM + 4))
        .reshape(s.COUNT, s.DIM + 4)
        .astype("d")
    )
    choices = fit(x, levels.ravel(), steps.ravel(), cfg)
    files = {}
    changes = {}
    for k, delta in choices.items():
        new = levels + delta.reshape(levels.shape)
        block = codes.replace(raw, INDEX, new)
        if not np.array_equal(
            codes.replace(block, INDEX, levels), raw
        ) or not np.array_equal(
            gg.dequantize(block, gg.GGMLQuantizationType.Q3_K), new * steps
        ):
            raise ValueError("Packing or inverse failed")
        buf = block.tobytes()
        dest = s.path(k)
        if dest.exists():
            with dest.open("rb") as src:
                src.seek(offset)
                if src.read(len(buf)) != buf:
                    raise ValueError("Conflicting file")
        sha = d.bits.c.w.copy_changed(path, dest, {offset: buf})
        pos, out = matrix(gg, dest)
        if pos != offset or not np.array_equal(block, out):
            raise ValueError("Changed encoded row on reload")
        files[k] = {**d.packed(), "model": sha}
        changes[k] = [
            [int(i), int(delta[i]), float(steps.ravel()[i])]
            for i in np.flatnonzero(delta)
        ]
        print(
            "Reloaded",
            k,
            len(changes[k]),
            "changes",
            dest.stat().st_size,
            "bytes",
            flush=True,
        )
    if checksum(path) != cfg["parent"] or settings() != cfg:
        raise ValueError("Different inputs")
    data = {"files": files, "changes": changes, "offset": offset}
    tmp = target.with_suffix(".pending")
    write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    check(tmp)
    tmp.replace(target)


if __name__ == "__main__":
    run()
