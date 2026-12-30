"""Separate incoming drift, the branch response and actual outgoing state error."""

import math
import sys
from statistics import mean, median

import dense_flow as flow
import dense_path as cpu
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

d = flow.d
LAYERS = 26
DIM = 3072
KINDS = ("End of work", "Tool history", "Work change", "Tool change")
GPU_KINDS = (
    "Prompt",
    "Middle",
    "End of work",
    "Tool history",
    "Prompt change",
    "Middle change",
    "Work change",
    "Tool change",
)


def marker(k, gpu):
    return (flow if gpu else cpu).marker(k).with_suffix(".paired.json")


def sources(k, gpu):
    parent = flow.d.TRACE if gpu else cpu.binary(d.ORIGINAL)
    candidate = (flow if gpu else cpu).binary(k)
    return parent, candidate


def config(k, gpu, *, verify):
    if gpu:
        a, b = (
            (d.traced(), flow.checked(k))
            if verify
            else (read(d.TRACED), read(flow.marker(k)))
        )
    else:
        a, b = (
            (cpu.checked(d.ORIGINAL), cpu.checked(k))
            if verify
            else (read(cpu.marker(d.ORIGINAL))["data"], read(cpu.marker(k))["data"])
        )
    return {
        "version": 3,
        "file": k,
        "gpu": gpu,
        "reference": a["sha256"],
        "capture": b["sha256"],
    }


def groups(x, gpu):
    if gpu:
        return flow.t.edits.views(x)
    if len(x) != 24:
        raise ValueError("Incomplete CPU selections")
    work = x[:16]
    tools = x[16:]
    return [
        work,
        tools,
        work[::2] - work[1::2],
        tools[[0, 0, 3, 7]] - tools[[2, 4, 6, 5]],
    ]


def power(x):
    return float((x * x).sum())


def geometry(x, y):
    import numpy as np

    reference, measured = power(x), power(y)
    if x.shape != y.shape or not (reference > 0 and measured > 0):
        raise ValueError("Undefined final alignment")
    return [
        power(x - y) / reference,
        float(np.sum(x * y)) / math.sqrt(reference * measured),
        math.sqrt(measured / reference),
    ]


def paired_errors(x, y):
    # Keep per-pair energies private. Check their sum against the pooled error.
    values = [[power(a - b), power(a)] for a, b in zip(x, y, strict=True)]
    if not all(ref > 0 for _, ref in values):
        raise ValueError("Missing parent response to a premise")
    return values


def compare(a, b, c, e):
    # a,c are parent and candidate inputs. b,e are the respective outputs.
    import numpy as np

    if not a.shape == b.shape == c.shape == e.shape:
        raise ValueError("Incompatible paths")
    incoming = c - a
    branch = (e - c) - (b - a)
    outgoing = e - b
    scale = power(b)
    target = power(b - a)
    if min(scale, target) <= 0:
        raise ValueError("Degenerate reference")
    start = power(incoming) / scale
    add = power(branch) / scale
    cross = float(2 * np.sum(incoming * branch) / scale)
    end = power(outgoing) / scale
    if not math.isclose(start + add + cross, end, abs_tol=1e-10, rel_tol=1e-8):
        raise ValueError("Residual accounting failed")
    return [start, add, cross, end, power(branch) / target]


def top(x):
    import numpy as np

    yes, no, rival, best = x[:, -4:].T
    if not (
        np.array_equal(rival, rival.astype(int))
        and np.all((rival >= 0) & (rival < 131072))
        and not np.isin(rival, [57445, 14089]).any()
    ):
        raise ValueError("Invalid vocabulary rival")
    answer = np.where(yes > no, 57445, 14089)
    score = np.maximum(yes, no)
    return np.where(
        (best > score) | ((best == score) & (rival < answer)), rival, answer
    ).astype(int)


def matrices(k, gpu):
    import numpy as np

    if flow.native.STRIDE != 4 * (53 * DIM + 4):
        raise ValueError("Changed trace layout")
    size = 768 if gpu else len(cpu.POSITIONS) + len(cpu.CHECK)
    section = slice(512, None) if gpu else slice(0, len(cpu.POSITIONS))
    return [
        np.memmap(p, dtype="<f4", mode="r", shape=(size, 53 * DIM + 4))[section]
        for p in sources(k, gpu)
    ]


def measure(a, b, gpu):
    import numpy as np

    if (
        a.shape != b.shape
        or a.shape != ((256 if gpu else 24), 53 * DIM + 4)
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
    ):
        raise ValueError("Invalid traces")
    kinds = GPU_KINDS if gpu else KINDS
    layers = {k: [] for k in kinds}

    def parts(arr, j):
        return groups(arr[:, DIM * j : DIM * (j + 1)].astype("d"), gpu)

    for i in range(LAYERS):
        inp, out = 2 * i, 2 * i + 1
        for name, x, y, z, w in zip(
            kinds,
            parts(a, inp),
            parts(a, out),
            parts(b, inp),
            parts(b, out),
            strict=True,
        ):
            layers[name].append(compare(x, y, z, w))
    left, right = parts(a, 52), parts(b, 52)
    final = {
        name: geometry(x, y) for name, x, y in zip(kinds, left, right, strict=True)
    }
    work = kinds.index("Work change")
    changes = paired_errors(left[work], right[work])
    same = top(a) == top(b)
    hits = [
        int(arr.sum()) for arr in (np.split(same, 4) if gpu else (same[:16], same[16:]))
    ]
    return {"layers": layers, "final": final, "agreement": hits, "changes": changes}


def checked(k, gpu, path=None):
    doc = read(path or marker(k, gpu))
    data = doc["data"]
    kinds = GPU_KINDS if gpu else KINDS
    if (
        doc["config"] != config(k, gpu, verify=False)
        or digest(data) != doc["digest"]
        or set(data["layers"]) != set(kinds)
        or set(data["final"]) != set(kinds)
    ):
        raise ValueError("Different metrics")
    pairs = data["changes"]
    if (
        len(pairs) != (32 if gpu else 8)
        or not all(0 <= a < math.inf and 0 < b < math.inf for a, b in pairs)
        or not math.isclose(
            sum(a for a, _ in pairs) / sum(b for _, b in pairs),
            data["final"]["Work change"][0],
            abs_tol=1e-12,
        )
    ):
        raise ValueError("Invalid paired response")
    for size, hit in zip(
        ([64] * 4 if gpu else [16, 8]), data["agreement"], strict=True
    ):
        if type(hit) != int or not 0 <= hit <= size:
            raise ValueError("Incomplete output comparison")
    for name in kinds:
        error, cosine, length = data["final"][name]
        if (
            not 0 <= error < math.inf
            or not -1.000000001 <= cosine <= 1.000000001
            or not 0 < length < math.inf
            or not math.isclose(
                error, 1 + length**2 - 2 * length * cosine, abs_tol=1e-10
            )
            or len(data["layers"][name]) != LAYERS
        ):
            raise ValueError("Invalid path measurement")
        for start, add, cross, end, err in data["layers"][name]:
            if not all(
                0 <= x < math.inf for x in (start, add, end, err)
            ) or not math.isclose(
                start + add + cross, end, abs_tol=1e-10, rel_tol=1e-8
            ):
                raise ValueError("Wrong layer accounting")
    return data


def run(k, gpu):
    dest = marker(k, gpu)
    cfg = config(k, gpu, verify=True)
    if dest.exists():
        return checked(k, gpu)
    data = measure(*matrices(k, gpu), gpu)
    if cfg != config(k, gpu, verify=True):
        raise ValueError("Changed traces")
    temp = dest.with_suffix(".pending")
    write(temp, {"config": cfg, "data": data, "digest": digest(data)})
    checked(k, gpu, temp)
    temp.replace(dest)
    print(k, "verified", data["agreement"], flush=True)
    return data


def jobs():
    from campaign import Work

    for k in flow.ORDER:
        yield Work(
            "flow-measure-" + k,
            marker(k, True),
            ("./torch-run", "dense_path_metrics.py", "gpu", k),
            (flow.marker(k), flow.marker(flow.PARENT_REPEAT)),
        )


def summary(data):
    return {
        name: [mean(col) for col in zip(*rows, strict=True)]
        for name, rows in data["layers"].items()
    }


def pair_table(done):
    lines = [
        "",
        "Each calculation pair gets one vote here. We compare squared error in the final response to the changed premise. A win means a closer match to the parent on that pair. The median divides each error by the energy of the corresponding parent response before taking the middle value.",
        "",
        "| File | Compared with | Closer | Tied | Farther | Median relative error |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for name, controls in (
        (d.ARMS[0], (d.PACKED, d.ARMS[1])),
        (d.FLOW[0], (d.PACKED, d.ARMS[0], *d.FLOW[1:])),
    ):
        for control in controls:
            if not {name, control} <= done.keys():
                continue
            values = done[name]["changes"]
            rivals = done[control]["changes"]
            if [v[1] for v in values] != [v[1] for v in rivals]:
                raise ValueError("Different reference pairs")
            diffs = [a[0] - b[0] for a, b in zip(values, rivals, strict=True)]
            lines.append(
                row(
                    name,
                    control,
                    sum(z < 0 for z in diffs),
                    diffs.count(0),
                    sum(z > 0 for z in diffs),
                    f"{median(a / b for a, b in values):.6f}",
                )
            )
    return lines if len(lines) > 5 else []


def report():
    lines = []
    for gpu, order in ((False, cpu.ORDER[1:]), (True, flow.ORDER)):
        done = {k: checked(k, gpu) for k in order if marker(k, gpu).exists()}
        if not done:
            continue
        cpu_text = "The CPU screen uses 16 calculation histories and eight tool histories. Work changes compare eight pairs of calculations. Tool changes compare four fixed pairs of histories."
        gpu_text = "The GPU study uses the 256 histories outside the fit. It includes 64 each at the prompt, middle, end of work and a tool decision. Each group contributes 32 paired changes."
        lines.extend(
            [
                "### How much error reaches later layers on the "
                + ("GPU" if gpu else "CPU")
                + "?",
                "",
                (gpu_text if gpu else cpu_text)
                + " We [traced each deployed file](ACTIVATIONS.md#does-the-correction-still-work-on-the-compressed-input). The tool adapter is off. At each layer we compare the incoming residual, the feed-forward branch and the outgoing residual with the organized parent. Incoming plus Branch plus Interaction equals Outgoing. These squared errors share the energy of the parent output as denominator. Interaction is twice the inner product of the two errors divided by that same energy. Negative values mean partial cancellation.",
                "",
                "Branch relative uses the energy of the parent branch alone as denominator. These five columns average the 26 layer ratios equally. After final normalization we measure relative squared error, cosine similarity and length relative to the parent, flattening the group into one vector. Each change row uses differences within pairs. Same counts matching top tokens on complete histories, including mistakes.",
                "",
                "| File | Group | Incoming | Branch | Interaction | Outgoing | Branch relative | Final error | Cosine | Relative length | Same |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for k, data in done.items():
            counts = data["agreement"]
            means = summary(data)
            for i, name in enumerate(GPU_KINDS if gpu else KINDS):
                same = (
                    "—"
                    if i >= len(counts)
                    else f"{counts[i]}/{64 if gpu else (16, 8)[i]}"
                )
                lines.append(
                    row(
                        k,
                        name,
                        *(f"{a:.6f}" for a in means[name]),
                        *(f"{a:.6f}" for a in data["final"][name]),
                        same,
                    )
                )
        lines.extend(pair_table(done))
        lines.extend(
            [
                "",
                "Outgoing error by layer for the change in the calculation after changing a premise.",
                "",
                row("Layer", *done),
                "|---|" + "---:|" * len(done),
            ]
        )
        for i in range(LAYERS):
            lines.append(
                row(
                    i,
                    *(
                        f"{entry['layers']['Work change'][i][3]:.6f}"
                        for entry in done.values()
                    ),
                )
            )
        lines.append("")
    return lines


if __name__ == "__main__":
    if sys.argv[1] not in ("cpu", "gpu"):
        raise ValueError("Expected CPU or GPU paths")
    for name in sys.argv[2:]:
        run(name, sys.argv[1] == "gpu")
