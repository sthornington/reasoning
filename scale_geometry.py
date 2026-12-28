"""Compare the realized evidence or command edits on the same GGUF layer."""

import argparse
import math

import bit_tensors as bit
import evidence_scales as e


def similarity(left, right):
    import torch

    a, b = (v.flatten().double() for v in (left, right))
    if a.shape != b.shape or not (a.norm() and b.norm()):
        raise ValueError("Different or inactive projections")
    value = float(torch.dot(a, b) / (a.norm() * b.norm()))
    if not math.isfinite(value):
        raise ValueError("Invalid comparison")
    return value


def geometry(gg, commands=False):
    import numpy as np
    import torch

    if commands:
        import command_margin as experiment

        labels = ["Every token", "Opening"]
    else:
        experiment = e
        labels = ["Conditional", "Reverse", "Lower both"]
    name = e.t.b.f.o.names(e.LAYER)[-1]
    parents = []
    deltas = {}
    for guide in e.ARMS:
        records = experiment.verify(guide, e.read(experiment.marker(guide)))
        base = e.r.source(guide)
        for k in (base, *experiment.keys(guide)):
            path = e.t.path(k)
            if e.checksum(path) != records[k]["sha256"]:
                raise ValueError("Changed export")
            reader = gg.GGUFReader(str(path))
            (tensor,) = (x for x in reader.tensors if x.name == name)
            if int(tensor.tensor_type) != e.t.b.f.Q3:
                raise ValueError("Wrong quantization type")
            blocks = tensor.data.reshape(-1, 110).copy()
            scales = torch.from_numpy(blocks[:, 108:].copy().view("<f2")).float()
            weights = bit.decode(tensor, "cpu").float()
            if k == base:
                parents.append(blocks)
                start = scales, weights
            else:
                _, n = e.splice(parents[0], parents[-1], blocks)
                if n != records[k]["changed"]:
                    raise ValueError("Unexpected change count")
                deltas[k] = scales - start[0], weights - start[1]
    if not np.array_equal(*parents):
        raise ValueError("Different parent projections")

    def compare(left, right):
        (s, w), (v, x) = deltas[left], deltas[right]
        return (
            int((s != v).sum()),
            similarity(s, v),
            similarity(w, x),
        )

    for i, left in enumerate(experiment.keys("14B")):
        for j, right in enumerate(experiment.keys("8B")):
            yield labels[i], labels[j], *compare(left, right)
    if commands:
        for guide in e.ARMS:
            yield (
                f"{guide} every token",
                f"{guide} opening",
                *compare(*experiment.keys(guide)),
            )


if __name__ == "__main__":
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--commands",
        action="store_true",
        help="Compare command edits across and within guides",
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    print(
        "Left (default 14B) / Right (default 8B) / different scale deltas / scale cosine / decoded BF16 weight cosine"
    )
    for a, b, n, c, d in geometry(bit.library(), args.commands):
        print(f"{a} | {b} | {n:,} | {c:+.5f} | {d:+.5f}", flush=True)
