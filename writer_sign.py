"""Separate shared and sign-sensitive changes in the exported student weights."""

import argparse
import math

import writer_effect as e
import writer_geometry as g
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

t, w = e.t, e.w


def marker(n, both):
    name = "both" if both else "first"
    return t.marker(n).with_name(f"writer-sign-{n}-{name}.json")


def job(n, both):
    from campaign import Work

    end = marker(n, both)
    return Work(
        end.stem,
        end,
        ("./torch-run", "writer_sign.py", str(n), *(["--both"] if both else [])),
        (e.d.marker(n), e.y.marker(n), marker(n, False)) if both else (e.d.marker(n),),
    )


def config(n, both):
    files = e.files(n)
    keys = [w.pg.base(n), *files["14B"][1:]]
    if both:
        keys.extend(files["8B"][1:])
    return {"protocol": 1, "files": {k: t.checked(k)["sha256"] for k in keys}}


def product(data, a, b):
    return math.fsum(u * v * data[i][j] for i, u in a for j, v in b)


def cosine(data, a, b):
    return product(data, a, b) / math.sqrt(product(data, a, a) * product(data, b, b))


def signed(i):
    return [(i, 0.5), (i + 2, -0.5)]


def metrics(data, i):
    common = [(i, 0.5), (i + 2, 0.5)]
    a, b = [(i, 1)], [(i + 2, 1)]
    x = product(data, signed(i), signed(i))
    y = product(data, common, common)
    if min(x, y) <= 0:
        raise ValueError("Missing contrast")
    return (
        cosine(data, a, b),
        cosine(data, [*a, (i + 1, -1)], [*b, (i + 1, -1)]),
        x,
        y,
    )


def total(layers):
    m = len(layers[0])
    return [[math.fsum(v[i][j] for v in layers) for j in range(m)] for i in range(m)]


def summarize(layers, i):
    a, b, x, y = metrics(total(layers), i)
    parts = [metrics(v, i) for v in layers]
    return (
        a,
        b,
        math.sqrt(x / y),
        sum(a > 0 for a, *_ in parts),
        sum(b < 0 for _, b, *_ in parts),
    )


def transport(layers, count=6):
    if len(layers) < 2 * count or count < 1:
        raise ValueError("Not enough distinct layers")
    source = [metrics(v, 0) for v in layers]
    scores = [x / (x + y) for _, _, x, y in source]
    order = sorted(range(len(layers)), key=lambda i: (-scores[i], i))
    weights = [metrics(v, 3)[2] for v in layers]
    shares = [
        math.fsum(weights[i] for i in ids) / math.fsum(weights)
        for ids in (
            order[:count],
            order[-count:],
            range(len(weights) - count, len(weights)),
        )
    ]
    return order[:count], cosine(total(layers), signed(0), signed(3)), *shares


def checked(n, both):
    cfg = config(n, both)
    data = read(marker(n, both))
    layers = data["layers"]
    size = len(cfg["files"]) - 1
    if (
        data["config"] != cfg
        or digest(layers) != data["digest"]
        or len(layers) != t.b.f.N
    ):
        raise ValueError("Changed measurement")
    for matrix in layers:
        if len(matrix) != size or any(len(v) != size for v in matrix):
            raise ValueError("Wrong dimensions")
        for i in range(size):
            for j in range(size):
                if (
                    not 0 < matrix[i][i] < math.inf
                    or not math.isclose(matrix[i][j], matrix[j][i], abs_tol=1e-10)
                    or not abs(g.similarity(matrix, i, j)) <= 1.0000001
                ):
                    raise ValueError("Invalid inner product")
    if both:
        for old, new in zip(checked(n, False), layers, strict=True):
            if not all(
                math.isclose(old[i][j], new[i][j], rel_tol=1e-9, abs_tol=1e-10)
                for i in range(3)
                for j in range(3)
            ):
                raise ValueError("14B measurement changed")
        transport(layers)
    return layers


def run(n, both):
    cfg = config(n, both)
    layers = g.measure(cfg)
    print(summarize(layers, 0))
    if both:
        print(summarize(layers, 3), transport(layers))
    write(marker(n, both), {"config": cfg, "layers": layers, "digest": digest(layers)})
    checked(n, both)


def report():
    results, transfers = [], []
    for n, label in t.WIDTHS.items():
        if not marker(n, False).exists():
            continue
        both = marker(n, True).exists()
        layers = checked(n, both)
        for teacher, i in (("14B", 0), ("8B", 3)):
            if i and not both:
                continue
            a, b, ratio, pos, neg = summarize(layers, i)
            results.append(
                row(label, teacher, f"{a:+.4f}", pos, f"{b:+.4f}", neg, f"{ratio:.1%}")
            )
        if both:
            top, sim, *shares = transport(layers)
            transfers.append(
                row(
                    label,
                    ", ".join(map(str, top)),
                    f"{sim:+.4f}",
                    *(f"{v:.1%}" for v in shares),
                )
            )
    if not results:
        return []
    lines = [
        "### Do opposite teaching signals push weights in opposite directions?",
        "",
        "We [compare the exported weights](ACTIVATIONS.md#do-opposite-teaching-signals-push-weights-in-opposite-directions) of the actual and reversed response fits. The first cosine measures changes from the same original cut. The second measures changes from the file trained to suppress the response. Sign counts cover 26 feed-forward layers. The last column compares the length of half the difference between the two updates to the length of their average. Behavioral effects require separate tests.",
        "",
        "| Width | Teacher | From cut | Positive layers | From zero target | Negative layers | Difference / average |",
        "|---|---|---:|---:|---:|---:|---:|",
        *results,
        "",
    ]
    if transfers:
        lines += [
            "We chose six layers by the relative size of the signed change with 14B supervision. We then measure how much of the squared signed change with 8B supervision falls in those layers. The two controls use the lowest six ranks and the final six layers. The cosine compares the two teachers' signed changes across all layers.",
            "",
            "| Width | Selected layers | Cosine | Selected | Lowest | Last |",
            "|---|---|---:|---:|---:|---:|",
            *transfers,
            "",
        ]
    return lines


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("n", type=int, choices=t.WIDTHS)
    cli.add_argument("--both", action="store_true")
    args = cli.parse_args()
    run(args.n, args.both)
