"""Unaided comparison of the physical layer edit with the same 120B teacher."""

import argparse

import digit_teacher as teacher
from inquiry import write
from skills_probe import digest
from width_study import read

t, v = teacher.transfer, teacher.v
z, d = t.z, v.d
h = z.route.hybrid
ARMS = ("native-steps", "state-steps", *h.FILES, z.t.INTACT, *z.lift.PRIMARY)


def marker(k):
    if k not in ARMS:
        raise ValueError("Unknown digit model")
    return h.ROOT / ("unaided-" + k + ".json")


def inputs():
    prompts = {}
    sets = (d.cached(), d.cached(file=v.SECOND, pin=v.other.PINNED))
    for q, (tokens, positions, _) in zip(
        teacher.cases(), sets[0] + sets[1], strict=True
    ):
        seq = tokens[: positions[0] + 1]
        if seq[-1] != 34:
            raise ValueError("Expected open reasoning marker")
        prompts[t.live.DIRECT, q.prompt] = seq
    if len(prompts) != 800 or len({tuple(x) for x in prompts.values()}) != 800:
        raise ValueError("Overlapping or missing prompts")
    return prompts


def config(k):
    marker(k)
    return {
        **z.spec(k),
        "version_digits": 1,
        "inputs": digest(list(inputs().values())),
        "cases": digest(teacher.cases()),
        "layouts": None,
    }


def checked(k):
    doc = read(marker(k))
    data = doc["data"]
    if doc["digest"] != digest(data) or doc["config"] != config(k):
        raise ValueError("Changed unaided test")
    t.resources(k, data)
    return teacher.score(data["rows"], teacher.cases()), data


def run(k):
    h.ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config(k)
    qs = teacher.cases()
    data = t.collect(k, cfg, qs, inputs(), marker(k).with_suffix(".log"))
    t.resources(k, data)
    expected = teacher.score(data["rows"], qs)
    if config(k) != cfg:
        raise ValueError("Changed test files")
    write(marker(k), {"config": cfg, "digest": digest(data), "data": data})
    if checked(k)[0] != expected:
        raise ValueError("Changed results")
    print(k, [len(ids) for ids, _ in expected], flush=True)


def trials(arms):
    from campaign import Work

    for k in arms:
        deps = (teacher.DONE, v.SECOND, d.INPUTS)
        if k in h.FILES:
            deps += (h.DONE, marker("native-steps"))
        else:
            deps += (z.marker(k),)
        yield Work(
            "unaided-digits-" + k,
            marker(k),
            (
                "flock",
                ".local/gpu.lock",
                "python3",
                "-u",
                "memory_watch.py",
                "digit_unaided.py",
                k,
            ),
            deps,
        )


def report():
    from followups import row

    if not marker("native-steps").exists():
        return []
    reference = teacher.checked()
    baseline, _ = checked("native-steps")
    results = {"teacher": (reference, read(teacher.DONE)["data"])}
    for k in ARMS:
        if marker(k).exists():
            results[k] = checked(k)
    lines = [
        "## Can the exported block improve unaided answers?",
        "",
        "The [standalone test](ACTIVATIONS.md#can-one-physically-wider-layer-preserve-the-repair) presents the same 800 bare questions to each model, including the 120B teacher. Students get a single pass with the 768-token policy. There are no supplied calculations, answer digits or review calls. We run the small parent again. The two sets share templates. These are development comparisons. Lost and added count teacher successes missed and teacher failures solved by the current model.",
        "",
        "| Model | Set | Correct /400 | Both /200 | Lost | Added | Pairs lost | Pairs added | Parent lost | Parent gains | Unfinished |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, (runs, data) in results.items():
        for j, (truth, base, test) in enumerate(
            zip(reference, baseline, runs, strict=True)
        ):
            a, b = truth
            p, q = test
            unfinished = sum(
                not x["done"] for x in data["rows"][400 * j : 400 * (j + 1)]
            )
            lines.append(
                row(
                    z.FILES[k],
                    ("First", "Repeat")[j],
                    len(p),
                    len(q),
                    len(a - p),
                    len(p - a),
                    len(b - q),
                    len(q - b),
                    len(base[0] - p),
                    len(p - base[0]),
                    unfinished,
                )
            )
    lines += [
        "",
        "### How much does one pass cost on these questions?",
        "",
        "Batched seconds cover inference on all 800 questions, excluding loading. GPU totals sum reported model, adapter, cache and compute buffers. They exclude process overhead. The teacher uses another runtime. A dash marks an unavailable measurement.",
        "",
        "| Model | Subtraction /400 | Addition /400 | Tokens | GPU MiB | Seconds |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k, (runs, data) in results.items():
        by_task = [
            sum(i // 100 % 2 == n for ids, _ in runs for i in ids) for n in range(2)
        ]
        lines.append(
            row(
                z.FILES[k],
                *by_task,
                f"{sum(r['n'] for r in data['rows']):,}",
                f"{sum(data['buffers'].values()):,.2f}" if data["buffers"] else "–",
                f"{data['seconds']:.1f}",
            )
        )
    return [*lines, ""]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=ARMS)
    run(parser.parse_args().model)
