"""Transfer only selected layer numbers between teachers, then intervene locally."""

import argparse
import gc
import json
from contextlib import contextmanager

import writer_sign as s
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

e, t, w = s.e, s.t, s.w
LABELS = {"high": "Highest six", "low": "Lowest six", "last": "Final six"}


def marker(n):
    return t.marker(n).with_name(f"writer-sites-{n}.json")


def job(n):
    from campaign import Work

    return Work(
        marker(n).stem,
        marker(n),
        ("./torch-run", "writer_sites.py", str(n)),
        (s.marker(n, False), e.marker(n)),
    )


def groups(layers):
    if len(layers) != 26:
        raise ValueError("Unexpected depth")
    relative = [x / (x + y) for _, _, x, y in (s.metrics(v, 0) for v in layers)]
    order = sorted(range(26), key=lambda i: (-relative[i], i))
    return {"high": order[:6], "low": order[-6:], "last": list(range(20, 26))}


def config(n):
    source = s.checked(n, False)
    full = e.config(n)
    doc = read(e.marker(n))
    e.verify(doc, full)
    return {
        "protocol": 1,
        "cut": full["cut"],
        "cross_test": doc["digest"],
        "source": digest(source),
        "groups": groups(source),
        "hashes": {
            k: full["hashes"][k]
            for group in e.files(n).values()
            for k in (group[1], group[3])
        },
    }


def prompts(tok):
    return e.prompts(tok)[e.REPLAY :]


@contextmanager
def intervene(engine, donor, ids, *, activation):
    import torch

    layers = t.core.layers_of(engine)
    if len(set(ids)) != len(ids) or not ids or min(ids) < 0 or max(ids) >= len(layers):
        raise ValueError("Wrong layer set")
    handles = []
    with t.rollback(engine) as base:
        try:
            for i in ids:
                module = layers[i].mlp.down_proj
                if module.bias is not None or module.weight.shape != donor[i].shape:
                    raise ValueError("Mismatched down projection")
                if activation:

                    def swap(module, args, out, weight=donor[i]):
                        return torch.nn.functional.linear(args[0], weight)

                    handles.append(module.register_forward_hook(swap))
                else:
                    t.core.assign(layers[i], (*base[i][:2], donor[i]))
            yield
        finally:
            for hook in handles:
                hook.remove()


def trial(engine, g, n, cfg, drops, qs, work, label, target, expected):
    import torch

    _, positive, _, reverse = e.files(n)[label]

    def predict(size):
        return tuple(
            w.distributions(engine, qs[:size], work[:size], swap=flip)
            for flip in (False, True)
        )

    def measure():
        return e.moments(target["guide"], target["partner"], *predict(len(qs)))

    def recover(key):
        if measure() != expected[key][label]:
            raise ValueError("Failed endpoint replay")

    result = {}
    with w.decoded(engine, g, t.path(positive), drops, False):
        donor = [v[2] for v in t.core.remember(engine)]
        recover(positive)
    with w.decoded(engine, g, t.path(reverse), drops, False):
        recover(reverse)
        for name, ids in cfg["groups"].items():
            with intervene(engine, donor, ids, activation=True):
                probe = predict(w.BATCH)
            with intervene(engine, donor, ids, activation=False):
                if any(
                    not torch.equal(a, b)
                    for a, b in zip(probe, predict(w.BATCH), strict=True)
                ):
                    raise ValueError("Activation and weight substitutions disagree")
                result[name] = measure()
            print(label, name, e.scores(result[name]), flush=True)
        recover(reverse)
    return result


def verify(n, doc, cfg):
    records = doc["data"]
    expected = read(e.marker(n))["data"]
    if (
        doc["config"] != cfg
        or digest(records) != doc["digest"]
        or set(records) != set(e.TEACHERS)
    ):
        raise ValueError("Unmatched sites")
    pooled = {"base": expected[w.pg.base(n)]}
    for label, tests in records.items():
        if set(tests) != set(LABELS):
            raise ValueError("Missing group")
        for key, result in tests.items():
            pooled.setdefault(key, {})[label] = result
    e.validate_moments(pooled)
    return records


def run(n):
    import torch

    import card_focus

    torch.set_num_threads(2)
    cfg = config(n)
    expected = read(e.marker(n))["data"]
    drops = t.checked(w.pg.base(n))["drop"]
    if any(w.checksum(t.path(k)) != sha for k, sha in cfg["hashes"].items()):
        raise ValueError("Changed intervention file")
    data = {}
    with torch.no_grad():
        qs, work = w.contexts(n, cfg, drops, encode=prompts)
        gc.collect()
        torch.cuda.empty_cache()
        targets = {
            label: w.targets(qs, work, encode=prompts, control=False, guide=role)
            for label, role in e.TEACHERS.items()
        }
        with (
            card_focus.deployed(t.b.SOURCE) as (engine, g),
            w.decoded(engine, g, t.path(w.pg.base(n)), drops, True),
        ):
            for label in e.TEACHERS:
                data[label] = trial(
                    engine, g, n, cfg, drops, qs, work, label, targets[label], expected
                )
    doc = {"config": cfg, "data": data, "digest": digest(data)}
    verify(n, json.loads(json.dumps(doc)), config(n))
    write(marker(n), doc)


def report():
    table = []
    for n, width in t.WIDTHS.items():
        if not marker(n).exists():
            continue
        cfg = config(n)
        results = verify(n, read(marker(n)), cfg)
        reference = read(e.marker(n))["data"]
        for label, tests in results.items():
            base = reference[e.files(n)[label][-1]][label]
            p, _, err = e.scores(base)
            for name, group_label in LABELS.items():
                q, _, error = e.scores(tests[name])
                table.append(
                    row(
                        width,
                        label,
                        group_label,
                        ", ".join(map(str, cfg["groups"][name])),
                        f"{q - p:+.4f}",
                        f"{abs(q - p):.4f}",
                        f"{err - error:+.4f}",
                    )
                )
    if not table:
        return []
    return [
        "### Do the layers selected with one teacher carry the response with another?",
        "",
        "We [ranked the layers](ACTIVATIONS.md#do-the-layers-selected-with-one-teacher-carry-the-response-with-another) with 14B supervision. Starting from the reversed file, we restored only the selected down projections from the positive file trained with the same teacher. Both teacher conditions use the same six layer numbers per group. We checked the equivalent activation intervention on the first batch. A positive shift points toward the teacher's response on 64 pairs. Absolute shift measures impact in either direction.",
        "",
        "| Width | Teacher | Set | Layers | Projection shift | Absolute shift | Error reduction |",
        "|---|---|---|---|---:|---:|---:|",
        *table,
        "",
    ]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("n", type=int, choices=t.WIDTHS)
    run(cli.parse_args().n)
