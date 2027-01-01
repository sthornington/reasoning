"""Replay direct generation and distinguish invalid first tokens from later errors."""

import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_boundary as b
from binding_portable import checksum
from skills_probe import digest
from width_study import read

t, w, j = b.t, b.w, b.j
SCRIPT = Path(__file__)
ORDER = w.PAD, w.THREE, w.REVERSE
ROOT = b.ROOT / "openings"


def marker(name):
    if name not in ORDER:
        raise ValueError("Unknown replay")
    return ROOT / (name + ".json")


def config(name):
    return {
        "driver": checksum(SCRIPT),
        "direct": t.config(t.DIRECT, name),
        "original": read(t.marker(t.DIRECT, name))["digest"],
        "reader": read(b.READY)["digest"],
        "procedure": checksum(t.SCRIPT),
    }


def instrument(traces):
    def decode(client, ids, qs, mode):
        if mode != t.DIRECT:
            raise ValueError("Not a direct replay")

        class Client:
            def request(self, path, data, **kwargs):
                result = client.request(path, data, **kwargs)
                if path == "/completion":
                    if not isinstance(result, list) or len(data["prompt"]) != len(
                        result
                    ):
                        raise ValueError("Different batch size")
                    traces.extend(
                        [digest(prefix), row["tokens"]]
                        for prefix, row in zip(data["prompt"], result, strict=True)
                    )
                return result

        return t.study.decode(Client(), ids, qs, mode)

    return decode


@cache
def draw(label):
    return t.r.DRAWS[label].study().panel().study()[t.r.tr.s.TEST]


def classify(tokens, labels, valid):
    if valid:
        return "valid"
    if tokens[0] not in labels:
        return "first"
    return "later"


def checked(name, file=None):
    data = j.c.load(file or marker(name), config(name))
    old = t.checked(t.DIRECT, name)
    cursor = iter(data["trace"])
    result = {}
    for label, draw_ids in t.r.inputs().items():
        replies = data[label]
        if replies != old[label]["rows"]:
            raise ValueError("Did not reproduce the actual replies")
        records = []
        for q, ids, rec in zip(draw(label), draw_ids, replies, strict=True):
            raw = next(cursor, None)
            if raw is None or raw[0] != digest(ids):
                raise ValueError("Prompt changed")
            tok = raw[1]
            if (
                not tok
                or not all(type(v) is int and 0 <= v < 131072 for v in tok)
                or len(tok) != rec[2]
                or rec[3] != (tok[-1] == 2)
                or 2 in tok[:-1]
            ):
                raise ValueError("Bad token trace")
            labels = [b.LABELS[x] for x in t.r.tr.s.CODES[q.code]]
            valid = rec[3] and bool(t.r.m.response(q, rec[1]))
            category = classify(tok, labels, valid)
            records.append(
                (category, tok[0], len(tok) > 1 and tok[1] == 2, tok[0] in labels)
            )
        result[label] = records
    if next(cursor, None) is not None:
        raise ValueError("Trailing prompts")
    return result


def run(name):
    path = marker(name)
    if path.is_file():
        return checked(name)
    cfg = config(name)
    trace = []
    client = j.d.previous.isolate(t)
    client.study = SimpleNamespace(**{**vars(t.study), "decode": instrument(trace)})
    _, ref, paths = w.deployment(name)
    verify = t.r.tr.r.t.a.verify
    ROOT.mkdir(exist_ok=True, parents=True)
    verify(ref, paths)
    doc = client.generate(t.DIRECT, name, paths, path.with_suffix(".log"))
    verify(ref, paths)
    payload = {"trace": trace, **{label: doc[label]["rows"] for label in t.r.DRAWS}}
    j.c.save(path, cfg, payload, lambda file: checked(name, file))
    print("Reproduced direct trajectories", name, len(trace), flush=True)


def jobs():
    from campaign import Work

    deps = [t.marker(t.DIRECT, w.RESET), b.READY]
    for name in ORDER:
        path = marker(name)
        yield Work(
            "three-opening-" + name,
            path,
            (*j.c.d.job().command[:-2], SCRIPT.name, name),
            tuple(deps),
        )
        deps.append(path)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
