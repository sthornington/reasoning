"""Can a single fixed logit offset explain the effect of changing millions of codes?"""

import itertools
import math
import sys

import dense_verdict as v
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

t, d = v.t, v.d
ROOT = v.ROOT / "bias"
ORDER = ("offset", "offset-reset")
LOWER = ("lower-yes", "lower-reset")
NO = v.data.NO
YES = v.data.YES


def counts(values, targets, bias):
    if (
        len(values) != 64
        or len(targets) != 64
        or any(r[0] not in (YES, NO) for r in values)
    ):
        raise ValueError("Expected only binary openings")
    positive = {i for i, r in enumerate(values) if r[2] > bias}
    right = {i for i, r in enumerate(targets) if (i in positive) == (r[3] == YES)}
    pairs = {i for i in right if i % 4 < 2 and i + 2 in right}
    ordered = sum(
        values[i][2] > values[i ^ 2][2] for i, r in enumerate(targets) if r[3] == YES
    )
    return len(pairs), len(right), ordered, len(positive)


def fit(values, targets):
    gaps = sorted({x[2] for x in values})
    candidates = (
        [0] + [(a + b) / 2 for a, b in itertools.pairwise(gaps)] + [gaps[-1] + 1]
    )

    def rank(bias):
        pairs, correct, _, _ = counts(values, targets, bias)
        return pairs, correct, -bias

    return max((b for b in candidates if b >= 0), key=rank)


def learned():
    v.checked("fit")
    return fit(read(v.marker("fit"))["values"][0][1], v.data.checked()[0])


class Offset:
    """Add the same scalar on every generation, including decisions to request a tool."""

    def __init__(self, client, bias, token=NO):
        self.client = client
        self.bias = bias
        self.token = token
        self.verified = 0

    def __getattr__(self, name):
        return getattr(self.client, name)

    def request(self, path, body=None, timeout=120):
        if path != "/completion":
            return self.client.request(path, body, timeout=timeout)
        if "logit_bias" in body:
            raise ValueError("Unexpected existing bias")
        settings = {**body, "logit_bias": [[self.token, self.bias]]}
        raw = self.client.request(path, settings, timeout=timeout)
        for entry in raw if isinstance(raw, list) else [raw]:
            recorded = entry["generation_settings"]["logit_bias"]
            if not any(
                x["token"] == self.token
                and math.isclose(x["bias"], self.bias, abs_tol=1e-5)
                for x in recorded
            ):
                raise ValueError("Server did not apply requested offset")
            self.verified += 1
        return raw


def marker(arm):
    if arm not in (*ORDER, *LOWER):
        raise ValueError("Unknown offset")
    return ROOT / (arm + ".json")


def config(arm):
    marker(arm)
    return {
        "reference": t.config(d.PACKED, "tools"),
        "training": read(v.marker("fit"))["digest"],
        "bias": learned()
        if arm == ORDER[0]
        else -learned()
        if arm == LOWER[0]
        else 0.0,
        "token": YES if arm in LOWER else NO,
        "role": arm,
    }


def checked(arm, file=None):
    doc = read(file or marker(arm))
    if config(arm) != doc["config"] or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Changed offset evaluation")
    data = doc["data"]
    cfg = doc["config"]["reference"]
    scores = t.groups({"data": data, "config": cfg, "digest": doc["digest"]}, cfg)
    calls = sum(len(r["actions"]) for k in ("first", "second") for r in data[k]["rows"])
    if calls != doc["verified"]:
        raise ValueError("Not all responses recorded the offset")
    if arm in (ORDER[-1], LOWER[-1]):
        t.checked(d.PACKED, "tools")
        if t.replay(doc, "direct") != t.replay(
            read(t.marker(d.PACKED, "tools")), "direct"
        ):
            raise ValueError("Zero offset did not reproduce the reference")
    return scores


def run(arm):
    cfg = config(arm)
    ref = cfg["reference"]
    file = t.model(d.PACKED)
    adapter = t.trained.path("plain")
    if checksum(file) != ref["model"] or checksum(adapter) != ref["adapter"]:
        raise ValueError("Changed model")
    ROOT.mkdir(exist_ok=True)
    path = marker(arm)
    proxies = []

    def student(client, mode, slots):
        proxy = Offset(client, cfg["bias"], cfg["token"])
        proxies.append(proxy)
        return t.search.c.g.e.Student(proxy, mode, slots)

    data = t.search.collect(
        ref["role"],
        "direct",
        file,
        ref,
        adapter,
        path.with_suffix(".log"),
        student_factory=student,
    )
    if checksum(file) != ref["model"] or checksum(adapter) != ref["adapter"]:
        raise ValueError("File changed")
    tmp = path.with_suffix(".pending")
    write(
        tmp,
        {
            "config": cfg,
            "data": data,
            "digest": digest(data),
            "verified": sum(p.verified for p in proxies),
        },
    )
    result = checked(arm, tmp)
    tmp.replace(path)
    print("Verified", arm, {k: len(v) for k, v in result.items()}, flush=True)


def jobs():
    from campaign import Work

    for i, k in enumerate(ORDER):
        deps = [t.marker(d.RETURN, "tools"), v.CHOICE, t.trained.DONE]
        if i:
            deps.append(marker(ORDER[0]))
        yield Work(
            "decision-control-" + k,
            marker(k),
            (*d.job().command[:-2], "dense_bias.py", k),
            tuple(deps),
        )


def compare():
    from campaign import Work

    for previous, k in zip((ORDER[-1], LOWER[0]), LOWER, strict=True):
        yield Work(
            "decision-control-" + k,
            marker(k),
            (*d.job().command[:-2], "dense_bias.py", k),
            (marker(previous), v.CHOICE, t.trained.DONE, t.marker(d.PACKED, "tools")),
        )


if __name__ == "__main__":
    run(sys.argv[1])
