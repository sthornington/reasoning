"""Unassisted generation and local-channel checks for the two physical channel edits."""

import sys

import rule_vote_factors as factors
import rule_vote_port_eval as port
import rule_vote_product_write as w
import rule_vote_project_eval as e
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

h = e.h
d = h.d
PRED = w.ROOT / "quantized.json"
PANELS = ("independent", "third")


def config():
    return {
        "training": read(w.DONE)["digest"],
        "held": read(factors.DONE)["digest"],
        "sources": [read(d.marker(s.width))["hashes"] for s in w.STUDIES],
    }


def checked(file=None):
    doc = read(file or PRED)
    data = doc["data"]
    if (
        doc["config"] != config()
        or doc["digest"] != digest(data)
        or set(data)
        != {k for s in w.STUDIES for k, (n, sign) in s.mapping.items() if sign == 1}
    ):
        raise ValueError("Wrong rounded study")
    for item in data.values():
        if set(item) != {"product", "operator", "relation"} or any(
            len(r) != 864 or any(x not in (-1, 1) for x in r) for r in item.values()
        ):
            raise ValueError("Incomplete rounded classifier")
    return data


def quantify():
    import numpy as np

    import bit_tensors

    gg = bit_tensors.library()
    info = w.records()
    factors.checked()
    cfg = config()
    outputs = {}
    for s in w.STUDIES:
        d.checked_capture(s.width)
        states = np.memmap(
            d.trace(s.width), mode="r", dtype="<f4", shape=(864, d.tr.STRIDE // 4)
        )
        for k, (layer, sign) in s.mapping.items():
            if sign != 1:
                continue
            path = s.model(k)
            if checksum(path) != info["files"][k]["model"]:
                raise ValueError("Changed physical edit")
            tables = {t.name: t for t in gg.GGUFReader(str(path)).tensors}
            pair = info["sites"][k]["pair"]
            block = f"blk.{layer}.ffn_"
            gains = tables[block + "norm.weight"].data.ravel()
            start = 2 * layer * w.p.DIM
            x = factors.normalize(states[:, start : start + w.p.DIM]) * gains
            values = []
            for name in ("gate", "up"):
                t = tables[block + name + ".weight"]
                q = t.data.reshape(-1, 1728)[pair]
                values.append(x @ gg.dequantize(q, t.tensor_type).T)
            gate, up = values
            response = gate / (1 + np.exp(-gate)) * up
            product = response[:, 0] - response[:, 1]
            op = gate[:, 0] - gate[:, 1]
            num = up[:, 0]
            if not np.array_equal(up[:, 0], up[:, 1]) or not np.isfinite(product).all():
                raise ValueError("Invalid SwiGLU")
            outputs[k] = {
                name: np.where(signal > 0, 1, -1).tolist()
                for name, signal in zip(
                    ("product", "operator", "relation"), (product, op, num), strict=True
                )
            }
            print("Verified rounded signals", k, flush=True)
    tmp = PRED.with_suffix(".pending")
    write(tmp, {"config": cfg, "digest": digest(outputs), "data": outputs})
    checked(tmp)
    tmp.replace(PRED)


def reference(s, panel):
    if panel == "third":
        return e.third_file(s.base, s.PARENT)
    if panel != "independent":
        raise ValueError("Unknown panel")
    return (
        port.marker(s.PARENT, panel)
        if s.width == w.SMALL.width
        else h.u.marker("parent")
    )


def marker(s, k, panel):
    if panel not in PANELS or k not in (*s.ARMS, s.reset):
        raise ValueError("Unregistered intervention")
    return s.ROOT / (k + "-" + panel + ".json")


def setup(s, k, panel):
    marker(s, k, panel)
    rec = w.p.parent(s.base) if k == s.reset else s.records()["files"][k]
    base = h.fin.config("parent", "direct")
    base.pop("tokens")
    return {
        **base,
        "cases": h.PIN if panel == "third" else h.u.PIN,
        "arm": k,
        "model": rec["model"],
        "adapter": rec["sha256"],
        "study": "pairs-" + panel,
    }


def baseline(s, panel):
    if panel == "third":
        return e.third_checked(s.base, s.PARENT)
    if s.width == w.SMALL.width:
        port.checked(s.PARENT, panel)
    else:
        h.u.checked("parent")
    return h.metrics(panel, read(reference(s, panel))["data"]["replies"])


def verify(s, k, panel, file=None):
    doc = read(file or marker(s, k, panel))
    data = doc["data"]
    if (
        doc["config"] != setup(s, k, panel)
        or doc["digest"] != digest(data)
        or not 0 < data["seconds"] < float("inf")
    ):
        raise ValueError("Different generation")
    h.fin.station.validate_buffers(data["buffers"])
    if k == s.reset:
        baseline(s, panel)
        if data["replies"] != read(reference(s, panel))["data"]["replies"]:
            raise ValueError("Restored model did not repeat")
    return h.metrics(panel, data["replies"])


def run(s, k, panel):
    dest = marker(s, k, panel)
    cfg = setup(s, k, panel)
    files = w.p.files(s.width) if k == s.reset else (s.model(k), s.path(k))
    data = h.fin.student(cfg, dest, h.cases(panel), files)
    tmp = dest.with_suffix(".pending")
    write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    hits, groups = verify(s, k, panel, tmp)
    tmp.replace(dest)
    print(k, panel, len(hits), len(groups), flush=True)


def job(s, k, panel):
    from campaign import Work

    deps = [PRED, s.DONE, reference(s, panel)]
    if k == s.reset:
        deps.extend(marker(s, key, panel) for key in s.ARMS)
    if panel == "third":
        deps.append(marker(s, k, "independent"))
    return Work(
        "vote-gates-" + panel + "-" + k,
        marker(s, k, panel),
        (*d.pos.job().command[:-1], "rule_vote_product_trial.py", s.width, k, panel),
        tuple(deps),
    )


def prepare_jobs():
    from campaign import Work

    yield from factors.jobs()
    yield Work(
        "vote-gates-export",
        w.DONE,
        ("./torch-run", "rule_vote_product_write.py"),
        (factors.DONE, w.p.DONE),
    )
    yield Work(
        "vote-gates-round",
        PRED,
        ("./torch-run", "rule_vote_product_trial.py", "quantify"),
        (w.DONE, factors.DONE),
    )


def early_jobs():
    import rule_anchor_trial as trial

    yield from prepare_jobs()
    for i in (0, 3, 1, 2, 4, 5):
        for s in w.STUDIES:
            yield job(s, s.ARMS[i], "independent")
    for s in w.STUDIES:
        yield job(s, s.reset, "independent")
    # Check the final layer on autonomous searches immediately, then repeat
    # on the changed template as soon as its matched batched baseline exists.
    for s in w.STUDIES:
        for k, site in s.mapping.items():
            if site == (25, 1):
                yield trial.job(k, "direct")
                yield job(s, k, "third")


def extra_jobs():
    import rule_anchor_trial as trial

    for s in w.STUDIES:
        for k in (*s.ARMS, s.reset):
            if s.mapping.get(k) == (25, 1):
                continue
            yield job(s, k, "third")
            yield trial.job(k, "direct")
    for s in w.STUDIES:
        for k in (*s.ARMS, s.reset):
            yield trial.job(k, "year")
        for panel in ("fresh", "locked"):
            for k in s.ARMS:
                yield trial.job(k, panel)


if __name__ == "__main__":
    if sys.argv[1] == "quantify":
        quantify()
    else:
        width, key, panel = sys.argv[1:]
        import rule_vote_conditional as cond

        (study,) = (
            s
            for s in (*w.STUDIES, *cond.STUDIES)
            if width == s.width and key in (*s.ARMS, s.reset)
        )
        run(study, key, panel)
