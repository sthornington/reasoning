"""Predict participant sets using only mentions on other panels, without answer labels."""

import rule_readout as probe
from inquiry import write
from skills_probe import digest
from width_study import read

r = probe.r
ROOT = probe.ROOT / "people"
DONE = ROOT / "sets.json"


def job():
    from campaign import Work

    return Work(
        "rule-people-inputs", DONE, ("./torch-run", "rule_people.py"), (probe.DONE,)
    )


def mask(ids):
    if len(ids) != 4 or len(set(ids)) != 4 or not 0 <= min(ids) <= max(ids) < 12:
        raise ValueError("Expected four different people")
    return sum(1 << int(j) for j in ids)


def people(panel):
    names = r.b.m.r.NAMES
    return [
        mask([names.index(v) for v in r.b.m.edit.f.names.roles(q.prompt)])
        for q in r.PANELS[panel].questions()
    ]


def config():
    info = read(probe.DONE)
    if info["digest"] != digest(info["data"]) or info["config"]["folds"] != probe.FOLDS:
        raise ValueError("Changed probe")
    return {
        "version": 1,
        "probe": digest(info),
        "states": {
            panel: read(r.marker(panel))["data"]["states"] for panel in probe.FOLDS
        },
    }


def validate(data):
    if set(data) != set(probe.FOLDS):
        raise ValueError("Missing masks")
    source = read(probe.DONE)["data"]
    for panel, items in data.items():
        if len(items) != 144 or not all(
            type(x) is int and 0 < x < 4096 and x.bit_count() == 4 for x in items
        ):
            raise ValueError("Expected 144 four-name masks")
        n = [(v & w).bit_count() for v, w in zip(items, people(panel), strict=True)]
        if [sum(n), n.count(4)] != source[panel]["after"]["mentions"]:
            raise ValueError("Probe replay disagrees")


def checked():
    doc = read(DONE)
    if doc["config"] != config() or doc["digest"] != digest(doc["data"]):
        raise ValueError("Changed predictions")
    validate(doc["data"])
    return doc["data"]


def run():
    import numpy as np

    from binding_portable import checksum

    cfg = config()
    x = {}
    y = {}
    for panel in probe.FOLDS:
        x[panel] = np.stack(probe.trace.activations(panel)["after"][0]).astype(
            np.float64
        )
        if checksum(r.states(panel)) != cfg["states"][panel]:
            raise ValueError("Changed inputs")
        membership = np.array(
            [[(bits >> i) & 1 for i in range(12)] for bits in people(panel)]
        )
        y[panel] = np.pad(membership, ((0, 0), (0, 24)))
    data = {}
    for panel, fit in probe.FOLDS.items():
        train = np.vstack([x[k] for k in fit])
        labels = np.vstack([y[k] for k in fit])
        scores = probe.regress(train, labels, x[panel])[0]
        data[panel] = [mask(v) for v in scores.argsort(axis=1)[:, -4:]]
    validate(data)
    if cfg != config():
        raise ValueError("Changed probes")
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    print("Verified four-person selections", len(checked()))


if __name__ == "__main__":
    run()
