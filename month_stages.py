"""Locate paired losses along the saved path to the matched-actions cut."""

import itertools
import math

import month_depth as d
import month_trace as m
from binding_portable import checksum
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

z = m.z
parent = z.b.o
trained = parent.t
local = z.w.pg.base(24)
arms = ("3B", "Trained", "Packed", "Organized", "Cut", "Exchanges")
marker = d.marker("student").with_name("month-stages.json")


def config():
    plain = trained.checked("plain")
    sorted_file = parent.checked(z.b.SOURCE)
    cut = z.t.checked(local)
    final = z.checked(m.SOURCE)
    if (
        not (
            plain["source"] == sorted_file["source"] == cut["source"] == final["source"]
        )
        or sorted_file["original"] != plain["sha256"]
        or len(sorted_file["sorted_layers"]) != 19
        or (plain["bytes"], plain["parameters"])
        != (sorted_file["bytes"], sorted_file["parameters"])
        or not (sorted_file["sha256"] == cut["parent"] == final["parent"])
        or final["local"] != cut["sha256"]
        or final["start"] != digest(cut["drop"])
        or sum(
            len(set(a) - set(b))
            for a, b in zip(cut["drop"], final["drop"], strict=True)
        )
        != 9
    ):
        raise ValueError("Wrong checkpoint lineage")
    return {
        "version": 1,
        "original": read(d.marker("student"))["digest"],
        "trained": plain["source"],
        "files": [a["sha256"] for a in (plain, sorted_file, cut, final)],
        "input": m.TOKENS,
        "reference": read(m.marker(m.SOURCE))["digest"],
        "sites": d.SOURCE,
    }


def measure(engine):
    data = {}
    for p in m.PANELS:
        batch = m.inputs(engine.tok, p)
        if digest([x.tolist() for x in batch]) != m.TOKENS[p]:
            raise ValueError("Changed inputs")
        raw = m.readout(engine, batch, record_foil=True)
        entry = {"raw": raw}
        for site in d.SOURCE:
            with m.swap(m.module(engine, site), batch[1], 1):
                entry[site] = m.readout(engine, batch)
        if m.readout(engine, batch, record_foil=True) != raw:
            raise ValueError("Restoring activation failed")
        data[p] = entry
    return data


def validate(entry):
    if set(entry) != {"raw", *d.SOURCE}:
        raise ValueError("Unplanned site")
    for value in entry.values():
        if (
            len(value["margin"]) != 48
            or len(value["correct"]) != 48
            or len(value["pair"]) != 64
            or any(
                not math.isfinite(x) or type(hit) is not bool or (hit and x < 0)
                for x, hit in zip(value["margin"], value["correct"], strict=True)
            )
        ):
            raise ValueError("Invalid readout")
    raw = entry["raw"]
    if len(raw["foil"]) != 48 or any(
        type(foil) is not bool or (foil and (ok or margin > 0))
        for ok, foil, margin in zip(
            raw["correct"], raw["foil"], raw["margin"], strict=True
        )
    ):
        raise ValueError("Wrong distractor classifications")


def verify(doc, cfg):
    data = doc["data"]
    if doc["config"] != cfg or digest(data) != doc["digest"] or set(data) != set(arms):
        raise ValueError("Changed stage comparison")
    for stages in data.values():
        if set(stages) != set(m.PANELS):
            raise ValueError("Missing replication")
        for entry in stages.values():
            validate(entry)
    for name, reference in (
        ("3B", d.checked("student")),
        ("Exchanges", m.checked(m.SOURCE)),
    ):
        for panel, rec in reference.items():
            entry = data[name][panel]
            if any(entry["raw"][k] != v for k, v in rec["raw"].items()) or any(
                entry[site] != rec["scan"][site] for site in d.SOURCE
            ):
                raise ValueError("Endpoint did not reproduce")
    return data


def run():
    import torch

    import card_focus as f

    torch.set_num_threads(2)
    cfg = config()
    data = {}

    def score(name, engine):
        data[name] = measure(engine)
        print(name, "measured", flush=True)

    with torch.no_grad():
        engine = d.c.Student(role="student", direct=True)
        engine.model.requires_grad_(False)
        score("3B", engine)
        del engine
        torch.cuda.empty_cache()
        engine, fp = f.base.load_checked(trained.SOURCE)
        if fp != cfg["trained"]:
            raise ValueError("Wrong trained weights")
        engine.model.requires_grad_(False)
        score("Trained", engine)
        if f.fingerprint(engine.model) != fp:
            raise ValueError("Changed trained model")
        del engine
        torch.cuda.empty_cache()
        with f.deployed("distilled-plain") as (engine, _):
            score("Packed", engine)
        del engine
        torch.cuda.empty_cache()
        with f.deployed(z.b.SOURCE) as (engine, g):
            score("Organized", engine)
            for name, k, meta in (
                ("Cut", local, z.t.checked(local)),
                ("Exchanges", m.SOURCE, z.checked(m.SOURCE)),
            ):
                path = z.t.path(k)
                if checksum(path) != meta["sha256"]:
                    raise ValueError("Incorrect file")
                with z.w.decoded(engine, g, path, meta["drop"], True):
                    score(name, engine)
                if checksum(path) != meta["sha256"]:
                    raise ValueError("Changed file")
    doc = {"config": cfg, "data": data, "digest": digest(data)}
    verify(doc, config())
    write(marker, doc)
    verify(read(marker), cfg)


def job():
    from campaign import Work

    return Work(
        "month-stages",
        marker,
        ("./torch-run", "month_stages.py"),
        (
            d.marker("student"),
            m.marker(m.SOURCE),
            z.t.receipt(local),
            z.t.receipt(m.SOURCE),
        ),
    )


def peak(values):
    drops = [a - b for a, b in itertools.pairwise(values)]
    if max(drops) <= 0 or drops.count(max(drops)) > 1:
        return "None"
    return arms[1 + drops.index(max(drops))]


def report():
    if not marker.exists():
        return []
    data = verify(read(marker), config())
    rows, summary = [], []
    for p in m.PANELS:
        counts = []
        prior = data[arms[0]][p]["raw"]
        for label in arms:
            r = data[label][p]
            raw = r["raw"]
            clean = m.transitions(prior, raw, 0)
            other = m.transitions(prior, raw, 1)
            counts.append(other[1])
            late, early = [r[k] for k in d.SOURCE]
            rows.append(
                row(
                    p,
                    label,
                    *clean[1:],
                    *other[1:],
                    sum(raw["foil"][1::2]),
                    f"{z.average(raw['margin'][1::2]):+.3f}",
                    f"{m.effect(raw, late)[0]:+.3f}",
                    f"{m.effect(raw, early)[0]:+.3f}",
                    *m.transitions(raw, late, 1)[2:],
                )
            )
            prior = raw
        summary.append(f"{p} panel, {peak(counts)}")
    return [
        "### At what stage does the student start copying the wrong month?",
        "",
        "The [saved files](ACTIVATIONS.md#at-what-stage-does-the-student-start-copying-the-wrong-month) are ordered from the original checkpoint to the matched student. The largest net declines on distracted trials occurred at "
        + " and ".join(summary)
        + ". None denotes a tie or no decline.",
        "",
        "Each count is out of 24 with a supplied prefix. Gains and losses compare to the preceding row in the same panel. Copied requires the distractor token to win over the entire vocabulary. Margin measures the logit difference favoring the requested token on distracted prompts. Late and early give mean bidirectional swaps at layers 23 and 8. The last two columns count changes on distracted trials from supplying the clean late activation within that same model.",
        "",
        "| Panel | Stage | Clean | Gained | Lost | Distracted | Gained | Lost | Copied | Margin | Late | Early | Rescued | Spoiled |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


if __name__ == "__main__":
    run()
