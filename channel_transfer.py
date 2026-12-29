"""Carry the same teacher-trained edits across independently packed channel sets."""

import hashlib
import math

import channel_source as s
import evidence_gain as e
import trained_order
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

j, m = s.j, s.m
BASE, DONOR = j.BASE, e.COMMON
TARGETS = {"joint": j.JOINT, "fixed": s.FIXED}
ALIGNED = tuple(k for k in m.TRANSFER if k.endswith("-aligned"))
METHODS = ("aligned", "codes", "shuffle", "norm")
SEED = 833271
DONE = j.ROOT / "channel-transfer.json"


def key(layout, method):
    name = f"remap-{layout}-{method}"
    if name not in m.TRANSFER:
        raise ValueError("Unknown transfer")
    return name


@trained_order.source_snapshot()
def config():
    files = {**j.checked()["files"], **s.checked()["files"]}
    # Verifying the donor recursively checks both sites against their source
    # experiments. Use the verified manifests to avoid two further tree walks.
    donor = e.checked()["files"][DONOR]
    layers = sorted(
        set(read(e.w.DONE)["config"]["sites"][e.PARENT])
        | set(read(e.w.e.prefix.DONE)["config"]["sites"][e.w.SOURCE])
    )
    src = (BASE, *TARGETS.values())
    if any(
        any(files[k][f] != donor[f] for f in ("widths", "parameters", "bytes"))
        for k in src
    ):
        raise ValueError("Different physical budgets")
    indices = {k: files[k]["indices"] for k in src}
    return {
        "version": 1,
        "seed": SEED,
        "layers": layers,
        "sites": digest(indices),
        "donor": donor,
        "sources": {k: files[k]["sha256"] for k in src},
        "methods": list(METHODS),
    }, indices


def remap(before, after, target, original_ids, new_ids, seed):
    """Keep only shared locations with room for either direction of the same step."""
    import torch

    source, scale = before
    learned, scale2 = after
    codes, steps = target
    n = len(new_ids)
    if (
        len(set(original_ids)) != n
        or len(original_ids) != n
        or len(set(new_ids)) != n
        or source.ndim != 2
        or source.size(1) != n
        or any(v.shape != source.shape for v in (learned, codes, steps, scale))
        or not torch.equal(scale, scale2)
        or not torch.isfinite(scale).all()
        or not torch.isfinite(steps).all()
    ):
        raise ValueError("Changed scales or ambiguous channels")
    lookup = {u: i for i, u in enumerate(new_ids)}
    mapping = torch.tensor([lookup.get(u, -1) for u in original_ids])
    r, c = torch.where(source != learned)
    dest = mapping[c]
    shared = dest >= 0
    raw = learned[r, c] - source[r, c]
    if not len(r) or raw.abs().max() > 2 or (scale[r, c] == 0).any():
        raise ValueError("Unexpected donor update")
    old = codes[r, dest]
    valid = (
        shared
        & (steps[r, dest] != 0)
        & (old - raw.abs() >= -4)
        & (old + raw.abs() <= 3)
    )
    info = {"donor": len(r), "shared": int(shared.sum()), "kept": int(valid.sum())}
    r, c, dest, raw = [item[valid] for item in (r, c, dest, raw)]
    if not len(r):
        raise ValueError("No shared reversible change")
    d = steps[r, dest].double()
    intended = scale[r, c].double() * raw
    aligned = (raw.abs() * (intended * d).sign()).to(raw)
    flips = torch.randint(2, (len(raw),), generator=torch.Generator().manual_seed(seed))
    shuffled = aligned * (2 * flips - 1).to(raw)
    info.update(
        moved=int((dest != c).sum()),
        reversed=int((aligned != raw).sum()),
        energy=float((aligned * d).square().sum()),
        donor_energy=float(intended.square().sum()),
    )
    variants = {}
    for k, v in (("aligned", aligned), ("codes", raw), ("shuffle", shuffled)):
        changed = codes.clone()
        changed[r, dest] += v
        actual = d * (changed[r, dest] - codes[r, dest])
        if not torch.equal(actual.abs(), (aligned * d).abs()) or (
            k == "aligned" and not (actual * intended > 0).all()
        ):
            raise ValueError("Changed support or direction")
        info[k] = float((actual * intended).sum())
        variants[k] = changed
    return variants, info


def write_file(parent, dest, chunks):
    """Hash expected contents while streaming. Check the closed file independently."""
    if parent == dest or not chunks:
        raise ValueError("Invalid transfer destination")
    tmp = dest.with_suffix(".partial")
    expected = hashlib.sha256()
    with parent.open("rb") as src, tmp.open("wb") as out:

        def put(data):
            if out.write(data) != len(data):
                raise ValueError("Short transfer write")
            expected.update(data)

        def advance(end):
            while src.tell() < end:
                block = src.read(min(2**22, end - src.tell()))
                if not block:
                    raise ValueError("Truncated parent")
                put(block)

        size = parent.stat().st_size
        for pos, data in sorted(chunks.items()):
            if not data or pos < src.tell() or pos + len(data) > size:
                raise ValueError("Overlapping or out-of-range replacement")
            advance(pos)
            src.seek(len(data), 1)
            put(data)
        advance(size)
    if tmp.stat().st_size != size or m.checksum(tmp) != expected.hexdigest():
        raise ValueError("Failed readback")
    tmp.replace(dest)
    return expected.hexdigest()


def export(gg, cfg, indices):
    import numpy as np
    import torch

    import code_fit as codec
    from precision_patch import dimensions

    readers = {k: gg.GGUFReader(str(m.path(k))) for k in (*indices, DONOR)}
    tensors = {k: {t.name: t for t in v.tensors} for k, v in readers.items()}
    norm = {k: e.norm_tensor(reader) for k, reader in readers.items()}
    expected = {m.f.o.names(i)[2] for i in cfg["layers"]} | {e.NAME}
    if (
        tensors[BASE].keys() != tensors[DONOR].keys()
        or {
            n
            for n, t in tensors[BASE].items()
            if not np.array_equal(t.data, tensors[DONOR][n].data)
        }
        != expected
        or any(not np.array_equal(norm[k].data, norm[BASE].data) for k in indices)
    ):
        raise ValueError("Wrong donor tensors or incompatible normalization")

    def decode(k, i):
        tensor = tensors[k][m.f.o.names(i)[2]]
        if tensor.tensor_type.name != "Q3_K" or dimensions(tensor) != (
            j.WIDTH,
            m.f.HIDDEN,
            1,
            1,
        ):
            raise ValueError("Unexpected down projection")
        raw = torch.from_numpy(tensor.data.reshape(m.f.HIDDEN, -1).copy())
        pair = codec.unpack(raw)
        if not torch.equal(codec.repack(raw, pair[0]), raw):
            raise ValueError("Cannot reproduce original packing")
        return tensor.data_offset, raw, pair

    edits = {
        key(layout, method): {norm[p].data_offset: norm[DONOR].data.tobytes()}
        for layout, p in TARGETS.items()
        for method in METHODS
    }
    stats = {k: {} for k in TARGETS}
    for i in cfg["layers"]:
        before, after = (decode(k, i)[2] for k in (BASE, DONOR))
        for layout, p in TARGETS.items():
            offset, raw, dest = decode(p, i)
            changes, stats[layout][str(i)] = remap(
                before, after, dest, indices[BASE][i], indices[p][i], SEED + i
            )
            for method, levels in changes.items():
                packed = codec.repack(raw, levels)
                codes, step = codec.unpack(packed)
                if (
                    not torch.equal(codes, levels)
                    or not torch.equal(step, dest[1])
                    or not torch.equal(codec.repack(packed, dest[0]), raw)
                ):
                    raise ValueError("Code readback or rollback failed")
                edits[key(layout, method)][offset] = packed.numpy().tobytes()
        print("Remapped layer", i, flush=True)

    files = {}
    for layout, p in TARGETS.items():
        for method in METHODS:
            k = key(layout, method)
            chunks = edits.pop(k)
            sha = write_file(m.path(p), m.path(k), chunks)
            restored = {v.data_offset: v for v in gg.GGUFReader(str(m.path(k))).tensors}
            if any(restored[a].data.tobytes() != v for a, v in chunks.items()):
                raise ValueError("Missing stored changes")
            files[k] = {**cfg["donor"], "sha256": sha}
            print("Verified", k, flush=True)
    return {"files": files, "stats": stats}


def validate(cfg, data):
    files = data["files"]
    if set(files) != set(m.TRANSFER) or set(data["stats"]) != set(TARGETS):
        raise ValueError("Incomplete transfer")
    hashes = {*cfg["sources"].values(), cfg["donor"]["sha256"]}
    for k, v in files.items():
        sha = v["sha256"]
        if (
            len(sha) != 64
            or sha in hashes
            or v != {**cfg["donor"], "sha256": sha}
            or m.path(k).stat().st_size != v["bytes"]
        ):
            raise ValueError("Repeated file or budget mismatch")
        hashes.add(sha)
    for stats in data["stats"].values():
        if set(stats) != set(map(str, cfg["layers"])):
            raise ValueError("Missing layer")
        for v in stats.values():
            if not (
                0 < v["kept"] <= v["shared"] <= v["donor"] <= 2 * m.f.HIDDEN
                and 0 <= v["moved"] <= v["kept"]
                and 0 <= v["reversed"] <= v["kept"]
                and 0 < v["energy"] < math.inf
                and 0 < v["donor_energy"] < math.inf
                and 0 < v["aligned"] < math.inf
                and all(abs(v[k]) <= v["aligned"] + 1e-10 for k in ("codes", "shuffle"))
            ):
                raise ValueError("Invalid transfer measurements")


def checked():
    cfg, _ = config()
    doc = read(DONE)
    if cfg != doc["config"] or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Source or transfer changed")
    validate(cfg, doc["data"])
    return doc["data"]


def job():
    from campaign import Work

    return Work(
        "channel-transfer",
        DONE,
        ("./torch-run", "channel_transfer.py"),
        (j.DONE, s.DONE, e.DONE),
    )


def run():
    import torch

    import bit_tensors

    torch.set_num_threads(2)
    cfg, idx = config()

    def verify():
        for k, sha in {**cfg["sources"], DONOR: cfg["donor"]["sha256"]}.items():
            if m.checksum(m.path(k)) != sha:
                raise ValueError("Modified transfer input")

    verify()
    data = export(bit_tensors.library(), cfg, idx)
    verify()
    if config()[0] != cfg:
        raise ValueError("Transfer input changed")
    validate(cfg, data)
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    checked()


def summary(stats):
    def total(k):
        return sum(d[k] for d in stats.values())

    norm = math.sqrt(total("energy") * total("donor_energy"))
    return [
        *(total(k) for k in ("donor", "shared", "kept", "moved", "reversed")),
        *(f"{total(k) / norm:.4f}" for k in METHODS[:3]),
    ]


def report():
    if not DONE.exists():
        return []
    data = checked()
    return [
        "### Can the same search edits move to different channel selections?",
        "",
        "The [transfer](ACTIVATIONS.md#can-a-search-edit-follow-a-channel-after-repacking) uses the common 2.39B donor and two 2.39B recipients. Shared counts nonzero donor changes whose channel survives. Kept also requires both signs to fit the new quantizer. Of those, Moved counts different column indices and Reversed counts changes whose physical sign would flip with the literal code. Cosines compare actual decoded changes with the donor in the shared, editable coordinates. The final normalization is identical for all interventions and excluded from these cosines.",
        "",
        "| Recipient | Donor | Shared | Kept | Moved | Reversed | Corrected cosine | Literal cosine | Random cosine |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *(
            row(m.ALL[k], *summary(data["stats"][layout]))
            for layout, k in TARGETS.items()
        ),
        "",
        "For each recipient the three sign treatments modify the same entries by the same absolute amount. Norm only leaves every projection untouched. The [search and reading tests](reports/cognition.md#can-the-smaller-physical-files-still-use-tools) and [reasoning and games](reports/cognition.md#did-the-smaller-physical-files-retain-reasoning-and-games) evaluate the exported files independently.",
        "",
    ]


def combined(scores):
    """Keep exhibit identity, direction and the source catalog in every comparison."""
    return [
        {
            (catalog, *entry)
            for catalog, field in (("first", left), ("second", right))
            for entry in scores[catalog][field]
        }
        for left, right in (
            ("tools", "minimal"),
            ("pairs", "pairs"),
            ("reading", "reading"),
        )
    ]


def outcome(needed, actions, win):
    """Assign exactly one outcome to each episode requiring evidence."""
    if not needed or not actions:
        raise ValueError("Missing search commands")
    if actions[:1] != needed[:1]:
        state = "first"
    elif actions[: len(needed)] != needed:
        state = "repeat" if actions[1:2] == actions[:1] else "second"
    elif len(actions) <= len(needed):
        raise ValueError("Missing final turn")
    elif actions[len(needed)][0] in ("web", "facts"):
        state = "extra"
    elif actions[len(needed)][0] != "answer":
        state = "invalid"
    else:
        return "win" if win else "answer"
    if win:
        raise ValueError("Search credited without minimal evidence")
    return state


def action_paths(panels, doc, wins, reads):
    import evidence_choice as evidence

    paths = {k: set() for k in ("calls", "right", "repeat", "extra")}
    stages = dict.fromkeys(
        ("first", "repeat", "second", "extra", "invalid", "answer", "win"), 0
    )
    months = {}
    for label, panel in panels.items():
        for q, record in zip(panel, doc[label]["rows"], strict=True):
            uid = label, q["name"], q["condition"], q["above"]
            if q["uid"] != record["uid"] or uid in months:
                raise ValueError("Unmatched search")
            months[uid] = q["month"]
            actions = record["actions"]
            start = actions[0][:2]
            if q["need"] != "read":
                needed = [[k, evidence.keys(q)[k]] for k in evidence.NEEDS[q["need"]]]
                stages[outcome(needed, [a[:2] for a in actions], uid in wins)] += 1
            if start[0] not in ("facts", "web"):
                continue
            if q["need"] == "read":
                paths["extra"].add(uid)
                continue
            paths["calls"].add(uid)
            first = evidence.NEEDS[q["need"]][0]
            if start == [first, evidence.keys(q)[first]]:
                paths["right"].add(uid)
                if len(actions) > 1 and actions[1][:2] == start:
                    paths["repeat"].add(uid)
    if (
        not wins <= paths["right"]
        or reads & paths["extra"]
        or not reads <= months.keys()
    ):
        raise ValueError("Mismatched command scores")
    return [len(v) for v in paths.values()], months, list(stages.values())


def compare_paths(treatment, control, months):
    import random

    gained, lost = treatment - control, control - treatment
    if not (treatment | control) <= months.keys():
        raise ValueError("Unknown month")
    delta = {k: 0 for k in sorted(set(months.values()))}
    for v in gained | lost:
        delta[months[v]] += 1 if v in gained else -1
    rng = random.Random(SEED)
    trials = sorted(
        sum(rng.choices(list(delta.values()), k=len(delta))) for _ in range(4000)
    )
    return [
        len(treatment & control),
        len(gained),
        len(lost),
        sum(delta.values()),
        sum(v > 0 for v in delta.values()),
        sum(v < 0 for v in delta.values()),
        f"{trials[100]:+d} to {trials[-101]:+d}",
    ]


def tool_table(deployments, mode):
    import channel_phase as phase
    import gate_trial as g

    if not DONE.exists() or DONOR not in deployments:
        return []
    teachers = {}
    for budget in g.t.MODE:
        teachers[budget] = combined(
            {
                "first": g.t.checked("teacher", budget, keep_reading=True)[0],
                "second": g.checked("teacher", budget)[0],
            }
        )
    search, pairs, reading = teachers["deliberating"]
    direct = teachers["direct"][0]
    donor = combined(deployments[DONOR][0])[0]
    rows, comparison, phases = [], [], []
    panels = {"first": g.t.task.panel(), "second": g.panel()}
    if len({q["month"] for group in panels.values() for q in group}) != 12:
        raise ValueError("Changed target months")
    retained = {}
    for k in (BASE, DONOR, *TARGETS.values(), *m.TRANSFER, *m.PHASE):
        if k not in deployments:
            continue
        wins, both, reads = combined(deployments[k][0])
        actions, months, stages = action_paths(panels, deployments[k][1], wins, reads)
        if (
            sum(stages) != 192
            or stages[-1] != len(wins)
            or sum(stages[1:]) != actions[1]
        ):
            raise ValueError("Inconsistent first failure")
        phases.append(row(m.ALL[k], *stages))
        retained[k] = search & wins
        rows.append(
            row(
                g.t.MODE[mode],
                m.ALL[k],
                *actions,
                len(wins),
                len(wins & donor),
                len(wins & direct),
                len(wins & search),
                len(search - wins),
                len(pairs & both),
                len(reading & reads),
            )
        )
    for layout, source in TARGETS.items():
        aligned = key(layout, "aligned")
        if aligned not in retained:
            continue
        for k in (source, DONOR, *(key(layout, v) for v in METHODS[1:])):
            if k in retained:
                comparison.append(
                    row(
                        m.ALL[aligned],
                        m.ALL[k],
                        *compare_paths(retained[aligned], retained[k], months),
                    )
                )
        chosen = phase.key(layout, "paired")
        if chosen in retained:
            for k in (
                aligned,
                phase.key(layout, "reverse"),
                phase.key(layout, "random"),
            ):
                if k in retained:
                    comparison.append(
                        row(
                            m.ALL[chosen],
                            m.ALL[k],
                            *compare_paths(retained[chosen], retained[k], months),
                        )
                    )
    return [
        "The [channel transfer](reports/cognition.md#can-the-same-search-edits-move-to-different-channel-selections) uses Common gain as the donor. Across 192 search cases, Calls counts valid first requests, Right requires the correct tool and argument, and Repeat counts the same request immediately after a correct one. Extra counts unnecessary initial calls on 48 reading controls. Search requires a minimal, grounded decision. Donor overlap uses the student’s token budget. The teacher columns follow the exact searches it completed at each budget. Missed, pairs and reading compare with the deliberating teacher. Each pair requires both inequalities. Short student rows show the gap between policies and models together.",
        "",
        row(
            "Student tokens",
            "File",
            "Calls",
            "Right",
            "Repeat",
            "Extra",
            "Search /192",
            f"Donor /{len(donor)}",
            f"Teacher 24 /{len(direct)}",
            f"Teacher 768 /{len(search)}",
            "Missed",
            f"Pairs /{len(pairs)}",
            f"Reading /{len(reading)}",
        ),
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        f"Each row partitions the 192 search episodes at {g.t.MODE[mode]} tokens per turn by the first departure from the shortest successful sequence. First includes immediate answers, timeouts and wrong calls. Repeated and Other second count failures when a second lookup was necessary. Excess counts another request after obtaining all required records in order. Invalid and Wrong answer require all the correct lookups first.",
        "",
        "| File | First | Repeated | Other second | Excess | Invalid | Wrong answer | Solved |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *phases,
        "",
        *phase.path_report(panels, deployments, g.t.MODE[mode]),
        *(
            [
                f"At {g.t.MODE[mode]} student tokens, compare the same successes of the deliberating teacher. Positive and negative count target months with a net gain or loss across both catalogs. The exploratory 95% interval resamples twelve target months as groups. The tasks share wording and distractors, limiting the interpretation of the interval.",
                "",
                "| Corrected file | Reference | Both | Gain | Loss | Net | Positive | Negative | 95% interval |",
                "|---|---|---:|---:|---:|---:|---:|---:|---|",
                *comparison,
                "",
            ]
            if comparison
            else []
        ),
    ]


if __name__ == "__main__":
    run()
