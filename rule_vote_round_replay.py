"""Check score preservation on three older CPU captures with exact native dot products."""

import rule_verdict_grid as g
import rule_verdict_search as s
import rule_vote_bits_replay as a
import rule_vote_round as r
from binding_portable import checksum
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

p, v = a.p, a.v
DONE = r.ROOT / "audit.json"
BATCH = r.ROOT / "audit.bin"
ORDER = (v.PARENT, v.GUIDED, *r.ARMS)


def inputs():
    rows = p.cpu.inputs() + g.inputs() + s.inputs()
    training = {tuple(x) for _, _, x, _ in p.w.tr.cross.inputs()[:216]}
    training.update(tuple(x) for x, y in p.w.inputs()[:108])
    tokens = {tuple(x) for _, _, x, y in rows}
    if len(tokens) != 512 or len(rows) != 512 or tokens & training:
        raise ValueError("Wrong test set or training overlap")
    return rows


def config():
    base = read(p.native.BASE.with_suffix(".json"))
    grid = g.validate_trace()
    search = read(s.STAMP)
    traces = [checksum(f) for f in (p.native.BASE, g.TRACE, s.TRACE)]
    if (
        base["config"] != grid["identity"]["config"]
        or grid["identity"] != search["identity"]
        or search["ids"] != s.IDS_PIN
        or traces != [base["fingerprint"], grid["trace"], search["fingerprint"]]
    ):
        raise ValueError("Different capture")
    return {
        "fit": read(r.DONE)["digest"],
        "traces": traces,
        "panel": digest(inputs()),
        "binary": a.binary(),
    }


def original():
    return b"".join(f.read_bytes() for f in (p.native.BASE, g.TRACE, s.TRACE))


def checked(file=None):
    doc = read(file or DONE)
    data = doc["data"]
    if (
        doc["config"] != config()
        or digest(data) != doc["digest"]
        or set(data) != set(ORDER)
    ):
        raise ValueError("Different verification")
    p.native.verify(
        data[v.PARENT], [x[-4:] for x in p.native.CAPTURE.iter_unpack(original())]
    )
    if any(len(x) != 512 for x in data.values()):
        raise ValueError("Short projection")
    return {k: [p.native.winner(x) for x in data[k]] for k in ORDER}


def run():
    a.build()
    result = r.records()
    cfg = config()
    BATCH.write_bytes(original())
    data = {}
    for k in ORDER:
        if k == v.PARENT:
            path, info = v.s.model(k), v.s.records()["files"][k]
        elif k == v.GUIDED:
            path, info = v.model(k), v.records()["files"][k]
        else:
            path, info = r.model(k), result["files"][k]
        if checksum(path) != info["model"]:
            raise ValueError("Invalid deployment")
        data[k] = a.replay(path, BATCH, 512, 6 if k == v.PARENT else 3)
        print("Projected", k, flush=True)
    tmp = DONE.with_suffix(".pending")
    write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    checked(tmp)
    tmp.replace(DONE)


def summary():
    data = checked()
    labels = [y for a, b, x, y in inputs()]
    base = data[v.PARENT]
    sets = {
        "Earlier verdicts": set(range(144))
        - set(range(24, 48))
        - set(range(72, 96))
        - set(range(120, 144)),
        "Requested tool": {i for i, y in enumerate(labels) if y in (19267, 1488)},
        "Threshold grid": set(range(144, 360)),
        "After searches": set(range(360, 512)),
    }
    if (
        set.union(*sets.values()) != set(range(512))
        or sum(map(len, sets.values())) != 512
    ):
        raise ValueError("Missing subgroup")
    for title, group in sets.items():
        correct = {i for i in group if base[i] == labels[i]}
        for key, tokens in data.items():
            now = {i for i in group if tokens[i] == labels[i]}
            yield (
                title,
                key,
                len(group),
                len(now),
                len(now - correct),
                len(correct - now),
                sum(tokens[i] != base[i] for i in group),
                sum((base[i], tokens[i]) == (19267, 1488) for i in group),
                sum((base[i], tokens[i]) == (1488, 19267) for i in group),
            )


def report():
    if not r.DONE.exists():
        return []
    doc = r.records()
    stats = doc["fit"]
    energy = stats["energy"]
    lines = [
        "### Can three-bit codes preserve the original vocabulary scores?",
        "",
        f"The [coordinate edit](ACTIVATIONS.md#can-the-same-three-bit-codes-protect-vocabulary-scores) moved {stats['counts'][1]:,} of the existing codes in {stats['counts'][0]:,} vocabulary rows. Both files still occupy {doc['files'][r.ARMS[0]]['bytes']:,} bytes with the adapter and store {doc['files'][r.ARMS[0]]['parameters']:,} parameters. The sixteen fitted directions account for {stats['fraction']:.2%} of squared activation magnitude on the training states.",
        "",
        "The second column measures squared score error restricted to those directions. The third measures ordinary squared weight difference from six-bit values. The last measures squared movement from the original three-bit table.",
        "",
        "| File | Direction error | Weight error | Movement |",
        "|---|---:|---:|---:|",
        *(
            row(k, *(f"{v:.5f}" for v in z))
            for k, z in zip(ORDER[1:], energy, strict=True)
        ),
        "",
        "We reopened the files and evaluated every vocabulary row using floating point dot products on the previous student’s final states. Relative error is the norm of the score differences divided by the original score norm. Peak is the average largest absolute error per question. Changed counts changes to the original winning token. No prompt passes through the altered model in this calculation.",
        "",
        "| File | States | Count | Relative error | Peak | Changed |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for k in ORDER[1:]:
        for n, label, (err, peak, flips) in zip(
            (216, 108, 216, 108),
            ("Fit verdict", "Fit request", "Held verdict", "Held request"),
            doc["scores"][k],
            strict=True,
        ):
            lines.append(row(k, label, n, f"{err:.3%}", f"{peak:.4f}", flips))
    lines.append("")
    if DONE.is_file():
        lines.extend(
            [
                "We also checked three earlier sets of CPU captures. All 512 prompts differ from the 324 used for the fit. The reference is the original six-bit output table at the frozen state. Native CPU dot products must reproduce the previously recorded winning token and competitor, and match scores within 0.00001. A correct first token alone cannot establish a correct completed answer or search.",
                "",
                "| Condition | Table | Questions | Correct | Gained | Lost | Changed | Facts to web | Web to facts |",
                "|---|---|" + "---:|" * 7,
                *(row(*record) for record in summary()),
                "",
            ]
        )
    return lines


if __name__ == "__main__":
    run()
    print(*summary(), sep="\n")
