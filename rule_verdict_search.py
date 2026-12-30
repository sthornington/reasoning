"""Do the readout diagnostics hold on the actual two-catalog search histories?"""

import os

import rule_verdict_audit as audit
import rule_verdict_fit as f
from followups import row
from inquiry import write
from route_revision import report_identifiers
from skills_probe import digest
from width_study import read

v = f.v
RAW = f.ROOT / "search-prompts.json"
IDS = f.ROOT / "search-ids.json"
DONE = f.ROOT / "search-results.json"
VOTE = {"YES": v.YES, "NO": v.NO}


def material():
    g = audit.pairs.g
    pairs = {}
    with report_identifiers():
        panels = audit.pairs.errors.panels("direct")
        results = audit.measure(v.PARENT, panels)[audit.pairs.FIELDS[0]][1]
        original = read(audit.t.marker(v.PARENT, "direct"))["data"]
        for i, ((items, book, cat), engine, key) in enumerate(
            zip(panels, (g.t.task, g), ("first", "second"), strict=True)
        ):
            for q, item in zip(items, original[key]["rows"], strict=True):
                if q["need"] == "read":
                    continue
                uid = ("Search " + "AB"[i], q["name"], q["condition"])
                group = results[uid]
                if not group:
                    continue
                actions = item["actions"]
                vote = audit.supported(q, actions, cat)
                history = [a[:2] for a in actions[:-1]]
                system, user = engine.render(q, history, cat, book)
                gold = audit.e.target(q, cat)
                pairs.setdefault(uid, {})[gold] = {
                    "system": system,
                    "user": user,
                    "gold": gold,
                    "original": VOTE[vote],
                    "group": group,
                }
    if audit.summarize(results, results) != [76, 52, 23, 0, 1] or len(pairs) != 76:
        raise ValueError("Changed supported pairs")
    data = []
    for pair in pairs.values():
        a, b = pair["YES"], pair["NO"]
        if (
            a["system"] != b["system"]
            or a["user"].splitlines()[1:] != b["user"].splitlines()[1:]
        ):
            raise ValueError("Evidence differs within pair")
        data.extend((a, b))
    return data


def prepare():
    from transformers import AutoTokenizer

    live = v.p.q.ex.live
    tok = AutoTokenizer.from_pretrained(
        live.LAB / live.STUDENTS["core"] / "model",
        local_files_only=True,
        fix_mistral_regex=True,
    )
    data = read(RAW)
    ids = []
    for rec in data:
        x, y = v.lessons.m.nt.transfer.encode(tok, rec)
        if (
            y[0] != VOTE[rec["gold"]]
            or not 4 < len(x) <= 512
            or x[-4:] != [34, 35, 6566, 1058]
        ):
            raise ValueError("Invalid token sequence")
        ids.append(x)
    if len({tuple(x) for x in ids}) != 152:
        raise ValueError("Duplicate request")
    write(IDS, {"ids": ids, "raw": digest(data)})
    print("Verified searches", len(ids), digest(ids), flush=True)


TRACE = f.ROOT / "search.bin"
STAMP = TRACE.with_suffix(".json")
RAW_PIN = "c35fa6c0ae5f567d732c8e1e7d0420aa5d9eaa3d2cc3a641bbacc400d9bf49f1"
IDS_PIN = "6eff875e6ad4a29ce45692a9f45966144b1f17989169949db43677969099f3fb"


def inputs():
    data = read(RAW)
    doc = read(IDS)
    if (
        digest(data) != RAW_PIN
        or doc["raw"] != RAW_PIN
        or digest(doc["ids"]) != IDS_PIN
    ):
        raise ValueError("Changed history or encoding")
    return [
        (r["group"], "search", x, VOTE[r["gold"]])
        for r, x in zip(data, doc["ids"], strict=True)
    ]


def parent():
    from memory_watch import GIB, available

    if available() < 28 * GIB or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Need CPU and headroom")
    if digest(material()) != RAW_PIN:
        raise ValueError("Search records changed")
    doc = read(f.RESULT)
    f.checked(doc)
    cfg = f.identity()
    if cfg != doc["physical"]["identity"]:
        raise ValueError("Readout or model changed")
    rows = inputs()
    print("Verified 152 actual verdict prompts", flush=True)
    value = v.capture(v.BASE, "search", rows)
    if cfg != f.identity() or rows != inputs():
        raise ValueError("Changed measurement")
    write(STAMP, {"identity": cfg, "fingerprint": value, "ids": IDS_PIN})
    print("Complete search trace", flush=True)


def centered(scores):
    if len(scores) % 2:
        raise ValueError("Need complete pairs")
    adjusted = []
    for i in range(0, len(scores), 2):
        a, b = scores[i : i + 2]
        change = -(f.margin(a) + f.margin(b)) / 4
        for x, y, t, c in (a, b):
            adjusted.append([x + change, y - change, t, c])
    return adjusted


def summarize(records, scores):
    groups = {"right": [], "yes": [], "reversed": []}
    for a, b in zip(range(0, len(records), 2), range(1, len(records), 2), strict=True):
        u, w = records[a], records[b]
        if (u["gold"], w["gold"]) != ("YES", "NO") or u["group"] != w["group"]:
            raise ValueError("Wrong pairing")
        groups[u["group"]].append(a)
    if any(len(values) != len(records) for values in scores.values()):
        raise ValueError("Missing scores")
    rows = []
    parent = scores["parent"]
    for group, indices in groups.items():
        agree = sum(
            all(f.winner(parent[i]) == records[i]["original"] for i in (j, j + 1))
            for j in indices
        )
        controls = {}
        for name, values in {**scores, "ideal": centered(parent)}.items():
            wins = {
                j
                for j in indices
                if (f.winner(values[j]), f.winner(values[j + 1])) == (v.YES, v.NO)
            }
            controls[name] = wins
            ordered = sum(
                f.margin(values[j]) > f.margin(values[j + 1]) for j in indices
            )
            other = sum(
                any(f.winner(values[i]) not in VOTE.values() for i in (j, j + 1))
                for j in indices
            )
            base = controls["parent"]
            rows.append(
                (
                    group,
                    len(indices),
                    agree,
                    name,
                    ordered,
                    len(wins),
                    other,
                    len(wins - base),
                    len(base - wins),
                )
            )
    return rows


def score():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Use CPU")
    cfg = read(STAMP)
    _, physical = f.read_source()
    if (
        cfg
        != {
            "identity": physical["identity"],
            "fingerprint": f.checksum(TRACE),
            "ids": IDS_PIN,
        }
        or TRACE.stat().st_size != len(inputs()) * f.CAPTURE.size
    ):
        raise ValueError("Unverified trace")
    n = len(inputs())
    scores = {"parent": [list(r[-4:]) for r in f.capture_rows(TRACE, n)]}
    peak = f.verify(f.replay(v.BASE, n, TRACE), scores["parent"])
    for name in f.DIRECTIONS:
        scores[name] = [list(s) for s in f.replay(f.ROOT / (name + ".gguf"), n, TRACE)]
    doc = {
        "config": cfg,
        "scores": scores,
        "digest": digest(scores),
        "peak": peak,
        "files": physical["files"],
    }
    stats = checked(doc)
    write(DONE, doc)
    print("Verified CPU search replay", stats, flush=True)


def checked(doc):
    inputs()
    cfg = doc["config"]
    data = doc["scores"]
    physical = read(f.RESULT)["physical"]
    if (
        cfg != read(STAMP)
        or cfg["identity"] != physical["identity"]
        or cfg["fingerprint"] != f.checksum(TRACE)
        or cfg["ids"] != IDS_PIN
        or physical["files"] != doc["files"]
        or not 0 <= doc["peak"] <= 1e-5
        or digest(data) != doc["digest"]
        or list(data) != ["parent", *f.DIRECTIONS]
        or data["parent"]
        != [list(x[-4:]) for x in f.capture_rows(TRACE, len(inputs()))]
    ):
        raise ValueError("Changed search replay")
    return summarize(read(RAW), data)


def report():
    if not DONE.exists():
        return []
    doc = read(DONE)
    rows = checked(doc)
    raw = read(RAW)
    scores = doc["scores"]["parent"]
    matched = [f.winner(s) == q["original"] for s, q in zip(scores, raw, strict=True)]
    subset = [
        i
        for i in range(0, len(raw), 2)
        if raw[i]["group"] == "yes" and all(matched[i : i + 2])
    ]
    ordered = sum(f.margin(scores[i]) > f.margin(scores[i + 1]) for i in subset)
    return [
        "### Did the actual missed searches contain a usable distinction?",
        "",
        "The [retrospective replay](ACTIVATIONS.md#is-the-final-score-already-ordered-on-the-actual-missed-searches) reuses the 76 search pairs where Low called and cited both sources correctly. Each row is grouped by the GPU verdicts. Right solved both, Yes said YES twice and Reversed missed both. Agreement requires the unedited CPU model to reproduce both GPU verdict tokens. Every pair remains in the analysis. Gains and losses use the unedited CPU model as reference.",
        "",
        "Ordered means the YES minus NO score is larger on the YES question. Both requires the correct first token twice. Other counts pairs with a different token winning on at least one side. Ideal uses both questions at once. Center and Reverse use frozen scales fitted on the earlier panel. No calls or citations are regenerated here.",
        "",
        "| Original | Pairs | CPU agreement | Change | Ordered | Both | Other | Gained | Lost |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|",
        *(row(*r) for r in rows),
        "",
        f"The CPU reproduced {sum(matched)} of {len(raw)} individual GPU verdict tokens. Among the {len(subset)} repeated YES pairs where both tokens matched, {ordered} ranked the questions correctly. The [crossed measurement test](ACTIVATIONS.md#does-the-readout-react-to-evidence-or-just-the-wording) changes the evidence as well as the question.",
        "",
    ]


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["prepare"]:
        prepare()
    elif sys.argv[1:] == ["material"]:
        write(RAW, material())
    elif sys.argv[1:] == ["measure"]:
        parent()
        score()
    elif sys.argv[1:] == ["score"]:
        score()
    else:
        raise SystemExit("Use material, prepare, measure or score.")
