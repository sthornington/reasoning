"""Capture next-action states and test relevance under single-token changes."""

import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_clutter_capture as cap
import dense_evidence_states as cases
from binding_portable import checksum
from followups import row

FILES = (cap.GUIDED, cap.PEAK, cap.WIDE)
REPLAY = [32 * i + i % 8 for i in range(24)]
FACT, WEB, YES, NO = (cases.WORDS[word][0] for word in ("FACT", "WEB", "YES", "NO"))
START = "**Does changing a single token change the next tool request?**"


def requests():
    prompts = [x for x, _ in cases.checked()]
    for x in prompts + [prompts[i] for i in REPLAY]:
        yield x, "-"


@cache
def capture(k):
    if k not in FILES:
        raise ValueError("Unexpected evidence deployment")
    study = cap.parent.isolated(cap)
    study.N, study.REPLAY = cases.N + len(REPLAY), REPLAY
    study.requests = requests
    study.cases = SimpleNamespace(ROOT=cases.ROOT, READY=cases.READY)
    stage = study.stage(k)
    # These single-position traces have no numerical targets. Replace the first
    # two digit probes with the two command openings before printing the ids.
    spot = "ids.push_back(llama_vocab_eos(vocab));"
    if stage.RUN.count(spot) != 1:
        raise ValueError("Changed vocabulary hook")
    stage.RUN = stage.RUN.replace(spot, spot + f" ids[4]={FACT}; ids[5]={WEB};")
    previous = stage.config

    def config(name):
        cfg, files = previous(name)
        return {**cfg, "evidence": checksum(Path(__file__))}, files

    stage.config = config
    return study


def checked(k):
    record = capture(k).check(k)
    tokens = record["tokens"]
    if tokens[:2] != [YES, NO] or tokens[4:6] != [FACT, WEB]:
        raise ValueError("Missing tool logits")
    return record


def metrics(rows, labels, contrast):
    if len(rows) != len(labels) or len(labels) != cases.HALF:
        raise ValueError("Wrong split")
    selected = [i for i in range(len(rows)) if bool(i & 16) == contrast]
    if len(selected) != 192:
        raise ValueError("Wrong context size")
    f = w = a = v = quad = get = finish = all8 = 0
    card = date = ignore = 0
    for i in selected:
        if labels[i] == FACT:
            f += int(rows[i] == FACT)
        elif labels[i] == WEB:
            w += int(rows[i] == WEB)
        elif labels[i] in (YES, NO):
            a += int(rows[i] in (YES, NO))
            v += int(rows[i] == labels[i])
        else:
            raise ValueError("Unexpected target")
        if i % 8:
            continue
        z = rows[i : i + 8]
        if labels[i : i + 3] != [FACT, FACT, WEB] or labels[i + 4] != WEB:
            raise ValueError("Action order changed")
        done = [x in (YES, NO) for x in z]
        ignore += int(z[0] == z[1] == FACT)
        card += int(z[0] == FACT and z[2] == WEB) + int(z[1] == FACT and done[3])
        date += int(z[2] == WEB and done[3]) + int(z[4] == WEB and done[5])
        initial = z[:3] == [FACT, FACT, WEB] and done[3]
        quad += int(initial)
        get += int(z[4] == WEB)
        stop = all(done[5:])
        finish += int(stop)
        all8 += int(initial and z[4] == WEB and stop)
    return [f, w, a, v, card, date, ignore, quad, get, finish, all8]


def report():
    rows = []
    for k in FILES:
        if not capture(k).stage(k).marker(k).is_file():
            continue
        doc = checked(k)
        v = [q[4] for q in doc["records"][: cases.N]]
        labels = [y for _, y in cases.checked()]
        for part, start in (("fit", 0), ("check", cases.HALF)):
            sl = slice(start, start + cases.HALF)
            for mode in (False, True):
                rows.append(
                    row(
                        k,
                        part,
                        "substitute" if mode else "omit",
                        *metrics(v[sl], labels[sl], mode),
                    )
                )
    if not rows:
        return []
    return [
        START
        + " [Vary card and observation availability](ACTIVATIONS.md#can-we-tell-a-needed-lookup-from-a-redundant-one). Omit removes missing records. Substitute supplies another name or date with every other token fixed. The two contexts use different question wording. Each split has twelve exhibits and both question directions. Only the leading token is counted. Answer accepts either YES or NO when a decision is due. Verdict requires the correct one.",
        "",
        "Name and Date each count pairs requiring both correct next actions. Ignore requires a card request irrespective of the report date when the relevant card is absent. Four requires all initial decisions. Next requires a web request after a card has arrived without a matching observation. Stop requires submitting answers on all three completed lookup histories. Eight requires all eight action types, without checking the verdict sign or later tokens.",
        "",
        "| Joint | Split | Context | FACT /48 | WEB /48 | Answer /96 | Verdict /96 | Name /48 | Date /48 | Ignore /24 | Four /24 | Next /24 | Stop /24 | Eight /24 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def jobs():
    from campaign import Work

    yield Work(
        "evidence-state-inputs",
        cases.READY,
        ("flock", ".local/action-fit.lock", "./run-block-cut", "--evidence-states"),
        (cases.base.source.INPUTS,),
    )
    for k in FILES:
        yield Work(
            "evidence-state-" + k,
            capture(k).stage(k).marker(k),
            (*cap.d.CMD[:-1], "dense_evidence_capture.py", k),
            (cases.READY, cap.stage(k).marker(k)),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        name = sys.argv[1]
        capture(name).stage(name).capture(name)
        checked(name)
        print("Verified card and observation states", name, flush=True)
