"""Intervene on the current work position versus its earlier context at layer 22."""

import math
import sys
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import dense_scale_entry_confirm as confirm
import dense_scale_path_trial as trial
from binding_portable import checksum
from dense_channel_report import table
from followups import row
from skills_probe import digest
from width_study import read

tr, d, j, t = trial.d.tr, trial.d, trial.j, trial.t
x, e, tail, c = tr.x, tr.e, tr.x.t, tr.c
SCRIPT = Path(__file__)
ROOT = tr.ROOT / "boundary"
SETS = {"first": 32, "repeat": 31}
FILES = (x.FIT, d.MATCH)
STEPS = (0, 1, 4, 8, 16)
DIRECT = "direct"
LABELS = (*(str(i) for i in STEPS), DIRECT)
ARMS = tuple(m for m in tail.ORDER if m not in ("self", "reset"))
TITLE = "**What has to be restored to recover the next work token?**"


def marker(name):
    if name not in SETS:
        raise ValueError("Unknown panel")
    return ROOT / (name + ".json")


def study(name):
    marker(name)
    return t if name == "first" else confirm.study()


def aligned(pairs):
    if len(pairs) % 2:
        raise ValueError("Unmatched premise")
    out = []
    for left, right in zip(pairs[::2], pairs[1::2], strict=True):
        q, a = left
        p, b = right
        if (
            q.side != 0
            or p.side != 1
            or q.group != p.group
            or q.code != p.code
            or q.direction != p.direction
            or q.answer == p.answer
            or a == b
            or a[-4:] != [34, 35, 6566, 1058]
            or a[-4:] != b[-4:]
        ):
            raise ValueError("Changed alignment")
        if len(a) == len(b):
            out.extend((left, right))
    return out


@cache
def selected(name):
    z = study(name)
    qs = z.panel().study()[t.s.TEST]
    _, pairs = e.split(qs, z.student().inputs()[t.s.TEST], False)
    out = aligned(pairs)
    if len(out) != 2 * SETS[name] or len({q.group for q, _ in out}) != SETS[name]:
        raise ValueError("Different paired sample")
    return out


@cache
def targets(name):
    z = study(name)
    qs = z.panel().study()[t.s.TEST]
    teacher = z.teacher().checked(t.s.TEST)["rows"]
    right = confirm.scoring.score(qs, teacher, t.KINDS)[1]["answer"]
    return [
        e.stop.TOKENS[q.answer]
        if (q.group, q.code, q.direction, q.side) in right
        else None
        for q, _ in selected(name)
    ]


def deploy(m):
    return d.deployment(m) if m == d.MATCH else x.deployment(m)


def config(name):
    z = study(name)
    return {
        "script": checksum(SCRIPT),
        "reader": checksum(tail.SCRIPT),
        "runtime": tail.built(),
        "source": checksum(tr.SCRIPT),
        "generation": checksum(tr.n.SCRIPT),
        "fit": read(d.READY)["digest"],
        "study": name,
        "steps": list(STEPS),
        "prompts": digest([v for _, v in selected(name)]),
        "policy": tr.config()["policy"],
        "teacher": read(z.teacher().marker(t.s.TEST))["digest"],
        "files": {m: deploy(m)[1] for m in (x.PARENT, *FILES)},
    }


def prompts(name):
    direct = [v for _, v in selected(name)]
    pairs = [(l[:-3], r[:-3]) for l, r in zip(direct[::2], direct[1::2], strict=True)]
    source = j.d.previous.isolate(tr)
    source.LENGTHS = STEPS
    source.panel = lambda: pairs
    seq, sizes = source.histories()
    labels = [str(k) for size in sizes for k in STEPS if k <= size]
    if len(labels) * 2 != len(seq) or set(labels) != set(LABELS[:-1]):
        raise ValueError("Missing common history")
    seq.extend(direct)
    labels.extend([DIRECT] * len(pairs))
    dup = tuple(labels.index(k) for k in LABELS)
    return seq + [seq[2 * i + h] for i in dup for h in (0, 1)], labels, dup


def measures(rows, labels, answers):
    if len(rows) != 2 * len(labels) or labels.count(DIRECT) * 2 != len(answers):
        raise ValueError("Unpaired replay")
    summary = {}
    direct = {}
    for tag in LABELS:
        pair_ids = [i for i, z in enumerate(labels) if z == tag]
        if not pair_ids:
            raise ValueError("Missing depth")
        view = [rows[2 * i + h] for i in pair_ids for h in (0, 1)]
        donor = [v["full"] for v in view]
        before = {i for i, v in enumerate(view) if v["base"] == donor[i]}
        changed = [i for i in range(0, len(view), 2) if donor[i] != donor[i + 1]]
        result = summary[tag] = {}
        for arm in ARMS:
            hits = {i for i, v in enumerate(view) if v[arm] == donor[i]}
            both = sum(i in hits and i + 1 in hits for i in changed)
            other = sum(
                view[i][arm] == donor[i + 1] and view[i + 1][arm] == donor[i]
                for i in changed
            )
            result[arm] = [
                len(view),
                len(before),
                len(hits),
                len(hits - before),
                len(before - hits),
                len(changed),
                both,
                other,
            ]
            if tag == DIRECT:
                successes = {i for i, a in enumerate(answers) if a is not None}
                old = {i for i in successes if view[i]["base"] == answers[i]}
                keep = {i for i in successes if view[i][arm] == answers[i]}
                direct[arm] = [
                    len(successes),
                    len(old),
                    len(keep),
                    len(keep - old),
                    len(old - keep),
                ]
    return {"summary": summary, "direct": direct}


def validate(scores, design, limit):
    if set(scores) != set(design):
        raise ValueError("Missing intervention")
    for m, r in scores.items():
        if len(r) not in (5, 8) or any(type(k) != int or k < 0 for k in r):
            raise ValueError("Bad counts")
        n, old, new, gain, loss, *extra = r
        if (
            not n <= limit
            or old > n
            or new > n
            or old + gain - loss != new
            or gain > n - old
            or loss > old
            or (m == "base" and (gain or loss))
            or r[:2] != scores["base"][:2]
        ):
            raise ValueError("Bad recovery")
        if extra:
            diff, both, other = extra
            if (
                n % 2
                or n == 0
                or diff > n // 2
                or diff != scores["base"][5]
                or both + other > diff
                or 2 * both > new
                or 2 * other > n - new
                or (m == "full" and (new != n or both != diff))
                or (m == "opposite" and (other != diff or new != n - 2 * diff))
            ):
                raise ValueError("Bad paired contrast")


def checked(name, file=None):
    result = j.c.load(file or marker(name), config(name))
    limit = 2 * SETS[name]
    if (
        set(result["files"]) != set(FILES)
        or len(result["seconds"]) != 1 + len(FILES)
        or any(not math.isfinite(v) or not 0 < v < 1800 for v in result["seconds"])
    ):
        raise ValueError("Missing exchange")
    for m in FILES:
        data = result["files"][m]
        if set(data["summary"]) != set(LABELS):
            raise ValueError("Missing steps")
        direct = data["direct"]
        validate(direct, ARMS, limit)
        if any(
            len(r) != 5 or r[0] != sum(v is not None for v in targets(name))
            for r in direct.values()
        ):
            raise ValueError("Wrong teacher cases")
        if direct["full"][2] != result["files"][x.FIT]["direct"]["full"][2]:
            raise ValueError("Different direct donor")
        last = limit
        for tag in LABELS:
            scores = data["summary"][tag]
            validate(scores, ARMS, limit)
            if any(len(r) != 8 for r in scores.values()):
                raise ValueError("Missing paired counts")
            n = scores["base"][0]
            ref = result["files"][x.FIT]["summary"][tag]["base"]
            if (
                n != ref[0]
                or scores["base"][5] != ref[5]
                or (n != limit if tag in ("0", DIRECT) else n > last)
            ):
                raise ValueError("Different donor sample")
            last = n
    return result


def run(name):
    output = marker(name)
    if output.is_file():
        return checked(name)
    cfg = config(name)
    seq, labels, dup = prompts(name)
    parser = j.d.previous.isolate(tail)
    parser.N, parser.DUP = len(labels) * 2, dup
    ROOT.mkdir(parents=True, exist_ok=True)
    results, times = {}, []
    ref = None
    with TemporaryDirectory(dir="/dev/shm") as folder:
        bank = Path(folder) / "boundary.bin"
        for m in (x.PARENT, *FILES):
            w, info, paths = deploy(m)
            x.r.t.a.verify(info, paths)
            raw, sec = c.base.native.execute(
                w,
                paths,
                seq,
                tail.EXE,
                Path(folder) / m,
                extra=(bank, "collect" if m == x.PARENT else "apply"),
            )
            data = raw.read_bytes()
            parsed = parser.parse(data, ref)
            if m == x.PARENT:
                ref = data
                bank_sha = checksum(bank)
            else:
                if checksum(bank) != bank_sha:
                    raise ValueError("Donor bank changed")
                rows = [
                    {arm: c.trace.winner(stats) for arm, stats in rec.items()}
                    for rec in parsed
                ]
                results[m] = measures(rows, labels, targets(name))
            times.append(sec)
            raw.unlink()
            x.r.t.a.verify(info, paths)
            print(
                "Verified work intervention",
                name,
                m,
                len(parsed),
                round(sec, 2),
                flush=True,
            )
    j.c.save(
        output, cfg, {"seconds": times, "files": results}, lambda p: checked(name, p)
    )


def jobs():
    from campaign import Work

    deps = [d.READY, tail.BUILD, trial.sealed().marker(trial.c.RESET)]
    for name in SETS:
        z = study(name)
        yield Work(
            "path-boundary-" + name,
            marker(name),
            (*j.c.d.job().command[:-2], SCRIPT.name, name),
            (*deps, z.teacher().marker(t.s.TEST), z.student().marker(trial.c.RESET)),
        )
        deps.append(marker(name))


def report():
    choices, decisions = [], []
    for name in SETS:
        if not marker(name).exists():
            continue
        doc = checked(name)
        for m, data in doc["files"].items():
            for tag in LABELS:
                for arm in ARMS:
                    choices.append(row(name, m, tag, arm, *data["summary"][tag][arm]))
            for arm in ARMS:
                decisions.append(row(name, m, arm, *data["direct"][arm]))
    if not choices:
        return []
    return [
        TITLE
        + " [Design](ACTIVATIONS.md#does-the-second-choice-depend-on-the-current-state-or-on-the-earlier-attention-history). Earlier positions and the last input token were exchanged separately after layer 22. Other uses the opposite premise. Step counts supplied work tokens. Before and After count predictions matching the uncut replay. Different counts pairs where that replay changes with the premise. Both and Swapped count matches with the two own or opposite predictions on those pairs. Full and Opposite reproduce both donors by construction.",
        "",
        *table(
            "Draw/File/Step/Source/Asked/Before/After/Gained/Lost/Different/Both/Swapped",
            choices,
            4,
        ),
        "Direct-answer predictions also correct for the teacher, with no work supplied. These are assisted first tokens. They earn no autonomous credit.",
        "",
        *table("Draw/File/Source/Teacher/Before/After/Gained/Lost", decisions, 3),
    ]


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
