"""Validate the edited opening in the original inference engine and score unassisted generations."""

import subprocess
import sys
import tempfile
from pathlib import Path

import dense_opening_rule as rules
import dense_start_write as w
from binding_portable import checksum
from skills_probe import digest
from width_study import read

s, t, g, z = w.f.s, w.t, w.g, w.z
n, old, ref, p = rules.n, w.m.old, rules.ref, t.p
FIRST = w.ROOT / "first.json"
RULES, REPEAT = TASKS = ("rules", "deductions")
PARENTS = (z.SELF, *w.ARMS)


def deployment(arm):
    if arm not in PARENTS:
        raise ValueError("Unregistered model")
    base, spec = s.files(s.WIDE)
    if arm == z.SELF:
        adapter = z.adapter(z.SELF)
        expected = z.fitted()["files"][z.SELF]["adapter"]
    else:
        adapter = w.path(arm)
        expected = w.planned()["files"][arm]["adapter"]
    if checksum(adapter) != expected or checksum(base[0]) != spec["model"]:
        raise ValueError("Deployment changed")
    return (base[0], adapter), (spec["model"], expected)


def protocol():
    return {
        "driver": checksum(Path(__file__)),
        "study": read(w.DONE)["digest"],
        "measure": s.built(),
        "apps": [checksum(Path(x.__file__)) for x in (n.shared, old, ref, s)],
        "inputs": digest(w.held(w.m.checked()["tokens"][1])),
        "models": {arm: list(deployment(arm)[1]) for arm in PARENTS},
    }


def native_choices(paths, items, directory):
    import math
    from array import array

    all_ids = [item for group in items.values() for item in group]
    if len(all_ids) != 544 or len(items[RULES]) != 224:
        raise ValueError("Wrong measurement groups")
    seqs = all_ids + items[RULES]
    best = []
    for i in range(0, len(seqs), 256):
        target = directory / "scores.bin"
        s.call(
            paths,
            ("measure", "-", target),
            seqs[i : i + 256],
            directory / "measure.log",
        )
        if target.stat().st_size != 256 * w.m.VOCAB * 4:
            raise ValueError("Incomplete native logits")
        with target.open("rb") as stream:
            for _ in range(256):
                scores = array("f")
                scores.fromfile(stream, w.m.VOCAB)
                high = max(scores)
                if not math.isfinite(high):
                    raise ValueError("Nonfinite native prediction")
                best.append(scores.index(high))
        target.unlink()
    groups = {}
    off = 0
    for k, group in items.items():
        groups[k] = best[off : off + len(group)]
        off += len(group)
    w.f.replay(groups[RULES], best[off:])
    return groups


def metrics(choices, token):
    out = {}
    if set(choices) != set(PARENTS):
        raise ValueError("Missing native arm")
    for k in w.SPLITS:
        out[k] = {}
        for arm in w.ARMS:
            pairs = list(zip(choices[z.SELF][k], choices[arm][k], strict=True))
            out[k][arm] = [
                sum(x == token for x, _ in pairs),
                sum(y == token for _, y in pairs),
                sum(a != b for a, b in pairs),
            ]
    return out


def first_checked(file=FIRST):
    w.checked()
    data = t.c.load(file, protocol())
    if set(data) != set(w.SPLITS):
        raise ValueError("Missing history")
    for k, count in w.SPLITS.items():
        if set(data[k]) != set(w.ARMS):
            raise ValueError("Missing file")
        before = set()
        for a, b, c in data[k].values():
            before.add(a)
            if not all(
                type(x) is int and 0 <= x <= count for x in (a, b, c)
            ) or not abs(a - b) <= c <= min(count, 2 * count - a - b):
                raise ValueError("Impossible native count")
        if len(before) != 1:
            raise ValueError("Different baseline")
    return data


def prefill():
    if FIRST.exists():
        return first_checked()
    w.checked()
    cfg = protocol()
    token = w.m.checked()["tokens"][1]
    items = w.held(token)
    with tempfile.TemporaryDirectory(dir=w.ROOT) as temp:
        choices = {}
        for arm in (*PARENTS, z.SELF):
            choice = native_choices(deployment(arm)[0], items, Path(temp))
            if arm in choices:
                w.f.replay(choices[arm], choice)
            choices[arm] = choice
            print("Inspected native choices", arm, flush=True)
    t.c.save(FIRST, cfg, metrics(choices, token), first_checked)


def marker(task, arm):
    if task not in TASKS or arm not in w.ARMS:
        raise ValueError("Wrong arm or panel")
    return w.ROOT / f"native-{task}-{arm}.json"


def driver(task):
    if task not in TASKS:
        raise ValueError("Unknown task")
    return ref if task == RULES else old


def layout(task, arm, panel):
    marker(task, arm)
    prior = driver(task)
    base, digest_pair = deployment(arm)
    cfg, views, ids, source = prior.setup(z.SELF, panel)
    if (
        base[0] != source[0]
        or base[1].stat().st_size != source[1].stat().st_size
        or digest_pair[0] != cfg["model"]
        or digest_pair[1] == cfg["adapter"]
    ):
        raise ValueError("Wrong intervention")
    cfg.update(
        new_driver=checksum(Path(__file__)),
        first=read(FIRST)["digest"],
        edit=read(w.DONE)["digest"],
        reference=read(prior.marker(z.SELF))["digest"],
        collector=checksum(Path(n.shared.__file__)),
        arm=arm,
        adapter=digest_pair[1],
    )
    for mode, (plan, _) in views.items():
        plan.update(role=f"start-{task}-{arm}-{mode}", adapter=cfg["adapter"])
    name = "views" if task == RULES else "plans"
    if cfg[name] != {k: v[0] for k, v in views.items()}:
        raise ValueError("Unlinked conditions")
    return cfg, views, ids, base


def outcomes(task, records, views):
    if task == RULES:
        return ref.compare(records, views)
    if task != REPEAT:
        raise ValueError("Unknown task")
    # Require the entire path to repeat even when the final response matches.
    solved = old.check_orders(records, views)
    return [
        ok and not diff
        for ok, diff in zip(solved, records[ref.b.CHANGED]["divergence"], strict=True)
    ]


def checked(task, arm, panel):
    first_checked()
    setup = layout(task, arm, panel)
    driver(task).verify(setup)
    cfg, views, *_ = setup
    data = t.c.load(marker(task, arm), cfg)
    return cfg, outcomes(task, data, views), data


def run(task, arm):
    dest = marker(task, arm)
    panel = (g if task == RULES else t).study()
    if dest.exists():
        return checked(task, arm, panel)
    first_checked()
    prior = driver(task)
    prior.checked(z.SELF, panel)
    setup = layout(task, arm, panel)
    prior.verify(setup)
    cfg, views, ids, paths = setup
    log = dest.with_suffix(".log")
    with (
        log.open("w") as err,
        subprocess.Popen(
            [str(p.EXE), *map(str, paths)],
            env=p.env(),
            text=True,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=err,
        ) as proc,
    ):
        try:
            records = n.shared.play(proc, views, ids)
        finally:
            if proc.poll() is None:
                proc.terminate()
    text = log.read_text(errors="replace")
    if "offloaded 27/27 layers to GPU" not in text:
        raise ValueError("Unexpected device")
    for data in records.values():
        data["buffers"] = p.budgets(text, z.SELF, adapter=True)
        data["checksum"] = digest(data)
    prior.verify(setup)
    t.c.save(
        dest, cfg, records, lambda file: outcomes(task, t.c.load(file, cfg), views)
    )
    print(
        "Verified weight edit",
        task,
        arm,
        "path changes",
        sum(map(bool, records[ref.b.CHANGED]["divergence"])),
        flush=True,
    )


def jobs():
    from campaign import Work

    cmd = (*g.c.d.job().command[:-2], "dense_start_trial.py")
    yield Work("start-prefill", FIRST, (*cmd, "prefill"), (w.DONE, s.READY))
    for task in TASKS:
        for arm in w.ARMS:
            yield Work(
                f"start-{task}-{arm}",
                marker(task, arm),
                (*cmd, task, arm),
                (
                    FIRST,
                    p.READY,
                    driver(task).marker(z.SELF),
                    (g if task == RULES else t).TEACHER,
                ),
            )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "prefill":
            prefill()
        else:
            run(*sys.argv[1:])
