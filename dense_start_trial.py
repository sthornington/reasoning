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


def first_file(study):
    return study.ROOT / "first.json"


def deployment(arm, study=w):
    if arm not in (z.SELF, *study.ARMS):
        raise ValueError("Unregistered model")
    base, spec = s.files(s.WIDE)
    if arm == z.SELF:
        adapter = z.adapter(z.SELF)
        expected = z.fitted()["files"][z.SELF]["adapter"]
    else:
        adapter = study.path(arm)
        expected = study.planned()["files"][arm]["adapter"]
    if checksum(adapter) != expected or checksum(base[0]) != spec["model"]:
        raise ValueError("Deployment changed")
    return (base[0], adapter), (spec["model"], expected)


def protocol(study=w):
    return {
        "driver": checksum(Path(__file__)),
        "study": read(study.DONE)["digest"],
        "measure": s.built(),
        "apps": [checksum(Path(x.__file__)) for x in (n.shared, old, ref, s)],
        "inputs": digest(w.held(w.m.checked()["tokens"][1])),
        "models": {
            arm: list(deployment(arm, study)[1]) for arm in (z.SELF, *study.ARMS)
        },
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


def metrics(choices, token, study=w):
    out = {}
    if set(choices) != {z.SELF, *study.ARMS}:
        raise ValueError("Missing native arm")
    for k in w.SPLITS:
        out[k] = {}
        for arm in study.ARMS:
            pairs = list(zip(choices[z.SELF][k], choices[arm][k], strict=True))
            out[k][arm] = [
                sum(x == token for x, _ in pairs),
                sum(y == token for _, y in pairs),
                sum(a != b for a, b in pairs),
            ]
    return out


def first_checked(file=None, study=w):
    study.checked()
    data = t.c.load(file or first_file(study), protocol(study))
    if set(data) != set(w.SPLITS):
        raise ValueError("Missing history")
    for k, count in w.SPLITS.items():
        if set(data[k]) != set(study.ARMS):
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


def prefill(study=w):
    if first_file(study).exists():
        return first_checked(study=study)
    study.checked()
    cfg = protocol(study)
    token = w.m.checked()["tokens"][1]
    items = w.held(token)
    with tempfile.TemporaryDirectory(dir=study.ROOT) as temp:
        choices = {}
        for arm in (z.SELF, *study.ARMS, z.SELF):
            choice = native_choices(deployment(arm, study)[0], items, Path(temp))
            if arm in choices:
                w.f.replay(choices[arm], choice)
            choices[arm] = choice
            print("Inspected native choices", arm, flush=True)
    t.c.save(
        first_file(study),
        cfg,
        metrics(choices, token, study),
        lambda path: first_checked(path, study),
    )


def marker(task, arm, study=w):
    if task not in TASKS or arm not in study.ARMS:
        raise ValueError("Wrong arm or panel")
    return study.ROOT / f"native-{task}-{arm}.json"


def driver(task):
    if task not in TASKS:
        raise ValueError("Unknown task")
    return ref if task == RULES else old


def layout(task, arm, panel, study=w):
    marker(task, arm, study)
    prior = driver(task)
    base, digest_pair = deployment(arm, study)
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
        first=read(first_file(study))["digest"],
        edit=read(study.DONE)["digest"],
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


def checked(task, arm, panel, study=w):
    first_checked(study=study)
    setup = layout(task, arm, panel, study)
    driver(task).verify(setup)
    cfg, views, *_ = setup
    data = t.c.load(marker(task, arm, study), cfg)
    return cfg, outcomes(task, data, views), data


def run(task, arm, study=w):
    dest = marker(task, arm, study)
    panel = (g if task == RULES else t).study()
    if dest.exists():
        return checked(task, arm, panel, study)
    first_checked(study=study)
    prior = driver(task)
    prior.checked(z.SELF, panel)
    setup = layout(task, arm, panel, study)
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


def jobs(study=w):
    from campaign import Work

    cmd = (*g.c.d.job().command[:-2], "dense_start_trial.py")
    prefix = "start" if study is w else "turn"
    if study is not w:
        cmd = (*cmd, "turn")
    yield Work(
        prefix + "-prefill", first_file(study), (*cmd, "prefill"), (study.DONE, s.READY)
    )
    for task in TASKS:
        for arm in study.ARMS:
            yield Work(
                f"{prefix}-{task}-{arm}",
                marker(task, arm, study),
                (*cmd, task, arm),
                (
                    first_file(study),
                    p.READY,
                    driver(task).marker(z.SELF),
                    (g if task == RULES else t).TEACHER,
                ),
            )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        study = w
        args = sys.argv[1:]
        if args[0] == "turn":
            import dense_turn as study

            args = args[1:]
        if args == ["prefill"]:
            prefill(study)
        else:
            run(*args, study=study)
