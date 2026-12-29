"""Avoid re-running expensive identical evaluations after verifying short replays."""

from pathlib import Path

from inquiry import write
from skills_probe import digest
from width_study import read

PROOF = Path(".local/results/inquiry/width/shared-evaluations.json")
TASKS = ("layer-reserve", "work-repeat", "independent-deliberating")


def filter_trials(jobs, primary, aliases):
    return filter_pair(
        jobs, {f"{kind}-{k}": f"{kind}-{primary}" for k in aliases for kind in TASKS}
    )


def verify(roles):
    import gate_trial as g
    import layer_reserve as l
    import route_revision as rr
    import trajectory_cut as t
    import work_repeat as r
    from binding_portable import checksum

    records = []
    with rr.report_identifiers():
        for k in roles:
            model = checksum(t.path(k))
            if rr.fingerprint(k) != model:
                raise ValueError("Changed model file")
            record = [model]
            for bench in (g, g.t):
                bench.checked(k, "direct")
                data = read(bench.marker(k, "direct"))["data"]
                record.append(digest([(v["uid"], v["actions"]) for v in data["rows"]]))
            for cfg in (l.spec(k), r.spec(k), g.spec(k, "deliberating")):
                if cfg.pop("role", k) != k:
                    raise ValueError("Unexpected variant")
                record.append(digest(cfg))
            records.append(record)
    return len({tuple(x) for x in records}) == 1


def signature(roles):
    import gate_trial as g
    import trajectory_cut as t

    watched = [
        Path(x)
        for x in (
            "identical_trials.py",
            "campaign.py",
            "layer_reserve.py",
            "work_repeat.py",
            "gate_trial.py",
            "state_tools.py",
            "trajectory_cut.py",
            "live_reserve.py",
            "preserve_search.py",
            "web_exchange.py",
        )
    ]
    for k in roles:
        watched.extend(
            (
                t.path(k),
                t.path(k).with_suffix(".json"),
                t.receipt(k),
                g.marker(k, "direct"),
                g.t.marker(k, "direct"),
            )
        )
    return stamps(watched)


def stamps(watched):
    data = []
    for path in watched:
        if not path.exists():
            return None
        stat = path.stat()
        data.append([str(path), stat.st_size, stat.st_ctime_ns, stat.st_ino])
    return digest(data)


def filter_pair(jobs, replacements):
    lookup = {j.key: j for j in jobs}
    if not set(replacements).union(replacements.values()) <= lookup.keys():
        return jobs
    omitted = {lookup[k].marker for k in replacements}
    if any(omitted.intersection(j.requires) for j in jobs if j.key not in replacements):
        return jobs
    return [j for j in jobs if j.key not in replacements]


def same_depth(jobs, n):
    import rule_joint_trial as t
    import rule_joint_year as y

    a, b = f"open{n}", f"span{n}"
    trial = t.span
    proof = trial.ROOT / f"equal-{n}.json"
    watched = [
        trial.DONE,
        trial.TEST,
        trial.s.SCAN,
        trial.s.inputs.DONE,
        *(
            Path(v)
            for v in (
                "rule_joint_trial.py",
                "rule_joint_year.py",
                "identical_trials.py",
                "campaign.py",
            )
        ),
    ]
    for k in (a, b):
        watched.extend((trial.path(k), t.marker(k, "direct")))
    before = stamps(watched)
    if not before:
        return jobs
    files = read(trial.DONE)["files"]
    if files[a] != files[b]:
        return jobs
    if not proof.exists() or read(proof).get("inputs") != before:
        records = []
        for k in (a, b):
            trial.checked(k)
            t.checked(k, "direct", files)
            direct = read(t.marker(k, "direct"))["data"]
            cfg = t.config(k, "fresh", files)
            del cfg["role"]
            records.append(
                digest(
                    [
                        direct["first"]["rows"],
                        direct["second"]["rows"],
                        cfg,
                        y.config(k, files),
                    ]
                )
            )
        if records[0] != records[1] or stamps(watched) != before:
            return jobs
        write(proof, {"inputs": before, "primary": a, "alias": b})
    return filter_pair(
        jobs, {t.job(b, "fresh").key: t.job(a, "fresh").key, y.job(b).key: y.job(a).key}
    )


def distinct(jobs):
    import web_exchange as w

    for n in (2, 4, 8):
        jobs = same_depth(jobs, n)
    roles = (w.EARLY, *w.s.keys("8B"))
    before = signature(roles)
    if not before:
        return jobs
    receipt = read(PROOF) if PROOF.is_file() else {}
    if receipt.get("inputs") != before:
        if not verify(roles) or before != signature(roles):
            return jobs
        write(
            PROOF, {"inputs": before, "primary": roles[0], "aliases": list(roles[1:])}
        )
    return filter_trials(jobs, roles[0], roles[1:])
