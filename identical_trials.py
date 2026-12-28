"""Avoid re-running expensive identical evaluations after verifying short replays."""

from pathlib import Path

from inquiry import write
from skills_probe import digest
from width_study import read

PROOF = Path(".local/results/inquiry/width/shared-evaluations.json")
TASKS = ("layer-reserve", "work-repeat", "independent-deliberating")


def filter_trials(jobs, primary, aliases):
    lookup = {j.key: j for j in jobs}
    names = {f"{kind}-{k}" for k in aliases for kind in TASKS}
    if not names <= lookup.keys() or any(
        f"{kind}-{primary}" not in lookup for kind in TASKS
    ):
        return jobs
    omitted = {lookup[key].marker for key in names}
    if any(omitted.intersection(j.requires) for j in jobs if j.key not in names):
        return jobs
    return [j for j in jobs if j.key not in names]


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
    data = []
    for path in watched:
        if not path.exists():
            return None
        stat = path.stat()
        data.append([str(path), stat.st_size, stat.st_ctime_ns, stat.st_ino])
    return digest(data)


def distinct(jobs):
    import web_exchange as w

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
