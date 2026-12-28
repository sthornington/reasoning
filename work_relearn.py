"""Fit the same repair independently at a new width, using only local activations."""

import math

import work_orientation as o
from binding_portable import checksum
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

f, w = o.f, o.delta.w
PARENT = "order-cut-mapped"
FULL = "local-cut-full"
ROTATE = "local-cut-rotate"
SCALE = "local-cut-scale"
DONE = f.ROOT / "relearn" / "complete.json"


def config():
    info = f.info(PARENT)
    return {
        "version": 1,
        "base": f.config("cut")["base"],
        "parent": info["sha256"],
        "layers": info["layers"],
        "inputs": digest(w.examples()),
        "ridge": w.RIDGE,
        "bytes": info["bytes"],
        "seed": o.SEED,
        "scale": 1.0,
        "arms": list(f.LOCAL),
    }


def learn(source, tools, work):
    """No width, layer IDs, model names, or reference model tensors are required."""
    if set(tools) != set(work) or set(work) != set(range(len(source))):
        raise ValueError("Incomplete layer captures")
    quiet = []
    replay = []
    for i, (a, b) in enumerate(source):
        quiet.append((w.solve(a, tools[i], work[i], False), b))
        replay.append((w.solve(a, tools[i], work[i], True), b))
    return o.delta.change(source, quiet, replay, 1.0)[0]


def controls(source, repaired):
    import torch

    rng = torch.Generator().manual_seed(o.SEED)
    edits = {k: [] for k in (SCALE, ROTATE)}
    stats = {k: [] for k in f.LOCAL}
    for (a, b), (u, v) in zip(source, repaired, strict=True):
        if not torch.equal(b, v) or u.shape != a.shape:
            raise ValueError("Changed output or size")
        x, d, y = (
            a.cpu().double(),
            u.cpu().double() - a.cpu().double(),
            b.cpu().double(),
        )
        values = {
            FULL: u.cpu().double(),
            SCALE: o.attenuate(x, d, y),
            ROTATE: x + o.rotate_group(x, d, rng),
        }
        for k, z in values.items():
            rounded = z.to(dtype=a.dtype)
            stats[k].append(o.metrics(x, d, rounded.double(), y, k == ROTATE))
            if k in edits:
                edits[k].append((rounded.to(a.device), b))
    return {FULL: repaired, **edits}, stats


def run():
    import torch

    torch.set_num_threads(2)
    cfg = config()
    DONE.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad(), f.s.card_focus.deployed(f.MODELS["cut"]) as (engine, g):
        if checksum(f.model(PARENT)) != cfg["base"]:
            raise ValueError("Changed base")
        source = f.l.bridge.load_adapter(
            g, f.path(PARENT), cfg["parent"], f.l.cut.WIDTH
        )
        _, calcs, tools, probe = w.encode(engine.tok)
        if (len(calcs), len(tools)) != (256, 384):
            raise ValueError("Changed calibration")
        layers = list(range(len(source)))
        before = w.probe_logits(engine, probe)
        plain = f.p.capture(engine, calcs, layers)
        with f.s.d.install(engine, source):
            parent = w.probe_logits(engine, probe)
            actions = f.p.capture(engine, tools, layers)
        print("Captured", len(layers), len(tools), len(calcs), flush=True)
        updated = learn(source, actions, plain)
        edits, stats = controls(source, updated)
        data = {"stats": stats, "edits": {}}
        for k, pairs in edits.items():
            with f.s.d.install(engine, pairs):
                predicted = w.probe_logits(engine, probe)
            path = f.path(k)
            reloaded = f.s.d.export(g, path, pairs)
            if any(
                not torch.equal(x, y)
                for first, second in zip(pairs, reloaded, strict=True)
                for x, y in zip(first, second, strict=True)
            ):
                raise ValueError("Reload changed factors")
            with f.s.d.install(engine, reloaded):
                if not torch.equal(predicted, w.probe_logits(engine, probe)):
                    raise ValueError("Changed logits")
            if not torch.equal(before, w.probe_logits(engine, probe)):
                raise ValueError("Incomplete rollback")
            data["edits"][k] = {"sha256": checksum(path), "bytes": path.stat().st_size}
            print(k, o.summary(stats[k]), flush=True)
        with f.s.d.install(engine, source):
            if not torch.equal(parent, w.probe_logits(engine, probe)):
                raise ValueError("Parent did not replay")
    if cfg != config():
        raise ValueError("Stale sources")
    validate(cfg, data)
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    checked()


def validate(cfg, data):
    if (
        set(data["stats"]) != set(f.LOCAL)
        or set(data["edits"]) != set(f.LOCAL)
        or len({cfg["parent"], *(v["sha256"] for v in data["edits"].values())}) != 4
    ):
        raise ValueError("Missing controls")
    for k, v in data["edits"].items():
        if (
            v["sha256"] != checksum(f.path(k))
            or v["bytes"] != cfg["bytes"]
            or v["bytes"] != f.path(k).stat().st_size
        ):
            raise ValueError("Changed file")
        stats = data["stats"][k]
        if len(stats) != o.l.cut.f.N or any(
            len(x) != 7 or not all(map(math.isfinite, x)) for x in stats
        ):
            raise ValueError("Invalid measurements")
        _, _, err, gram, cross, _ = o.summary(stats)
        if err >= 0.001 or (k == ROTATE and max(gram, cross) >= 0.002):
            raise ValueError("Control differs")


def checked():
    doc = read(DONE)
    if doc["config"] != config() or doc["digest"] != digest(doc["data"]):
        raise ValueError("Stale fit")
    validate(doc["config"], doc["data"])
    return doc["data"]


def report():
    if not DONE.exists():
        return []
    v = checked()
    lines = [
        "### Can a second student learn its own repair?",
        "",
        "We [repeated the procedure at 2.69B](ACTIVATIONS.md#can-we-learn-the-repair-again-from-a-different-student) with its own order update, calculation and action activations. Both students share a base family, demonstrations and teacher. The local repair starts from the adapter fitted after narrowing. The transferred repair starts from the original wide model. The two parents differ. Each row uses one adapter at inference.",
        "",
        "| Narrow file | Total bytes | Step | Remaining | Max error | Cosine |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k, values in v["stats"].items():
        step, norm, err, _, _, cos = o.summary(values)
        size = f.model(k).stat().st_size + v["edits"][k]["bytes"]
        lines.append(
            row(
                f.FILES[k],
                f"{size:,}",
                f"{step:.2%}",
                f"{norm:.2%}",
                f"{err:.4%}",
                f"{cos:.3f}",
            )
        )
    return [*lines, ""]


def ending_pairs(record):
    """Classify paired outcomes by how each question reached the final answer."""
    rows = record["rows"]
    states = [state for _, batch in record["calls"] for _, state in batch][: len(rows)]
    result = {}
    for i, (x, y) in enumerate(zip(rows[::2], rows[1::2], strict=True)):
        key = x["uid"].rsplit("-", 1)[0]
        if (
            key != y["uid"].rsplit("-", 1)[0]
            or len(states) != len(rows)
            or key in result
        ):
            raise ValueError("Unpaired response")
        reasons = states[2 * i : 2 * i + 2]
        if not set(reasons) <= {"closed", "early", "limit"}:
            raise ValueError("Unknown reason for ending")
        result[key] = tuple(reasons)
    return result


def closed_pairs(record):
    return {k for k, v in ending_pairs(record).items() if v == ("closed", "closed")}


def ending_report(stats):
    import layer_reserve as z
    import rank_restore as rank

    if not set(f.RESTORE).intersection(stats):
        return []
    lines = [
        "### Which successes used the answer controller?",
        "",
        "Both closed counts solved pairs where the student ended its own work on both questions. Early means at least one question emitted an end-of-sequence token during work and the controller reopened it for a final answer. Deadline covers the remaining solved pairs with a forced close. These are recorded paths, with no new generation. Both early is a subset of Early. The last column counts teacher pairs in Both closed.",
        "",
        "| File | Solved /112 | Both closed | Early | Deadline | Both early | Teacher kept with both closed |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, sources in rank.ROUTES.items():
        for k in (*sources, *rank.arms(name)):
            if k not in stats:
                continue
            hits = stats[k][0]
            ends = ending_pairs(read(z.marker(k)))
            closed = {i for i in hits if ends[i] == ("closed", "closed")}
            early = {i for i in hits if "early" in ends[i]}
            double = sum(ends[i] == ("early", "early") for i in hits)
            lines.append(
                row(
                    z.FILES[k],
                    len(hits),
                    len(closed),
                    len(early),
                    len(hits - closed - early),
                    double,
                    len(closed & stats["teacher"][0]),
                )
            )
    return [*lines, ""]


def shared_losses(stats):
    import layer_reserve as z

    parents = (o.PARENTS["cut"], PARENT)
    repairs = (o.TARGETS["cut"], FULL)
    if not all(k in stats for k in (*parents, *repairs, "teacher")):
        return []
    shared = set.intersection(*(stats[k][0] for k in parents))
    lost = shared - set.union(*(stats[k][0] for k in repairs))
    closed = set.intersection(*(closed_pairs(read(z.marker(k))) for k in repairs))
    lines = [
        "### Do the two narrow repairs lose the same problems?",
        "",
        "Both parents must solve the same pair before the two repairs. A shared loss requires both repairs to fail that pair. Closed counts shared losses where both repaired files closed their own work on both questions. This excludes premature end tokens and the deadline controller as necessary explanations for those losses.",
        "",
        "| Family | Both parents correct | Both lost | Teacher among losses | Closed |",
        "|---|---:|---:|---:|---:|",
    ]
    teacher, _, groups, *_ = stats["teacher"]
    for label, group in [*groups.items(), ("All", shared)]:
        ids = set(group) & shared
        misses = ids & lost
        lines.append(
            row(
                label,
                len(ids),
                len(misses),
                len(misses & teacher),
                len(misses & closed),
            )
        )
    return [*lines, ""]


def observed(cases, hits, teacher):
    """Two hindsight comparisons. Neither chooses a file before seeing answers."""
    import layer_reserve as z

    ids = {q.uid for q in cases}
    if not hits or any(set(h) != ids for h in hits):
        raise ValueError("Incomplete question set")
    separate = {uid: any(h[uid] for h in hits) for uid in ids}
    pairs, groups = z.live.paired_questions(cases, separate)
    if not teacher <= pairs.keys():
        raise ValueError("Different reference pairs")
    shared = set()
    for result in hits:
        whole, _ = z.live.paired_questions(cases, result)
        shared.update(k for k, v in whole.items() if v)
    missing = {i for i in teacher if not pairs[i]}
    return (
        len(shared & teacher),
        len(teacher) - len(missing),
        {k: len(missing.intersection(v)) for k, v in groups.items()},
    )


def coverage(stats):
    import layer_reserve as z
    import work_repeat as rep

    menus = {
        "2.69B local": (PARENT, FULL),
        "2.69B five files": (
            z.t.BASE,
            o.PARENTS["cut"],
            o.TARGETS["cut"],
            PARENT,
            FULL,
        ),
        "3.22B three files": (z.t.INTACT, o.PARENTS["intact"], o.TARGETS["intact"]),
    }
    rows, games = [], []
    for module, label in ((z, "First"), (rep, "Second")):
        files = dict.fromkeys(
            ("teacher", *(k for menu in menus.values() for k in menu))
        )
        records = {}
        for k in files:
            if module is rep:
                if not rep.marker(k).exists():
                    continue
                rep.checked(k)
            elif k not in stats:
                continue
            data = read(module.marker(k))
            cases = z.live.fresh() if module is z else rep.panel()[0]
            solved = z.live.scores(data, cases)
            play = data["games"]
            wins = {g["uid"] for g in play if g["correct"]}
            records[k] = (solved, wins)
            games.append(
                row(
                    label,
                    z.FILES[k],
                    len(play),
                    sum(len(g["moves"]) >= 1 for g in play),
                    sum(len(g["moves"]) == 2 for g in play),
                    len(wins),
                )
            )
        if "teacher" not in records:
            continue
        ref, gold_games = records["teacher"]
        pairs, _ = z.live.paired_questions(cases, ref)
        teacher = {key for key, v in pairs.items() if v}
        for name, menu in menus.items():
            if set(menu) <= records.keys():
                same, either, lost = observed(
                    cases, [records[k][0] for k in menu], teacher
                )
                won = set.union(*(records[k][1] for k in menu)) & gold_games
                rows.append(
                    row(
                        label,
                        name,
                        len(teacher),
                        same,
                        either,
                        *(lost[k] for k in rep.DOMAINS),
                        f"{len(won)} / {len(gold_games)}",
                    )
                )
    if not rows:
        return []
    return [
        "### Would choosing among existing answers be enough?",
        "",
        "This diagnostic uses the answer key after generation. Whole counts teacher pairs solved by at least one listed file. Separate allows a different file for each question. The seven skill columns count teacher pairs missed even with separate choices. Games require one file to win the whole game. This measures coverage of recorded answers only. A new decode or weight edit could change it.",
        "",
        "The local comparison includes the narrow adapter and its repair. Five files adds the narrow base and the two transferred versions. Three files includes the wider base, its adapter and its repair. These groups differ in size. The two panels use different problem counts.",
        "",
        "| Panel | Files | Teacher pairs | Whole | Separate | Balance | Order | Grid | Evidence | Logic | Riddle | Rule | Teacher games kept |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "One and Two count games reaching that many valid, distinct button tests. A win also requires the exact final sequence. A failed final response can reflect either reasoning or output format.",
        "",
        "| Panel | File | Games | One | Two | Won |",
        "|---|---|---:|---:|---:|---:|",
        *games,
        "",
    ]


def job():
    from campaign import Work

    return Work(
        "relearn-work", DONE, ("./torch-run", "work_relearn.py"), (f.marker("cut"),)
    )


if __name__ == "__main__":
    run()
