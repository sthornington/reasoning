"""Separate selecting a final action, comparing the numbers and citing evidence."""

import math
import subprocess
import sys
from pathlib import Path

import dense_budget_trial as trial
from binding_portable import checksum
from skills_probe import digest
from width_study import read

e, t, c = trial.e, trial.t, trial.c
ROOT = trial.pack.ROOT / "opening"
CPP, EXE, BUILD = ROOT / "choose.cpp", ROOT / "choose", ROOT / "compiled.json"
YES, NO = t.d.narrow.a.IDS[:2]
NATURAL, BEST, OTHER = MODES = ("G", "B", "O")


def source():
    code = e.CPP.read_text()
    old = "if(i<n) replies[i].push_back(next(-1));"
    begin = "void generate(int n) {"
    command = """} else if(cmd=='G') {
            runner.generate(number());"""
    if any(code.count(needle) != 1 for needle in (old, begin, command)):
        raise ValueError("Changed sampler")
    code = code.replace(begin, "void generate(int n, char rule) {")
    code = code.replace(
        old,
        """if(i<n) {
                int top=next(-1);
                auto *scores=llama_get_logits_ith(ctx,-1);
                constexpr int yes=57445, no=14089;
                float gap=scores[yes]-scores[no];
                int best=gap>0 ? yes : no;
                int pick=rule=='G' ? top : rule=='B' ? best : (best==yes ? no : yes);
                float cost=scores[top]-scores[best];
                require(std::isfinite(gap) && std::isfinite(cost) && cost>=0,"Bad margin");
                std::cout.precision(10);
                std::cout<<"CHOICE "<<top<<' '<<gap<<' '<<cost<<' '<<pick<<std::endl;
                replies[i].push_back(pick);
            }""",
    )
    if (YES, NO) != (57445, 14089):
        raise ValueError("Changed tokens")
    return code.replace(
        command,
        """} else if(cmd=='G'||cmd=='B'||cmd=='O') {
            runner.generate(number(),cmd);""",
    )


def spec():
    return {
        "program": checksum(Path(__file__)),
        "parent": e.built(),
        "runner": digest(source()),
        "runtime": e.runtime(),
    }


def built(file=None):
    doc = c.load(file or BUILD, spec())
    if CPP.read_text() != source() or checksum(EXE) != doc["exe"]:
        raise ValueError("Changed native sampler")
    return doc


def build():
    if BUILD.exists():
        return built()
    ROOT.mkdir(exist_ok=True, parents=True)
    CPP.write_text(source())
    e.m.p.p.BUILD.build(CPP, EXE)
    if subprocess.check_output([str(EXE)], env=e.m.p.env()) != b"Ready\n":
        raise ValueError("Sampler failed")
    c.save(BUILD, spec(), {"exe": checksum(EXE)}, built)


def marker(k):
    if k not in trial.ORDER:
        raise ValueError("Unknown layout")
    return ROOT / (k + ".json")


def config(k):
    return {
        "layout": k,
        "engine": built(),
        "source": spec(),
        "parent": read(trial.marker(k, t.BOUND))["digest"],
        "trial": checksum(Path(trial.__file__)),
    }


class Engine(e.Engine):
    def batch(self, requests):
        self.send(
            f"{self.rule} {len(requests)}\n"
            + "\n".join(e.prompt(*entry) for entry in requests)
            + "\n"
        )
        choices = []
        for _ in requests:
            tag, top, margin, cost, pick = self.get().split()
            if tag != "CHOICE":
                raise ValueError("Missing next token")
            choices.append([int(top), float(margin), float(cost), int(pick)])
        return [[choice, list(e.action(self.get()))] for choice in choices]


def collect(engine):
    prompts = t.b.prompts()
    if [engine.tokens(*q) for q in prompts] != [x for x, _ in t.b.cases.checked()]:
        raise ValueError("Changed prompts")
    data = {}
    for mode in MODES:
        engine.rule = mode
        orders = {}
        for order in e.ORDERS:
            # The new runner attaches next-token scores to each response.
            rev = order == e.ORDERS[1]
            active = prompts[::-1] if rev else prompts
            rows = []
            for i in range(0, len(active), 12):
                rows.extend(engine.batch(active[i : i + 12]))
            orders[order] = rows[::-1] if rev else rows
        data[mode] = orders
    return data


def assess(qs, prior, records):
    if set(records) != set(MODES):
        raise ValueError("Missing branch")
    rows = {}
    for mode in MODES:
        orders = records[mode]
        first = orders[e.ORDERS[0]]
        if set(orders) != set(e.ORDERS) or any(v != first for v in orders.values()):
            raise ValueError("Unstable intervention")
        rows[mode] = first
    wins, spared, both = set(), set(), set()
    costs = []
    for i, (q, base, free, best, other) in enumerate(
        zip(qs, prior, rows[NATURAL], rows[BEST], rows[OTHER], strict=True)
    ):
        top, gap, cost, choice = free[0]
        if (
            not all(math.isfinite(x) for x in (gap, cost))
            or cost < 0
            or not 0 <= top < 131072
            or (top in (YES, NO) and (cost != 0 or (gap != 0 and top != best[0][-1])))
            or top != choice
            or free[1] != base
            or best[0][:3] != free[0][:3]
            or other[0][:3] != free[0][:3]
            or best[0][-1] != (YES if gap > 0 else NO)
            or {best[0][-1], other[0][-1]} != {YES, NO}
        ):
            raise ValueError("Changed logits or original response")
        for meta, answer in (best, other):
            if (meta[-1] == top and answer != base) or (
                answer[-1]
                and answer[0].split(" ", 1)[0] in ("YES", "NO")
                and answer[0].split(" ", 1)[0] != ("YES" if meta[-1] == YES else "NO")
            ):
                raise ValueError("Wrong forced token")
        want = YES if q["gold"] == "YES" else NO
        correct = best if best[0][-1] == want else other
        if correct is best:
            wins.add(i)
        if t.b.cases.score(q, correct[1], 24)[2]:
            spared.add(i)
        if all(t.b.cases.score(q, item[1], 24)[1] for item in (best, other)):
            both.add(i)
        costs.append(cost)
    return {
        "binary": wins,
        "oracle": spared,
        "both": both,
        "costs": costs,
        "valid": sum(v[0][0] in (YES, NO) for v in rows[NATURAL]),
        "yes": sum(v[0][-1] == YES for v in rows[BEST]),
        "rows": {mode: [v[1] for v in values] for mode, values in rows.items()},
    }


def checked(k, file=None):
    records = c.load(file or marker(k), config(k))
    _, original, _ = trial.checked(k, t.BOUND)
    if k == trial.pack.RESTORE and records != c.load(
        marker(trial.pack.WIDE), config(trial.pack.WIDE)
    ):
        raise ValueError("Rollback changed an intervention")
    first = original["trials"][t.FIRST]["rows"]
    stats = assess(t.b.cases.cases(), first, records)
    stats["hits"] = {
        key: t.b.cases.assess(reply, 24) for key, reply in stats.pop("rows").items()
    }
    return stats


def run(k):
    dst = marker(k)
    if dst.is_file():
        return checked(k)
    cfg = config(k)
    files = trial.pack.verify(k)[1]
    log = dst.with_suffix(".log")
    with (
        log.open("w") as err,
        subprocess.Popen(
            [str(EXE), *map(str, files)],
            env=e.m.p.env(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=err,
            text=True,
        ) as proc,
    ):
        try:
            engine = Engine(proc, "0\n")
            records = collect(engine)
            engine.send("S\n")
            proc.stdin.close()
            if proc.stdout.read().strip() != "VERIFIED" or proc.wait():
                raise ValueError("Bad shutdown")
        finally:
            if proc.poll() is None:
                proc.terminate()
    if "offloaded 27/27 layers to GPU" not in log.read_text(errors="replace"):
        raise ValueError("Missing offload")
    c.save(dst, cfg, records, lambda path: checked(k, path))
    print("Verified both verdict continuations", k, flush=True)


def jobs():
    from campaign import Work

    cmd = (*t.d.CMD[:-1], "dense_budget_force.py")
    yield Work(
        "budget-opening-build",
        BUILD,
        ("python3", "dense_budget_force.py", "build"),
        (e.BUILD,),
    )
    for k in trial.ORDER:
        needs = [BUILD, trial.marker(k, t.BOUND)]
        if k != trial.pack.WIDE:
            needs.append(marker(trial.pack.WIDE))
        if k == trial.pack.RESTORE:
            needs.extend(marker(arm) for arm in trial.ORDER[1:-1])
        yield Work("budget-opening-" + k, marker(k), (*cmd, k), tuple(needs))


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "build":
            build()
        else:
            run(sys.argv[1])
