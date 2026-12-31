"""Measure first-action copying on controlled card reversals with a CPU-only server."""

import os
import time
from pathlib import Path

import dense_report
import dense_stream_blend_trial as trial
import mac_core
from binding_portable import checksum
from skills_probe import digest
from width_study import read

g = dense_report.t.search.c.g
model = trial.b.DRIFT
ROOT = trial.b.ROOT / "opening"
DONE = ROOT / "cpu.json"
SERVER = dense_report.t.search.c.m.runtime.SERVER
N = 12


def examples():
    cat = read(g.h.x.h.SNAPSHOT)
    rows = [q for q in g.panel() if q["need"] == "both"]
    if len(rows) != 48:
        raise ValueError("Expected both searches")
    requests = []
    for swapped in (False, True):
        for q in rows:
            cards = list(q["others"])
            if (
                len({q["name"], *cards}) != 3
                or len({g.book.NUMBERS[k] for k in cards}) != 2
                or len({g.book.MONTHS[k] for k in cards}) != 2
                or q["condition"] not in ("neither", "wrong")
            ):
                raise ValueError("Ambiguous distractor")
            if swapped:
                cards.reverse()
            requests.append(g.render({**q, "others": cards}, [], cat))
    if len(set(requests)) != 96:
        raise ValueError("Duplicate display")
    for a, b in zip(requests[:48], requests[48:], strict=True):
        x, y = a[1].splitlines(), b[1].splitlines()
        if a[0] != b[0] or x[1] == x[2] or y != [x[0], x[2], x[1], *x[3:]]:
            raise ValueError("Changed more than card order")
    return rows, requests


def config():
    info = trial.pack.checked(model)
    return {
        "source": checksum(Path(__file__)),
        "model": info["model"],
        "adapter": info["adapter"],
        "server": checksum(SERVER),
        "client": checksum(Path(mac_core.__file__)),
        "engine": checksum(Path(g.e.__file__)),
        "prompts": digest(examples()),
        "slots": N,
        "threads": 6,
        "budget": 24,
        "gpu": read(trial.marker(model, trial.TOOLS))["digest"],
    }


def parse(data):
    if len(data) != 108:
        raise ValueError("Incomplete requests")
    out = []
    for answer, n, done in data:
        if not isinstance(answer, str) or not 1 <= n <= 24 or type(done) != bool:
            raise ValueError("Invalid response")
        out.append([*g.e.parse(answer, done, g.book), n])
    return out


def checked(file=DONE):
    data = trial.c.load(file, config())
    if not 0 < data["seconds"] < 86400:
        raise ValueError("Invalid duration")
    return parse(data["outputs"])


def run():
    if DONE.exists():
        return checked()
    ROOT.mkdir(exist_ok=True, parents=True)
    trial.stage().checked(model, trial.TOOLS)
    trial.verify(model)
    cfg = config()
    _, req = examples()
    file, adapter = trial.paths(model)
    replies = []
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    with (
        DONE.with_suffix(".log").open("w") as stream,
        mac_core.server(
            file,
            str(SERVER),
            slots=N,
            log=stream,
            context_per_slot=g.e.pr.CONTEXT,
            cpu_threads=cfg["threads"],
            adapter=adapter,
        ) as client,
    ):
        g.e.pr.check_template(client)
        mac_core.verify_adapter(client, adapter)
        engine = g.e.Student(client, "direct", N)
        start = time.monotonic()
        all_rows = req + req[:N]
        for j in range(0, len(all_rows), N):
            replies.extend(engine.generate(all_rows[j : j + N], 24))
            print(
                "CPU openings",
                len(replies),
                round(time.monotonic() - start, 2),
                flush=True,
            )
        seconds = time.monotonic() - start
    actions = parse(replies)
    trial.verify(model)
    if cfg != config():
        raise ValueError("Changed reading")
    trial.c.save(
        DONE, cfg, {"seconds": seconds, "outputs": list(map(list, replies))}, checked
    )
    print(
        "Verified original, reversal and replay",
        sum(x == y for x, y in zip(actions[:N], actions[-N:], strict=True)),
        flush=True,
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
