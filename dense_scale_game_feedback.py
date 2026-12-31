"""Separate autonomous exploration from inference on two fixed lamp observations."""

import math
import sys
from pathlib import Path

import cognition
import dense_opening_play_report as games
import dense_scale_memory_broad as broad
from binding_portable import checksum
from skills_probe import digest
from width_study import read

g, z = games.g, broad.trial.t.r.origin
d, j = broad.d, broad.j
SCRIPT = Path(__file__)
ROOT = d.ROOT / "feedback"
BASE, FIT, RESET = "padded", "fit", "reload"
ORDER = (BASE, "scrambled14", FIT, "scrambled7", RESET)
FREE, GIVEN = "free", "given"


def marker(m):
    if m not in ORDER:
        raise ValueError("Unknown deployment")
    return ROOT / (m + ".json")


def deployment(m):
    if m in (BASE, RESET):
        return broad.trial.t.deployment(BASE)
    if m == FIT:
        return d.d.deployment(FIT)
    return d.deployment(m)


def setup(m):
    w, ref, paths = deployment(m)
    cfg = {
        **ref,
        "study": checksum(SCRIPT),
        "test": m,
        "questions": read(g.INPUTS)["digest"],
        "generator": checksum(Path(cognition.__file__)),
        "engine": checksum(Path(g.live.__file__)),
        "policy": checksum(Path(z.reserve.__file__)),
        "transport": checksum(Path(z.e.pr.__file__)),
        "runtime": checksum(Path(z.t.t.search.c.m.runtime.SERVER)),
        "source": read(d.READY)["digest"],
        "teacher": read(g.TEACHER)["checksum"],
        "batch": z.SLOTS,
        "limit": z.reserve.BUDGET,
    }
    return cfg, w, paths


def prefix(game):
    keys, wiring, target = game
    moves = keys[:2]
    history = "".join(
        f"Test {x} lit lamp {v}.\n" for x, v in zip(moves, wiring[:2], strict=True)
    )
    return moves, history, cognition.game_prompt(keys, history, target)


def supplied(engine, panel):
    requests = [prefix(game)[2] for game in panel]
    replies = engine.generate(requests, z.reserve.BUDGET)
    rows = []
    for i, (game, (text, _, done)) in enumerate(zip(panel, replies, strict=True)):
        keys, wiring, target = game
        moves, history, _ = prefix(game)
        answer = "".join(keys[wiring.index(lamp)] for lamp in target)
        final = text.strip() if done else ""
        rows.append(
            {
                "uid": str(i),
                "history": history,
                "moves": moves,
                "final": final,
                "correct": done and final == answer,
                "done": done,
            }
        )
    return rows


def validate(panel, mode, doc):
    rows = doc["games"]
    scores = games.score(panel, rows)
    if mode == GIVEN:
        if any(
            (r["moves"], r["history"]) != prefix(game)[:2]
            for game, r in zip(panel, rows, strict=True)
        ):
            raise ValueError("Inconsistent observations")
        num = len(panel)
    elif mode == FREE:
        num = sum(1 + len(v["moves"]) for v in rows)
    else:
        raise ValueError("Unknown condition")
    total = 0
    for seconds, batch in doc["calls"]:
        if (
            not math.isfinite(seconds)
            or not 0 < seconds < 1800
            or not 0 < len(batch) <= z.SLOTS
        ):
            raise ValueError("Unknown runtime")
        for count, state in batch:
            if (
                type(count) != int
                or not 0 < count <= z.reserve.BUDGET
                or state not in ("early", "limit", "closed")
            ):
                raise ValueError("Unexpected budget or stopping rule")
        total += len(batch)
    if total != num:
        raise ValueError("Unmatched calls")
    return scores


def signature(doc):
    return digest(
        [
            (doc[mode]["games"], [c for _, batch in doc[mode]["calls"] for c in batch])
            for mode in (FREE, GIVEN)
        ]
    )


def checked(m, file=None):
    cfg, _, _ = setup(m)
    data = j.c.load(file or marker(m), cfg)
    panel = g.panel()
    for mode in (FREE, GIVEN):
        validate(panel, mode, data[mode])
    if not 0 < sum(data["buffers"].values()) < 1e6:
        raise ValueError("Missing deployment buffers")
    if m == RESET and signature(data) != signature(checked(BASE)):
        raise ValueError("Original play changed after reload")
    return data


def run(m):
    if marker(m).is_file():
        return checked(m)
    ROOT.mkdir(parents=True, exist_ok=True)
    _, panel, mapping = g.dataset()
    if len(games.score(panel, g.teacher()["games"])[1]) != 24:
        raise ValueError("Changed teacher coverage")
    cfg, w, paths = setup(m)
    z.t.a.verify(cfg, paths)
    model, adapter = paths
    verify = z.t.t.search.criterion.verify_adapter
    log = marker(m).with_suffix(".log")
    data = {}
    with (
        log.open("w") as stream,
        z.e.server(
            model,
            str(z.t.t.search.c.m.runtime.SERVER),
            slots=z.SLOTS,
            log=stream,
            context_per_slot=z.e.pr.CONTEXT,
            show_buffers=True,
            adapter=adapter,
        ) as client,
    ):
        z.e.pr.check_template(client)
        verify(client, adapter)
        guidance = z.e.guidance()
        if any(
            client.tokens(system + guidance, q) != ids + [35, 6566, 1058]
            for (system, q), ids in mapping.items()
        ):
            raise ValueError("Changed game tokenization")
        direct = z.e.pr.Portable(client, z.SLOTS, "direct")
        thinking = z.e.pr.Portable(client, z.SLOTS, "deliberating")

        def batch(requests):
            return z.reserve.generate(thinking, direct, [mapping[k] for k in requests])

        for mode in (FREE, GIVEN):
            calls = []
            engine = g.live.Timed(batch, z.SLOTS, calls)
            rows = (
                cognition.play(
                    engine, panel, budget=z.reserve.BUDGET, record_final=True
                )
                if mode == FREE
                else supplied(engine, panel)
            )
            data[mode] = {"games": rows, "calls": calls}
            validate(panel, mode, data[mode])
            print("Verified game decisions", m, mode, len(rows), flush=True)
        verify(client, adapter)
    data["buffers"] = z.t.t.search.criterion.t.budgets(
        log.read_text(errors="replace"), w, adapter=True
    )
    z.t.a.verify(cfg, paths)
    j.c.save(marker(m), cfg, data, lambda tmp: checked(m, tmp))


def jobs():
    from campaign import Work

    deps = [g.TEACHER, g.INPUTS, d.READY, broad.marker("scrambled14")]
    for m in ORDER:
        yield Work(
            "feedback-play-" + m,
            marker(m),
            (*j.c.d.job().command[:-2], SCRIPT.name, m),
            tuple(deps),
        )
        deps.append(marker(m))


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
