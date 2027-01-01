"""Change one offered symbol in a private work history with the reader held fixed."""

import sys
from pathlib import Path

import dense_scale_work_swap as w
from binding_portable import checksum
from skills_probe import digest
from width_study import read

j, c = w.j, w.c
ROOT = w.ROOT / "suffix"
SCRIPT = Path(__file__)
UNCHANGED, FLIP, DROP = "unchanged", "flip", "drop"
ARMS = (UNCHANGED, FLIP, DROP)
ORDER = (*w.FILES, c.RESET)
CODES = {
    "word": (("YES", "NO"), ((51935, 16071), (57445, 14089))),
    "ab": (("A", "B"), ((1065, 1066), (1349, 1398))),
}


def locate(code, path):
    if code not in ("word", "ab", "ba"):
        raise ValueError("Unknown answer code")
    labels, pairs = CODES["ab" if code == "ba" else code]
    for index in range(len(path) - 1, max(-1, len(path) - 3), -1):
        for pair in pairs:
            if path[index] in pair:
                k = pair.index(path[index])
                return index, labels[k], labels[1 - k], pair[1 - k]
    return None


def change(code, path, mode):
    if mode not in ARMS:
        raise ValueError("Unknown intervention")
    item = locate(code, path)
    if item is None or mode == UNCHANGED:
        return list(path)
    i, _, _, other = item
    alternative = path[:i] + ([other] if mode == FLIP else []) + path[i + 1 :]
    if mode == FLIP:
        undo = locate(code, alternative)
        if not undo or undo[0] != i or undo[3] != path[i]:
            raise ValueError("Irreversible symbol swap")
    return alternative


def marker(m):
    if m not in ORDER:
        raise ValueError("Unknown reader")
    return ROOT / (m + ".json")


def config(task, m):
    if task != w.READ:
        raise ValueError("Only fixed-work diagnostics")
    return {
        "driver": checksum(SCRIPT),
        "base": w.config(task, m),
        "work": checksum(w.SCRIPT),
        "previous": read(w.marker(task, m))["digest"],
    }


def checked(task, m, file=None):
    doc = j.c.load(file or marker(m), config(task, m))
    qs, ids = w.joined()
    if (
        not 0 < doc["seconds"] < 7200
        or not 0 < sum(doc["buffers"].values()) < 1e6
        or doc["inputs"] != digest(ids)
        or set(doc["rows"]) != set(w.FILES)
    ):
        raise ValueError("Invalid test record")
    baseline = w.checked(w.READ, m)["rows"]
    for source in w.FILES:
        rows = doc["rows"][source]
        if set(rows) != set(ARMS):
            raise ValueError("Missing controls")
        for answers in rows.values():
            w.v.validate(qs, answers, w.reserve.LIMIT)
        if rows[UNCHANGED] != baseline[source]:
            raise ValueError("Unmodified work replay changed")
    if m == c.RESET and doc["rows"] != checked(w.READ, w.ZERO)["rows"]:
        raise ValueError("Failed restoration")
    return doc


def read_work(client):
    direct = w.e.pr.Portable(client, w.SLOTS, "direct")
    qs, ids = w.joined()
    rows = {}
    for source in w.FILES:
        rows[source] = {}
        paths = w.checked(w.WRITE, source)["work"]
        for mode in ARMS:
            altered = [change(q.code, x, mode) for q, x in zip(qs, paths, strict=True)]
            prompts = w.fixed(ids, altered)
            answers = []
            for i in range(0, len(qs), w.SLOTS):
                replies = direct.complete(
                    prompts[i : i + w.SLOTS], w.reserve.LIMIT, cache_prompt=False
                )
                for q, reply in zip(qs[i : i + w.SLOTS], replies, strict=True):
                    text, k, done = direct.decode(reply, w.reserve.LIMIT)
                    answers.append([q.uid, text, k + int(done), done, w.t.DIRECT])
            rows[source][mode] = answers
            print("Replayed symbol test", source, mode, len(answers), flush=True)
    return {"rows": rows}


runner = j.d.previous.isolate(w)
runner.ROOT = ROOT
runner.config, runner.checked, runner.read_work = config, checked, read_work
runner.marker = lambda task, m: marker(m)


def jobs():
    from campaign import Work

    deps = [w.marker(w.READ, c.RESET)]
    for m in ORDER:
        yield Work(
            "work-suffix-" + m,
            marker(m),
            (*j.c.d.job().command[:-2], SCRIPT.name, m),
            tuple(deps),
        )
        deps.append(marker(m))


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        runner.run(w.READ, sys.argv[1])
