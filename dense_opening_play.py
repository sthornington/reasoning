"""Fit one ten-position policy on development prompts, then serve a single local model."""

import math
import struct
import subprocess
import sys
import time
from pathlib import Path

import dense_opening_games as g
from binding_portable import checksum
from compact_lora_trial import budgets
from skills_probe import digest
from width_study import read

m, live = g.m, g.live
p = m.p
ROOT, SCRIPT = g.ROOT, Path(__file__)
BUILT, EXE = ROOT / "build.json", ROOT / "play"
DIMS = {m.W: 3072, m.D: 2816}
WIDTHS = (m.D, m.W)
FREE, FIXED, MODAL, RESET = g.ARMS
VOTES = {FIXED: m.W, MODAL: m.D}
CONTROL = struct.Struct("<10i")


def source():
    txt = p.CPP.read_text().split("int main(")[0]

    def change(old, new):
        nonlocal txt
        if txt.count(old) != 1:
            raise ValueError("Native runner changed")
        txt = txt.replace(old, new)

    change(
        "void group(int round,int n) {",
        """
    Tokens policy;
    std::array<int,lanes> changed{};
    int adjust(int pos,int i,int token) {
        if(pos>=int(policy.size())) return token;
        changed[i]+=token!=policy[pos];
        return policy[pos];
    }

    void group(int round,int n) {""",
    )
    change("replies[i].step(next(-1))", "replies[i].step(adjust(0,i,next(-1)))")
    change(
        "replies[i].step(next(i-lanes))", "replies[i].step(adjust(t,i,next(i-lanes)))"
    )
    change(
        "for(int i=0;i<n;i++) replies[i].output(vocab,difference(round,ids[i],prompts[i],replies[i]));",
        """for(int i=0;i<n;i++) {
            int delta=difference(round,ids[i],prompts[i],replies[i]);
            require(delta==(round ? 0 : -1),"Native rollback changed");
            require(policy.empty() || (replies[i].path.size()>=policy.size() &&
                std::equal(policy.begin(),policy.end(),replies[i].path.begin())),"Policy was incomplete");
            replies[i].output(vocab,changed[i]);
        }""",
    )
    model = (
        m.SCRIPT.with_suffix(".inc")
        .read_text()
        .split("struct Model {")[1]
        .split("} // namespace")[0]
    )
    model = model.replace(
        "d={ctx,batch,vocab,{},{}};", "d={ctx,batch,vocab,{},{},{},{}};"
    )
    return (
        txt
        + "\nnamespace {\nstruct Model {"
        + model
        + "\n}\n"
        + SCRIPT.with_suffix(".inc").read_text()
    )


def build_config():
    return {
        "source": digest(source()),
        "program": checksum(SCRIPT),
        "runtime": p.runtime(),
        "training": checksum(g.SCRIPT),
    }


def built(file=BUILT):
    data = m.c.load(file, build_config())
    if (
        data != {"executable": checksum(EXE)}
        or EXE.with_suffix(".cpp").read_text() != source()
    ):
        raise ValueError("Changed local binary")
    return data


def build():
    if BUILT.exists():
        return built()
    ROOT.mkdir(exist_ok=True, parents=True)
    cfg = build_config()
    cpp = EXE.with_suffix(".cpp")
    cpp.write_text(source())
    p.p.BUILD.build(cpp, EXE)
    if subprocess.check_output([EXE], env=p.env(), text=True) != "Policy checked\n":
        raise ValueError("Native self-check failed")
    m.c.save(BUILT, cfg, {"executable": checksum(EXE)}, built)


def paths(w):
    DIMS[w]
    files = m.j.files(w, m.j.JOINT)
    cfg = m.b.pin(w, m.j.JOINT)
    if [checksum(q) for q in files] != [cfg["model"], cfg["adapter"]] or sum(
        q.stat().st_size for q in files
    ) != cfg["bytes"]:
        raise ValueError("Wrong deployment")
    return files


def artifact(mode):
    return ROOT / ("vote-" + VOTES[mode] + ".json")


def recipe(mode):
    return {
        "train": VOTES[mode],
        "dev": read(m.marker(m.WIDE))["digest"],
        "build": built(),
        "driver": build_config(),
        "files": m.b.pin(VOTES[mode], m.j.JOINT),
        "policy_length": g.LIMIT,
    }


def pack(tokens):
    if len(tokens) != g.LIMIT or any(
        type(i) != int or not 0 <= i < 131072 or i in (2, 35) for i in tokens
    ):
        raise ValueError("Invalid consensus or closure inside work")
    return CONTROL.pack(*tokens)


def policy(mode, file=None):
    data = m.c.load(file or artifact(mode), recipe(mode))
    counts = data["support"]
    f = artifact(mode).with_suffix(".bin")
    if (
        checksum(f) != data["sha256"]
        or len(counts) != g.LIMIT
        or any(type(i) != int or not 1 <= i <= 24 for i in counts)
        or (mode == FIXED and min(counts) != 24)
    ):
        raise ValueError("Broken policy or inconsistent votes")
    tokens = CONTROL.unpack(f.read_bytes())
    pack(tokens)
    return tokens


def fit(mode):
    dest = artifact(mode)
    if dest.exists():
        return policy(mode)
    cfg = recipe(mode)
    w = VOTES[mode]
    _, ids, _, _ = m.aligned(m.WIDE)
    if len(ids) != 24:
        raise ValueError("Wrong development panel")
    files = paths(w)
    with dest.with_suffix(".log").open("w") as err:
        out = subprocess.run(
            [EXE, *files, str(DIMS[w]), "fit"],
            input="".join(" ".join(map(str, [len(x), *x])) + "\n" for x in ids),
            env=p.env(),
            check=True,
            stdout=subprocess.PIPE,
            text=True,
            stderr=err,
        )
    lines = out.stdout.splitlines()
    if lines[0] != "READY" or lines[-1] != "VERIFIED" or len(lines) != g.LIMIT + 2:
        raise ValueError("Incomplete training")
    tokens, counts = [], []
    for line in lines[1:-1]:
        key, t, v = line.split()
        if key != "VOTE":
            raise ValueError("Not an aggregate")
        tokens.append(int(t))
        counts.append(int(v))
    paths(w)
    result = dest.with_suffix(".bin")
    result.write_bytes(pack(tokens))
    m.c.save(
        dest,
        cfg,
        {"sha256": checksum(result), "support": counts},
        lambda f: policy(mode, f),
    )
    print(
        "Verified policy",
        mode,
        "support",
        min(counts),
        max(counts),
        "bytes",
        result.stat().st_size,
        flush=True,
    )


def marker(w):
    DIMS[w]
    return ROOT / (w + "-play.json")


def config(w):
    DIMS[w]
    return {
        "build": built(),
        "runtime": build_config(),
        "model": m.b.pin(w, m.j.JOINT),
        "panel": read(g.SEAL)["digest"],
        "tokenizer": read(g.INPUTS)["digest"],
        "policies": {k: read(artifact(k))["digest"] for k in VOTES},
        "order": list(g.ARMS),
        "budget": live.BUDGET,
    }


def final(requests):
    flags = {q.count("\n") >= 3 for system, q in requests if system == live.GAME}
    if len(flags) != 1 or not all(s == live.GAME for s, _ in requests):
        raise ValueError("Inconsistent game stage")
    return flags.pop()


def session(proc, mode, tokens, inputs):
    _, games, mapping = inputs
    calls = []
    changes = []
    seen = 0

    def batch(requests):
        nonlocal seen
        opening = tokens if final(requests) else ()
        round_id = {FREE: 0, RESET: 1}.get(mode, 2)
        lines = [" ".join(map(str, [round_id, len(requests), len(opening), *opening]))]
        for req in requests:
            ids = mapping[req]
            lines.append(
                " ".join(map(str, [seen if round_id != 2 else -1, len(ids), *ids]))
            )
            seen += 1
        proc.stdin.write("\n".join(lines) + "\n")
        proc.stdin.flush()
        replies = []
        for _ in requests:
            v, n = p.prediction(proc.stdout.readline())
            if not 0 <= n <= len(opening):
                raise ValueError("Unexpected intervention")
            changes.append(n)
            replies.append(v)
        return replies

    player = live.Timed(batch, live.BATCH, calls)
    rows = live.play(player, games, budget=live.BUDGET, record_final=True)
    return {"games": rows, "calls": calls, "changes": changes}


def validate(inputs, runs, buffers):
    if (
        set(runs) != set(g.ARMS)
        or set(buffers) != {"compute", "model", "KV", "adapter"}
        or any(not 0 < v < 10000 for v in buffers.values())
    ):
        raise ValueError("Missing measurements")
    _, games, _ = inputs
    baseline = runs[FREE]

    def replies(z):
        return [v for _, batch in z["calls"] for v in batch]

    original = replies(baseline)
    n = len(games) + sum(bool(r["moves"]) for r in baseline["games"])
    for mode, data in runs.items():
        rows = data["games"]
        g.validate(games, rows)
        obs = [(z["history"], z["moves"]) for z in rows]
        if (
            obs != [(z["history"], z["moves"]) for z in baseline["games"]]
            or obs[::2] != obs[1::2]
        ):
            raise ValueError("Observation mismatch")
        calls = data["calls"]
        items = replies(data)
        if (
            any(not 0 < dt < 3600 or not 1 <= len(batch) <= 12 for dt, batch in calls)
            or any(
                type(count) != int
                or not 1 <= count <= 768
                or state not in ("closed", "early", "limit")
                or (state == "limit" and count <= 744)
                for count, state in items
            )
            or len(items) != n + sum(len(r["moves"]) == 2 for r in rows)
            or items[:n] != original[:n]
        ):
            raise ValueError("Incorrect game accounting")
        changes = data["changes"]
        if (
            len(changes) != len(items)
            or any(changes[:n])
            or any(type(k) != int or not 0 <= k <= g.LIMIT for k in changes)
            or (mode not in VOTES and any(changes))
        ):
            raise ValueError("Invalid policy use")
        if mode == RESET and (items != original or rows != baseline["games"]):
            raise ValueError("Rollback mismatch")
        if not any(changes) and (items != original or rows != baseline["games"]):
            raise ValueError("No-op changed answers")


def checked(w, file=None):
    cfg = config(w)
    inputs = g.dataset()
    for k in VOTES:
        policy(k)
    result = m.c.load(file or marker(w), cfg)
    validate(inputs, result["arms"], result["buffers"])
    if not math.isfinite(result["seconds"]) or not 0 < result["seconds"] < 86400:
        raise ValueError("Bad elapsed time")
    return result


def play(w):
    dest = marker(w)
    if dest.exists():
        return checked(w)
    cfg = config(w)
    inputs = g.dataset()
    files = paths(w)
    policies = {k: policy(k) for k in VOTES}
    log = dest.with_suffix(".log")
    start = time.monotonic()
    runs = {}
    with (
        log.open("w") as err,
        subprocess.Popen(
            [EXE, *files, str(DIMS[w]), "play"],
            text=True,
            env=p.env(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=err,
        ) as proc,
    ):
        try:
            if proc.stdout.readline().strip() != "READY":
                raise ValueError("Load failed")
            for mode in g.ARMS:
                runs[mode] = session(proc, mode, policies.get(mode, ()), inputs)
                print(
                    w, mode, "completed", len(runs[mode]["games"]), "games", flush=True
                )
            proc.stdin.close()
            if proc.stdout.read().strip() != "VERIFIED" or proc.wait() != 0:
                raise ValueError("Native verification missing")
        finally:
            if proc.poll() is None:
                proc.terminate()
    elapsed = time.monotonic() - start
    raw = log.read_text(errors="replace")
    if raw.count("offloaded 27/27 layers to GPU") != 1:
        raise ValueError("Unexpected placement")
    data = {"arms": runs, "buffers": budgets(raw, w, adapter=True), "seconds": elapsed}
    paths(w)
    m.c.save(dest, cfg, data, lambda f: checked(w, f))
    print("Verified autonomous play", w, round(elapsed, 2), flush=True)


def jobs():
    from campaign import Work

    yield Work(
        "opening-compile",
        BUILT,
        ("flock", ".local/action-fit.lock", "python3", "-B", SCRIPT.name, "build"),
        (g.SEAL,),
    )

    def launch(s):
        return (*m.c.d.job().command[:-2], SCRIPT.name, s)

    for k in VOTES:
        yield Work(
            "opening-vote-" + k, artifact(k), launch(k), (BUILT, m.marker(m.WIDE))
        )
    for w in WIDTHS:
        yield Work(
            "opening-play-" + w,
            marker(w),
            launch(w),
            (BUILT, g.SEAL, g.INPUTS, *(artifact(k) for k in VOTES)),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        (task,) = sys.argv[1:]
        if task == "build":
            build()
        elif task in VOTES:
            fit(task)
        else:
            play(task)
