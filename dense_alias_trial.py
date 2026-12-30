"""Student reasoning with a matched controller and deterministic identifier changes."""

import sys
from functools import lru_cache
from pathlib import Path

import dense_alias_direct as direct
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

s = direct.s
r, a = s.r, s.a
fit = s.trial.fit
BASE = "plain"
COUNT = "count"
BIASES = "thresholds"
RESET = "reopen"
ORDER = (BASE, fit.BASE, fit.GAIN, fit.BONUS, COUNT, BIASES, RESET)


def marker(k):
    if k not in ORDER:
        raise ValueError(k)
    return s.ROOT / "student" / (k + ".json")


@lru_cache(maxsize=1)
def inputs():
    panel = [a.parse(text) for uid, text, gold in s.checked()]
    aliases = []
    for u, v in zip(panel[::2], panel[1::2], strict=True):
        first = s.substitute(u, s.ALIASES)
        if first != s.substitute(v, s.ALIASES):
            raise ValueError("Nonisomorphic questions")
        aliases.append(first)
    return [*panel[::2], *panel[1::2], *aliases]


def config(k):
    marker(k)
    trained = fit.records()
    truth = fit.f.records()
    return {
        "version": 1,
        "source": checksum(Path(__file__)),
        "case": digest(inputs()),
        "probe": a.config(),
        "key": k,
        "adapter": checksum(fit.path(k))
        if k in (fit.BASE, fit.GAIN, fit.BONUS)
        else None,
        "yes": truth["bias"] if k == BIASES else 0.0,
        "two": trained["bonus"] if k in (fit.BONUS, COUNT, BIASES) else 0.0,
    }


def act(cfg, fn):
    def engine(stage, ps):
        raw = fn(stage, ps)
        bonus = cfg["two"]
        if stage == "count" and bonus:
            return {
                **raw,
                "rows": [
                    [n, t, [*u[:4], u[4] + bonus, *u[5:]]] for n, t, u in raw["rows"]
                ],
            }
        return raw

    return r.act(inputs(), engine, cfg["yes"])


def checked(k, file=None):
    doc = read(file or marker(k))
    data = doc["data"]
    cfg = config(k)
    if (
        doc["config"] != cfg
        or doc["digest"] != digest(data)
        or set(data) != set(r.STAGES)
    ):
        raise ValueError("Changed alias record")
    results = act(cfg, lambda stage, prompts: data[stage])
    if k in (RESET, COUNT, BIASES, fit.BONUS):
        same = fit.BASE if k == fit.BONUS else BASE
        reference = read(marker(same))
        if (
            reference["config"] != config(same)
            or digest(reference["data"]) != reference["digest"]
        ):
            raise ValueError("Changed control")
        for stage in r.STAGES[: (3 if k == RESET else 1 if k == BIASES else 2)]:
            if data[stage]["rows"] != reference["data"][stage]["rows"]:
                raise ValueError("Changed scores before applying thresholds")
    return results


def run(k):
    dest = marker(k)
    if dest.exists():
        checked(k)
        return
    dest.parent.mkdir(exist_ok=True)
    cfg = config(k)
    if checksum(a.t.model(a.t.BASE)) != cfg["probe"]["model"]:
        raise ValueError("Changed model")
    adapter = fit.path(k) if cfg["adapter"] else None
    data = {}

    def engine(stage, prompts):
        print(k, stage, len(prompts), flush=True)
        data[stage] = a.run(prompts, "alias-" + k + "-" + stage, adapter)
        return data[stage]

    act(cfg, engine)
    if config(k) != cfg or checksum(a.t.model(a.t.BASE)) != cfg["probe"]["model"]:
        raise ValueError("Changed inputs")
    temp = dest.with_suffix(".pending")
    write(temp, {"config": cfg, "data": data, "digest": digest(data)})
    checked(k, temp)
    temp.replace(dest)
    print("Verified", k, len(inputs()), "decisions", flush=True)


def jobs():
    from campaign import Work

    prev = direct.marker(direct.STUDENT)
    for k in ORDER:
        yield Work(
            "alias-trial-" + k,
            marker(k),
            (*a.d.job().command[:-2], "dense_alias_trial.py", k),
            (s.SEAL, fit.DONE, prev),
        )
        prev = marker(k)


if __name__ == "__main__":
    run(sys.argv[1])
