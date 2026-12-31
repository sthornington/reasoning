"""Fresh cutoff and month interventions with new reports and a wording shift."""

import sys
from pathlib import Path

import dense_cutoff_trial as trial
from binding_portable import checksum
from skills_probe import digest
from width_study import read

original, old, native = trial.tap, trial.data, trial.native
clone = original.cap.parent.isolated
tap = clone(original)
data = tap.data = clone(old)
data.SEED = 901257
data.NAMES = (
    "Slate",
    "Amber",
    "Pearl",
    "Jade",
    "Opal",
    "Flint",
    "Garnet",
    "Quartz",
    "Topaz",
    "Onyx",
    "Marble",
    "Ruby",
    "Coral",
    "Silver",
    "Copper",
    "Iron",
)
data.ROOT = trial.rank.ROOT / "new"
data.READY = data.ROOT / "inputs.json"
PEAK = tap.PEAK
STUDY = Path(__file__)
ARMS = ("head9", "head8", *trial.rank.ARMS)
N = 192


def blocks():
    oldcards = {q["card"] for q in old.fresh()}
    if set(data.NAMES) & set(old.NAMES):
        raise ValueError("Station reused")
    questions = list(data.fresh())
    for j in range(16):
        for i in range(12):
            q = questions[8 * j + (i if i < 8 else i % 2)]
            if q["identity"] != j or q["card"] in oldcards:
                raise ValueError("Wrong station or card")
            text = q["user"].replace("2014-", "2018-")
            if j >= 8:
                text = text.replace(
                    "the maximum water depth in the sample month",
                    "the reported maximum depth for the month on the card",
                )
            kind = "same"
            if i >= 8:
                kind = "conflict" if i < 10 else "equal"
                orig = q["value"] - q["step"]
                mid = orig // 10 * 10 + 2 + (j % 6)
                left = 1 if j & 1 else -1
                right = -left if kind == "conflict" else left
                step = left if q["early"] else right
                lines = text.splitlines()
                for line, prev, new in (
                    (0, orig, mid),
                    (2, orig + q["left"], mid + left),
                    (3, orig + q["right"], mid + right),
                ):
                    a = f"{prev / 10:.1f} meters"
                    if lines[line].count(a) != 1:
                        raise ValueError("Quantity absent")
                    lines[line] = lines[line].replace(a, f"{new / 10:.1f} meters")
                text = "\n".join(lines)
                q = {
                    **q,
                    "value": mid + step,
                    "step": step,
                    "left": left,
                    "right": right,
                    "gold": "YES" if (step > 0) == (" over " in text) else "NO",
                }
            yield j, kind, {**q, "user": text}


def cases():
    return (q for _, _, q in blocks())


def config():
    return {
        "program": checksum(STUDY),
        "base": old.cfg(),
        "original": read(old.READY)["digest"],
        "replication": digest(list(blocks())),
    }


def samples(prompts):
    ids = read(old.prior.trial.capture().stage(PEAK).marker(PEAK))["data"]["tokens"]
    if tuple(ids[4:14]) != old.DIGITS or ids[3] != 1046 or len(prompts) != N:
        raise ValueError("Changed vocabulary")
    for (station, kind, q), tokens in zip(blocks(), prompts, strict=True):
        slots = old.positions(tokens)
        center = q["value"] - q["step"]
        amounts = [center, center + q["left"], center + q["right"]]
        which = 1 if q["early"] else 2
        if (
            len({v // 10 for v in amounts}) != 1
            or amounts[which] != q["value"]
            or [tokens[t] for t in slots] != [old.DIGITS[v % 10] for v in amounts]
        ):
            raise ValueError("Incorrect measurement")
        for word in ("YES", "NO"):
            prefix = tap.cap.source.labels(f"{word} {q['card']} {center // 10}.0", ids)[
                :-2
            ]
            yield station, kind, tokens + prefix, slots, which, amounts


def checked(path=data.READY):
    xs = data.validate(tap.c.load(path, config()))
    if {tuple(x[2]) for x in xs} & {tuple(x[2]) for x in old.checked()}:
        raise ValueError("Reused discovery prefix")
    return xs


data.samples, data.cfg, data.checked = samples, config, checked


def prepare():
    if data.READY.exists():
        return checked()
    train = old.source.training
    tok = train.tokenizer()
    if train.encode(tok, old.fresh()) != tap.c.load(old.READY, old.cfg()):
        raise ValueError("Tokenizer changed")
    prompts = train.encode(tok, cases())
    data.ROOT.mkdir(parents=True, exist_ok=True)
    tap.c.save(data.READY, config(), prompts, checked)
    print("Verified new histories", N, flush=True)


def stage(arm):
    if arm not in ARMS:
        raise ValueError("Unknown site")
    own = arm.startswith("head")
    study = clone(native if own else trial)
    study.tap = tap
    study.data = data
    if own:
        key = int(arm[-1])
        initial = study.cfg

        def cfg(k):
            return {
                **initial(k),
                "repeat": config(),
                "prior_effect": read(native.marker(k))["digest"],
            }

        study.cfg = cfg
    else:
        key = arm
        initial = study.config

        def cfg(k):
            return {
                **initial(k),
                "repeat": config(),
                "prior_effect": read(trial.marker(k))["digest"],
                "new_source": read(tap.marker(PEAK))["digest"],
                "new_system": tap.setup(PEAK)[0],
            }

        study.config = cfg
        study.marker = lambda k: data.ROOT / k / "replication.json"
    return study, key


def marker(arm):
    mod, k = stage(arm)
    return mod.marker(k)


def jobs():
    from campaign import Work

    def gpu(k):
        return (*tap.cap.d.CMD[:-1], STUDY.name, k)

    yield Work(
        "cutoff-fresh-inputs",
        data.READY,
        ("flock", ".local/action-fit.lock", "./run-block-cut", "--cutoff-fresh"),
        (old.READY,),
    )
    yield Work(
        "cutoff-fresh-baseline",
        tap.marker(PEAK),
        gpu("capture"),
        (data.READY, original.marker(PEAK)),
    )
    for arm in ARMS:
        before = (
            native.marker(int(arm[-1])) if arm.startswith("head") else trial.marker(arm)
        )
        yield Work(
            "cutoff-fresh-" + arm, marker(arm), gpu(arm), (tap.marker(PEAK), before)
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if len(sys.argv) == 1:
            prepare()
        elif sys.argv[1] == "capture":
            tap.capture(PEAK)
        else:
            study, key = stage(sys.argv[1])
            study.run(key)
