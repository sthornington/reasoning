"""Select a shared residual slice with all surviving quantization groups intact."""

import math
import random
from pathlib import Path
from statistics import fmean

import dense_codes as codes
import dense_recover_capture as c
from binding_portable import checksum
from followups import row
from width_study import read

ROOT = c.ROOT / "residual-width"
PLAN = ROOT / "plan.json"
FULL, CUT, WIDTH, BLOCKS = 3072, 256, 2816, 12
SEED = 718240
PAIR, ENERGY, WORST, RANDOM = ARMS = ("paired", "quiet", "worst", "random")
START = "**Can the residual stream lose a block of 256 coordinates?**"


def config():
    return {
        "plan": checksum(Path(__file__)),
        "source": read(c.SEEN)["digest"],
        "inputs": c.d.PIN,
        "views": checksum(Path(codes.__file__)),
        "seed": SEED,
    }


def choose(table):
    if len(table) != BLOCKS or any(
        len(v) != 8 or not all(math.isfinite(x) and x >= 0 for x in v) for v in table
    ):
        raise ValueError("Invalid mask costs")
    candidates = range(BLOCKS)
    change = [max(v[4:]) for v in table]
    pick = {
        PAIR: min(candidates, key=change.__getitem__),
        ENERGY: min(candidates, key=lambda i: fmean(table[i][:4])),
        WORST: max(candidates, key=change.__getitem__),
    }
    pick[RANDOM] = random.Random(SEED).choice(
        [i for i in candidates if i not in pick.values()]
    )
    return pick


def checked(path=PLAN):
    data = c.load(path, config())
    choose(data["check"])
    if choose(data["fit"]) != data["selected"]:
        raise ValueError("Changed criteria")
    return data


def gains(q):
    tables = {t.name: t.data for t in q.tensors}
    names = [
        key
        for i in range(26)
        for key in (
            f"blk.{i}.ffn_norm.weight",
            f"blk.{i + 1}.attn_norm.weight" if i < 25 else "output_norm.weight",
        )
    ]
    return [tables[n].reshape(FULL) for n in names]


def reads(x, gain, epsilon, cut=None):
    import numpy as np

    if x.shape[1] != FULL or gain.shape != (FULL,) or not 0 < epsilon < 1:
        raise ValueError("Wrong residual dimensions")
    data = x.astype(float, copy=True)
    n = FULL
    if cut is not None:
        if cut not in range(BLOCKS):
            raise ValueError("Invalid residual block")
        data[:, cut * CUT : (cut + 1) * CUT] = 0
        n = WIDTH
    denom = np.sqrt(np.einsum("ij,ij->i", data, data) / n + epsilon)
    data /= denom[:, None]
    data *= gain
    return data


def score(raw, scales, eps):
    import numpy as np

    total = np.zeros((BLOCKS, 8))
    for site, g in enumerate(scales):
        x = raw[:, site * FULL : (site + 1) * FULL]
        truth = reads(x, g, eps)

        def squared(a):
            return np.array([np.einsum("ij,ij", v, v) for v in codes.views(a)])

        mass = squared(truth)
        if not np.all(mass > 0):
            raise ValueError("No signal")
        for j in range(BLOCKS):
            total[j] += squared(reads(x, g, eps, j) - truth) / mass
    return (total / len(scales)).tolist()


def prepare():
    import numpy as np

    import bit_tensors as bt

    if PLAN.exists():
        return checked()
    cfg = config()
    c.verify_source()
    c.checked()
    gg = bt.library()
    q = gg.GGUFReader(str(c.BASE))
    eps = float(q.fields["mistral3.attention.layer_norm_rms_epsilon"].contents())
    cache = np.memmap(c.BINARY, mode="r", dtype="<f4", shape=(768, c.trace.STRIDE // 4))
    scales = gains(q)
    fit = score(cache[:512], scales, eps)
    selected = choose(fit)
    print("Fixed groups", selected, flush=True)
    check = score(cache[512:], scales, eps)
    if config() != cfg:
        raise ValueError("Changed during selection")
    ROOT.mkdir(exist_ok=True, parents=True)
    c.save(PLAN, cfg, {"fit": fit, "check": check, "selected": selected}, checked)
    print("Verified normalized read errors", flush=True)


def report():
    if not PLAN.is_file():
        return []
    v = checked()
    choices = v["selected"]
    check = v["check"]
    best = max(check[choices[PAIR]][4:])
    passed = all(best < max(check[choices[k]][4:]) for k in (ENERGY, RANDOM))
    rows = []
    for i, (a, b) in enumerate(zip(v["fit"], check, strict=True)):
        names = ", ".join(k for k in ARMS if choices[k] == i)
        rows.append(
            row(
                i,
                names or "—",
                *(
                    f"{x:.5f}"
                    for x in (
                        fmean(a[:4]),
                        max(a[4:]),
                        fmean(b[:4]),
                        *b[4:],
                        max(b[4:]),
                    )
                ),
            )
        )
    return [
        START
        + " [Remove one of twelve aligned groups](ACTIVATIONS.md#can-we-narrow-the-shared-residual-while-keeping-every-head-and-feed-forward-channel). Numbering starts at zero. State averages normalized squared errors at 52 reads over four history types. Worst takes the highest of their four mean errors on paired changes. Prompt, Half, End and Tool are held-out change errors. These isolated reads still receive the intact model’s inputs. The paired choice "
        + ("passed" if passed else "failed")
        + " the comparison with the quiet and random choices.",
        "",
        "| Group | Choice | Fit state | Fit worst | Check state | Prompt | Half | End | Tool | Check worst |",
        "|---:|---|" + "---:|" * 8,
        *rows,
        "",
    ]


def job():
    from campaign import Work

    return Work(
        "stream-select",
        PLAN,
        ("flock", ".local/action-fit.lock", "./run-block-cut", "--stream-plan"),
        (c.SEEN,),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        prepare()
