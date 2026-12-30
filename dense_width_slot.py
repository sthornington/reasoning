"""Transport a frozen scalar response across a physical reduction in FFN width."""

import math
import sys
from pathlib import Path

import dense_parent_slot as u
from binding_portable import checksum
from skills_probe import digest
from width_study import read

m, w, s, b = u.m, u.w, u.s, u.b
z, q, f, c = m.z, m.q, m.f, m.t.c
pack = b.t.a.p
ROOT = u.ROOT / "width"
WIDTHS = (s.LOCAL, s.CONDITIONAL)
FIT, COPY, ROLL, EMPTY = ARMS = ("paired", "slice", "shifted", "empty")
ROLES = (96, 96, 96, 96, 128, 128, 128)
RIDGE = 0.01


def folder(k):
    if k not in WIDTHS:
        raise ValueError("Expected a physically narrowed file")
    return ROOT / k


def plan(k):
    return folder(k) / "plan.json"


def result(k):
    return folder(k) / "replay.json"


def adapter(k, arm):
    if arm not in ARMS:
        raise ValueError("Unknown treatment")
    return folder(k) / (arm + ".gguf")


def columns(k):
    folder(k)
    removed = pack.files()["layers"][25]["scores"][k]["drop"]
    keep = [i for i in range(8448) if i // 256 not in removed]
    if len(keep) != 5888 or b.t.a.sizes(k) != len(keep):
        raise ValueError("Changed retained coordinates")
    return keep


def config(k):
    return {
        "driver": [checksum(Path(x.__file__)) for x in (m, w, u, pack, z, f)],
        "program": checksum(Path(__file__)),
        "target": read(u.FIRST)["digest"],
        "donor": u.planned()["files"][m.NEW],
        "wide": s.files(s.WIDE)[1],
        "student": s.files(k)[1],
        "layout": k,
        "columns": digest(columns(k)),
        "calibration": digest(w.fit_inputs(w.m.checked()["tokens"][1])),
    }


def corrections(x, y, start, groups=ROLES):
    """Match the lost scalar response. Rotate residuals only within each role."""
    import torch

    if (
        x.ndim != 2
        or x.shape != (sum(groups), start.numel())
        or y.shape != (len(x),)
        or start.ndim != 1
        or min(groups) < 2
    ):
        raise ValueError("Wrong calibration matrix")
    x, y, start = x.double(), y.double(), start.double()
    remaining = y - x @ start
    shifted = torch.cat([v.roll(len(v) // 2) for v in remaining.split(groups)])
    gram = x @ x.T
    scale = gram.diagonal().mean()
    if not scale.isfinite() or scale <= 0:
        raise ValueError("Empty input")
    gram.diagonal().add_(RIDGE * scale)
    delta, control = (
        x.T @ torch.linalg.solve(gram, torch.stack([remaining, shifted], dim=1))
    ).T
    if not (0 < delta.norm() < math.inf and 0 < control.norm() < math.inf):
        raise ValueError("Degenerate response")
    return delta, control * (delta.norm() / control.norm())


def candidates(cut, donor, keep, compact, target):
    import torch

    x, y = donor
    start = x[-1, keep].clone()
    if len(keep) != len(set(keep)) or sorted(keep) != keep or min(keep) < 0:
        raise ValueError("Unordered columns")
    delta, control = corrections(compact, target, start)
    values = {
        FIT: (start.double() + delta).to(start),
        COPY: start,
        ROLL: (start.double() + control).to(start),
    }
    output = {EMPTY: cut}
    for arm, key in values.items():
        pair = (torch.zeros_like(cut[0]), y)
        pair[0][-1].copy_(key)
        output[arm] = u.transplant(cut, pair)
    return output


def verify_vectors(pairs, donor, keep):
    import torch

    a, b = pairs[EMPTY]
    start = donor[0][-1, keep]
    if a[-1].count_nonzero() or not torch.equal(pairs[COPY][0][-1], start):
        raise ValueError("Incorrect slice or deletion")
    for arm in (FIT, COPY, ROLL):
        x, y = pairs[arm]
        if not (
            torch.equal(a[:-1], x[:-1])
            and torch.equal(b[:, :-1], y[:, :-1])
            and torch.equal(y[:, -1], donor[1][:, -1])
        ):
            raise ValueError("Changed shared terms")
    norms = [
        float((pairs[arm][0][-1].double() - start.double()).norm())
        for arm in (FIT, ROLL)
    ]
    if not (0 < norms[0] < math.inf and math.isclose(*norms, rel_tol=0.005)):
        raise ValueError("Unequal correction sizes")
    return norms


def planned(k, file=None):
    data = c.load(file or plan(k), config(k))
    energy = data["energy"]
    files = data["files"]
    original = s.files(k)[0][1]
    if (
        set(files) != set(ARMS)
        or len(set(files.values()) | {checksum(original)}) != 5
        or len(energy) != 4
        or energy != sorted(energy, reverse=True)
        or not math.isclose(sum(energy), 1)
        or energy[-1] < 0
        or len(data["norms"]) != 2
        or not 0 < data["norms"][0] < math.inf
        or not math.isclose(*data["norms"], rel_tol=0.005)
        or not 0 < data["scale"] < math.inf
    ):
        raise ValueError("Invalid transfer")
    for arm, sha in files.items():
        path = adapter(k, arm)
        if checksum(path) != sha or path.stat().st_size != original.stat().st_size:
            raise ValueError("Changed adapter")
    return data


def load(gg, k, source, device="cuda"):
    import torch

    from dense_count_fit import load as load_raw
    from dense_quiet_fit import rank

    folder(k)
    bank = load_raw(gg, source)
    pairs = []
    for j in f.SITES:
        prefix = q.m.base.b.f.o.names(j)[2]
        a, out = (
            torch.from_numpy(bank.pop(prefix + suffix)).to(device)
            for suffix in (".lora_a", ".lora_b")
        )
        r = rank(k, j)
        if (
            a.shape != (r, b.t.a.sizes(k))
            or out.shape != (q.m.HIDDEN, r)
            or a.dtype != torch.float16
            or out.dtype != torch.float16
        ):
            raise ValueError("Unexpected physical adapter shape")
        pairs.append((a, out))
    if bank or len(pairs[-1][0]) != 4:
        raise ValueError("Unexpected adapter sites")
    return pairs


def apply_pair(value, pair):
    """Apply the GGUF scale after both multiplications to avoid FP16 underflow."""
    from torch.nn import functional

    a, b = pair
    if len(a) not in (4, 8) or b.shape[1] != len(a):
        raise ValueError("Unknown rank")
    return (8 / len(a)) * functional.linear(
        functional.linear(value, a.to(value)), b.to(value)
    )


def predict(engine, params, batches, token=None, other=None, mode=f.BOTH):
    from contextlib import ExitStack

    import torch

    captured, choices = [], []

    def hook(j, pair, control):
        def apply(module, args, out):
            pos = tuple(batch[1][:2])
            if token is None and j == 25:
                captured.append(args[0][pos].detach().float())
            branch = apply_pair(args[0], pair)
            if j != 25 or control is None:
                return out + branch
            return f.apply_at(out, branch, apply_pair(args[0], control), pos, mode)

        return apply

    if other is not None and not all(
        torch.equal(a, b)
        for x, y in zip(params[:-1], other[:-1], strict=True)
        for a, b in zip(x, y, strict=True)
    ):
        raise ValueError("Earlier factors differ")
    with ExitStack() as stack:
        for j, pair in zip(f.SITES, params, strict=True):
            down = q.core.layers_of(engine)[j].mlp.down_proj
            stack.enter_context(
                down.register_forward_hook(hook(j, pair, other[-1] if other else None))
            )
        for batch in batches:
            scores = q.forward(engine, batch)
            if token is not None:
                choices.extend(
                    [i, v]
                    for i, v in zip(
                        scores.argmax(1).tolist(),
                        w.odds(scores, token).tolist(),
                        strict=True,
                    )
                )
    return choices if token is not None else torch.cat(captured)


def install(engine, book):
    return z.r.trade.b.f.apply(engine, book, [], sites=[])


def signal(features, row):
    return features.double() @ row.double()


def prepare(gg, engine, parent, book, k, token, donor):
    import torch

    cfg = config(k)
    openings, guards = w.fit_inputs(token)
    ids = openings + guards
    if len(openings) != 96 or len(ids) != sum(ROLES) or f.SITES[-1] != 25:
        raise ValueError("Changed training design")
    wide = m.collect(engine, parent, ids)
    target = signal(wide, donor[0][-1])
    narrow = load(gg, k, s.files(k)[0][1])
    with install(engine, book):
        compact = predict(engine, narrow, f.batches(engine, ids))
        cut, _, _, energy = m.remove(narrow[-1], compact[len(openings) :])
        pairs = candidates(cut, donor, columns(k), compact, target)
        norms = verify_vectors(pairs, donor, columns(k))
        files, reloaded = {}, {}
        batches = f.batches(engine, openings)
        original = predict(engine, narrow, batches, token)
        for arm in ARMS:
            params = [*narrow[:-1], pairs[arm]]
            expected = predict(engine, params, batches, token)
            saved = q.fit.down_lora.export(
                gg, adapter(k, arm), params, layers=f.SITES, alpha=8
            )
            if not all(
                torch.equal(a, b)
                for p, r in zip(params, saved, strict=True)
                for a, b in zip(p, r, strict=True)
            ):
                raise ValueError("Changed export")
            f.replay(expected, predict(engine, saved, batches, token))
            reloaded[arm] = saved[-1]
            files[arm] = checksum(adapter(k, arm))
        verify_vectors(reloaded, donor, columns(k))
        f.replay(original, predict(engine, narrow, batches, token))
    data = {
        "energy": energy,
        "norms": norms,
        "scale": float(target[:96].square().mean()),
        "files": files,
    }
    c.save(plan(k), cfg, data, lambda file: planned(k, file))
    print("Verified four same-size exports", k, energy, norms, flush=True)


def replay_config(k):
    return {
        "spec": config(k),
        "files": planned(k)["files"],
        "plan": read(plan(k))["digest"],
        "held": digest(w.held(w.m.checked()["tokens"][1])),
    }


def validate(data):
    if set(data) != set(w.SPLITS):
        raise ValueError("Missing measurement")
    for group, count in w.SPLITS.items():
        panel = data[group]
        if set(panel) != set(ARMS) or len({v[0] for v in panel.values()}) != 1:
            raise ValueError("Missing file or inconsistent original")
        for a, b, n, err in panel.values():
            if not all(type(v) is int and 0 <= v <= count for v in (a, b, n)) or not (
                abs(a - b) <= n <= min(count, 2 * count - a - b) and 0 <= err < math.inf
            ):
                raise ValueError("Inconsistent counts or error")


def checked(k, file=None):
    data = c.load(file or result(k), replay_config(k))
    validate(data)
    return data


def run(k):
    import torch

    if result(k).exists():
        return checked(k)
    folder(k).mkdir(parents=True, exist_ok=True)
    u.inspected()
    s.verify(s.WIDE)
    base, source = s.verify(k)
    if base.stat().st_size >= s.files(s.WIDE)[0][0].stat().st_size:
        raise ValueError("Expected a smaller deployment")
    token = w.m.checked()["tokens"][1]
    gg, engine, parent = z.load()
    donor = w.load(gg, u.adapter(m.NEW))[-1]
    original = q.m.base.fingerprint(engine.model)
    book = q.m.base.decode(gg, base, s.files(k)[1]["model"])
    with torch.no_grad():
        if not plan(k).exists():
            prepare(gg, engine, parent, book, k, token, donor)
        cfg = replay_config(k)
        scale = planned(k)["scale"]
        held = w.held(token)
        targets = {
            key: signal(m.collect(engine, parent, ids), donor[0][-1])
            for key, ids in held.items()
        }
        narrow = load(gg, k, source)
        weights = {arm: load(gg, k, adapter(k, arm)) for arm in ARMS}
        verify_vectors({a: v[-1] for a, v in weights.items()}, donor, columns(k))
        data = {}
        with install(engine, book):
            for key, ids in held.items():
                features = predict(engine, narrow, f.batches(engine, ids))
                batches = f.batches(engine, ids)
                before = predict(engine, narrow, batches, token)
                empty = predict(engine, weights[EMPTY], batches, token)
                panel = {}
                for arm, params in weights.items():
                    after = (
                        empty
                        if arm == EMPTY
                        else predict(engine, params, batches, token)
                    )
                    if arm == FIT:
                        for mode, expected in ((f.LAST, after), (f.PAST, empty)):
                            f.replay(
                                expected,
                                predict(
                                    engine, weights[EMPTY], batches, token, params, mode
                                ),
                            )
                    a, b, _, _, changes, _ = w.summary(before, after, token)
                    gap = signal(features, params[-1][0][-1]) - targets[key]
                    panel[arm] = [a, b, changes, float(gap.square().mean() / scale)]
                f.replay(before, predict(engine, narrow, batches, token))
                data[key] = panel
                print("Replayed", k, key, panel, flush=True)
    if q.m.base.fingerprint(engine.model) != original:
        raise ValueError("Failed to restore original parameters")
    c.save(result(k), cfg, data, lambda file: checked(k, file))


def job(k):
    from campaign import Work

    return Work(
        "width-slot-" + k,
        result(k),
        ("./torch-run", "dense_width_slot.py", k),
        (u.FIRST, pack.DONE, m.DONE),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
