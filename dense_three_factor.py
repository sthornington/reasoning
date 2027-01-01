"""Read teacher choices from the saved Joint14 states on CPU.

Run with python3 -B dense_three_factor.py in the project's NumPy environment.
The script reads local captures and prints aggregates only. Layer 13 was noticed
while inspecting both transfer panels. The training-only choices are reported
separately. Every score is a forced choice on an unedited model.
"""

import json

import dense_scale_entry_groups as grouped
import dense_scale_factor_analysis as capture
import dense_scale_reader as reader
import dense_switch_product as product
from dense_switch_fit import response

tr = capture.tr
MODEL = "joint14"
EXPLORATORY = 13
METHODS = ("direct", "two", "three", "recoded")
UNITS = ("answers", "reversals", "quartets")


def targets(qs, rows):
    """Reuse the teacher premise score, then split rule and output orientation."""
    import numpy as np

    y = product.labels(qs, rows)
    direction = np.array([1 if q.direction else -1 for q in qs])
    code = np.array([-1 if q.code == "ba" else 1 for q in qs])
    if not np.array_equal(direction * code, y[:, 2]):
        raise ValueError("Changed answer convention")
    # As in the earlier product control, negate two factors in half the groups.
    # This changes the encoding while keeping every training decision identical.
    flip = np.array([1 if product.fold(q) % 2 else -1 for q in qs])
    return np.column_stack((y[:, :3], direction, code, y[:, 3], direction * flip))


def scores(predictions):
    """Predict conventional YES over NO or A over B with no prompt metadata."""
    import numpy as np

    if (
        predictions.ndim != 2
        or predictions.shape[1] != 7
        or not np.isfinite(predictions).all()
    ):
        raise ValueError("Invalid predicted factors")
    direct, premise, rule_code, rule, code, shuffled, changed = predictions.T
    return {
        "direct": direct,
        "two": premise * rule_code,
        "three": premise * rule * code,
        "recoded": shuffled * changed * code,
    }


def four_channels(premise, rule, code):
    """Ideal SwiGLU write with four gates, shared up row and signed down rows.

    SiLU(x) + SiLU(-x) equals x tanh(x/2), increasing with |x|. The
    difference between the two even sums has the sign of rule times code.
    """
    import numpy as np

    def silu(x):
        return x * np.exp(-np.logaddexp(0.0, -x))

    plus, minus = rule + code, rule - code
    return premise * ((silu(plus) + silu(-plus)) - (silu(minus) + silu(-minus)))


def units(right, index):
    """Rows in each quartet are 00, 01, 10, 11 by premise and instruction."""
    paired = right[index].reshape(-1, 2, 2).all(axis=1)
    return right[index], paired, paired.all(axis=1)


def counts(bits):
    return {name: int(v.sum()) for name, v in zip(UNITS, bits, strict=True)}


def training_scan(states, qs, y):
    """Hold out the same whole problems as the two-factor study at each layer."""
    import numpy as np

    if len(states) != len(qs) or len(y) != len(qs):
        raise ValueError("Expected the training split alone")
    folds = np.array([product.fold(q) for q in qs])
    idx = capture.indices(qs)
    cv = []
    for layer in product.LAYERS:
        x = reader.normalize(states[:, 2 * layer])
        result = scores(product.cross(x, y, folds))
        cv.append(
            {name: counts(units(v * y[:, 0] > 0, idx)) for name, v in result.items()}
        )
    return cv


def select(cv, method):
    def key(layer):
        vals = cv[layer][method]
        return vals["quartets"], vals["reversals"], vals["answers"], -layer

    return max(range(len(cv)), key=key)


def evaluate(qs, teacher_rows, predicted):
    import numpy as np

    idx = capture.indices(qs)
    gold, teacher = [], []
    for q, (uid, text, _, done, _) in zip(qs, teacher_rows, strict=True):
        if uid != q.uid:
            raise ValueError("Teacher responses out of order")
        truth = response(q, q.answer)
        gold.append(-truth if q.code == "ba" else truth)
        teacher.append(done and response(q, text) == truth)
    gold = np.array(gold)
    raw = scores(predicted)
    if len(predicted) != len(qs):
        raise ValueError("Missing predictions")
    gates = four_channels(*predicted[:, [1, 3, 4]].T)
    if not np.array_equal(np.sign(gates), np.sign(raw["three"])):
        raise ValueError("Four-channel sign mismatch")
    wins = {m: units(v * gold > 0, idx) for m, v in raw.items()}
    ref = units(np.array(teacher), idx)
    shared = {
        m: tuple(v & t for v, t in zip(bits, ref, strict=True))
        for m, bits in wins.items()
    }
    changes = {}
    families = {}
    for kind in sorted({q.kind for q in qs}):
        mask = np.array([qs[i].kind == kind for i in idx[:, 0]])
        families[kind] = {
            m: counts(tuple(v[mask] for v in bits))
            for m, bits in {"teacher": ref, **shared}.items()
        }
    for k, name in enumerate(UNITS):
        before, after = shared["two"][k], shared["three"][k]
        gained, lost = after & ~before, before & ~after
        # Keep all three codes together when resampling a problem.
        by_kind = {kind: {} for kind in families}
        for i, gain, loss in zip(idx[:, 0], gained, lost, strict=True):
            q = qs[i]
            totals = by_kind[q.kind]
            delta = int(gain.sum()) - int(loss.sum())
            totals[q.group] = totals.get(q.group, 0) + delta
        stats = grouped.describe([list(v.values()) for v in by_kind.values()])
        changes[name] = {
            "gained": int(gained.sum()),
            "lost": int(lost.sum()),
            "grouped_95": stats[-2:],
        }
    return {
        "teacher": counts(ref),
        "correct": {m: counts(bits) for m, bits in wins.items()},
        "shared_with_teacher": {m: counts(bits) for m, bits in shared.items()},
        "by_family_shared": families,
        "three_vs_two_on_teacher_successes": changes,
    }


def run():
    """Verify the capture and freeze the training choices before scoring."""
    states, _ = capture.states(MODEL)
    train = tr.questions("train")
    n = len(train)
    rows = product.f.teacher.checked(tr.s.TRAIN)["rows"]
    y = targets(train, rows)
    if n != 288 or any(
        response(q, row[1]) != response(q, q.answer)
        for q, row in zip(train, rows, strict=True)
    ):
        raise ValueError("Expected 288 verified 120B decisions")
    cv = training_scan(states[:n], train, y)
    chosen = {m: select(cv, m) for m in ("two", "three")}
    layers = sorted({EXPLORATORY, *chosen.values()})
    fits = {layer: reader.readout(states[:n, 2 * layer], y) for layer in layers}
    panels = {}
    start = n
    seen = {q.prompt for q in train}
    sources = (tr.t, tr.trial.prior.second.other.study())
    for name, source in zip(tr.PANEL[1:], sources, strict=True):
        qs = tr.questions(name)
        teacher = source.teacher()
        if (
            list(qs) != list(teacher.s.study()[tr.s.TEST])
            or len(qs) != 384
            or any(q.prompt in seen for q in qs)
        ):
            raise ValueError("Mismatched or overlapping transfer questions")
        seen.update(q.prompt for q in qs)
        rows = teacher.checked(tr.s.TEST)["rows"]
        stop = start + len(qs)
        panels[name] = {
            layer: evaluate(
                qs, rows, reader.normalize(states[start:stop, 2 * layer]) @ weights
            )
            for layer, weights in fits.items()
        }
        start = stop
    return {
        "model": MODEL,
        "scope": "Forced choices on reused transfer panels. No weight edits or generation.",
        "exploratory_layer_after_inspecting_both_panels": EXPLORATORY,
        "training_only_layers": chosen,
        "training_out_of_fold": {layer: cv[layer] for layer in layers},
        "panels": panels,
    }


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        output = run()
    print(json.dumps(output, indent=2))
