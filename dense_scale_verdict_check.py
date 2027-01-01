"""Read-only, CPU replay of stored output changes and activity across evidence histories."""

import dense_scale_verdict_trial as trial
from route_revision import report_identifiers

fit, p, v = trial.fit, trial.p, trial.v


def matrices(gg, pair):
    return fit.d.weights({x.name: x.data for x in gg.GGUFReader(str(pair[1])).tensors})


def residuals(gg):
    import numpy as np

    p.checked(p.TEST, verify=True)
    held = v.sample(p.TEST)
    width = fit.d.h.width(fit.d.SOURCE)
    ref = np.memmap(
        p.marker(p.TEST).with_suffix(".bin"),
        dtype="<f4",
        mode="r",
        shape=(len(held), 4, p.STRIDE // 4),
    )
    x = ref[:, 0, 3 * width : 4 * width].astype(float)
    orig = ref[:, 0, 4 * width : -10].astype(float)
    trial.checked(fit.RELOAD)
    for m in fit.EDITS:
        trial.checked(m)
        vals = np.memmap(
            trial.marker(m).with_suffix(".bin"),
            dtype="<f4",
            mode="r",
            shape=(len(held) + len(trial.DUP), p.STRIDE // 4),
        )
        delta = vals[: len(held), 4 * width : -10].astype(float) - orig
        left, right = matrices(gg, fit.files(m))
        expected = (x @ left) @ right
        for k, part in enumerate(trial.w.PANELS):
            ids = [j for j, case in enumerate(held) if case[0] // trial.w.N == k]
            err = fit.ratio(delta[ids] - expected[ids], expected[ids])
            if not 0 <= err < 1e-3:
                raise ValueError("Inconsistent stored output")
            print("Relative squared error", m, part, f"{err:.8g}", flush=True)


def activity(gg):
    import numpy as np

    h = fit.context
    s = h.src
    lens = s.checked(verify_data=True)["sizes"]
    fit.d.checked(verify=True)
    h.checked(verify=True)
    files = {
        fit.TEACH: fit.files(fit.TEACH),
        fit.TIE: fit.files(fit.TIE),
        h.COPY: fit.d.files(h.COPY),
        h.QUIET: h.files(h.QUIET),
    }
    mats = {m: matrices(gg, pair) for m, pair in files.items()}
    width = s.h.width(s.SOURCE)
    offsets = s.offsets(lens, width)
    for group, a, b in [
        ("question", 0, s.TRAIN),
        ("guard", s.TRAIN, s.HOLD),
        ("held", s.HOLD, s.TOTAL),
    ]:
        points = {m: np.zeros(3) for m in mats}
        with s.READY.with_suffix(".bin").open("rb") as fd:
            for i in range(a, b):
                fd.seek(offsets[i])
                z = (
                    np.fromfile(fd, dtype="<f4", count=lens[i] * width)
                    .reshape(lens[i], width)
                    .astype(float)
                )
                for m, (left, right) in mats.items():
                    x = z @ left
                    e = np.sum(x * (x @ (right @ right.T)), axis=1)
                    points[m] += np.array([np.mean(e), e[-1], np.max(e)])
        for m, total in points.items():
            if not np.isfinite(total).all() or (total < 0).any():
                raise ValueError("Invalid squared response")
            print(
                "RMS all, last, peak",
                group,
                m,
                np.round(np.sqrt(total / (b - a)), 5).tolist(),
                flush=True,
            )


def run():
    import bit_tensors

    gg = bit_tensors.library()
    fit.checked(verify=True)
    residuals(gg)
    activity(gg)


if __name__ == "__main__":
    with report_identifiers():
        run()
