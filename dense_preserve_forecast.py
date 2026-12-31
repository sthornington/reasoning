"""Recheck exported factors on earlier training decisions and unseen station states."""

import sys
from pathlib import Path

import dense_preserve_fit as fit
import dense_station_forecast as source
from binding_portable import checksum
from width_study import read

old, cap, c = fit.source, fit.cap, fit.c
stats = source.stats
ARMS = (old.DIRECT, old.DONOR, *fit.RULES)


def marker(k):
    return fit.marker(k).parent / "check.json"


def config(k):
    return {
        "code": checksum(Path(__file__)),
        "station": checksum(Path(source.__file__)),
        "original": read(old.marker(k))["digest"],
        "weights": read(fit.marker(k))["digest"],
        "protected": read(cap.stage(k).marker(k))["digest"],
    }


def checked(k, path=None):
    doc = c.load(path or marker(k), config(k))
    if set(doc["earlier"]) != set(ARMS) or set(doc["predicted"]) != set(fit.RULES):
        raise ValueError("Missing protection check")
    for arm, (flips, maximum, rms) in doc["earlier"].items():
        if not (0 <= flips <= cap.PRIMARY and 0 <= rms <= maximum < 1000):
            raise ValueError("Bad guard measurement")
        if arm in (fit.DIRECT, fit.DONOR) and maximum > 0.1:
            raise ValueError("Changed protected scores")
    for signs in doc["predicted"].values():
        if len(signs) != fit.cases.HALF or any(
            type(s) != int or s not in (-1, 0, 1) for s in signs
        ):
            raise ValueError("Incomplete station forecast")
    return doc


def earlier(k):
    import numpy as np

    import bit_tensors

    doc = cap.check(k)
    info, (file, _) = cap.stage(k).prior.pack.verify(k)
    x = fit.primary(k, info["widths"][-1])
    start = np.asarray(fit.base.margins(doc["records"][: cap.PRIMARY]))
    gg = bit_tensors.library()
    weights = {v.name: v for v in gg.GGUFReader(str(file)).tensors}
    token = weights["token_embd.weight"]
    head = gg.dequantize(
        token.data.reshape(131072, -1)[doc["tokens"][:2]], token.tensor_type
    ).astype(float)
    head *= weights["output_norm.weight"].data.ravel()
    results = {}
    for study, arms in ((old, ARMS[:2]), (fit, fit.RULES)):
        study.checked(k)
        for arm in arms:
            params = {
                v.name: v.data for v in gg.GGUFReader(str(study.path(k, arm))).tensors
            }
            change = fit.spare.response(
                x, head, params[fit.prior.A], params[fit.prior.B], fit.spare.SLOTS
            )
            shift = change[:, 0] - change[:, 1]
            results[arm] = [
                int((np.sign(start) != np.sign(start + shift)).sum()),
                float(np.abs(shift).max()),
                float(np.mean(shift**2) ** 0.5),
            ]
            print("Earlier training", k, arm, results[arm], flush=True)
    return results


def run(k):
    if marker(k).is_file():
        return checked(k)
    cfg = config(k)
    pilot = cap.parent.isolated(source)
    pilot.fit = fit
    pilot.forecast(k)
    doc = {"earlier": earlier(k), "predicted": pilot.checked(k)}
    c.save(marker(k), cfg, doc, lambda p: checked(k, p))


def jobs():
    from campaign import Work

    for w, k in zip(source.jobs(), fit.FILES, strict=True):
        yield Work(
            "preserve-forecast-" + k,
            marker(k),
            (*w.command[:-2], "--preserve-forecast", k),
            (fit.marker(k), old.marker(k)),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
