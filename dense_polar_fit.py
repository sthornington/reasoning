"""Infer a latent sign from opposite donor decisions on matched questions."""

import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_ready_fit as ready
from binding_portable import checksum
from skills_probe import digest
from width_study import read

SMALL, LARGE = SOURCES = ("wide", "large")
cap, trial, cases, n = ready.cap, ready.trial, ready.cases, ready.TRAIN
parser = cases.n.d.e.task


def donor(source):
    if source not in SOURCES:
        raise ValueError("Unregistered donor")
    return "wide-joint" if source == SMALL else trial.TEACHER


def evidence(source):
    return trial.stage().marker(donor(source))


def paired(rows, prompts):
    """Use only responses and the known relation-word crossing in the prompts."""
    if len(rows) != len(prompts) or not rows or len(rows) % 4:
        raise ValueError("Unmatched prompts")
    verdicts = []
    for text, _, done in rows:
        action, content = parser.action(text, done)
        verdicts.append(
            {"YES": 1, "NO": -1}[content.split()[0]] if action == "answer" else 0
        )
    factors = []
    for i, (prompt, v) in enumerate(zip(prompts, verdicts, strict=True)):
        j = i ^ 2
        word, other, q = ("over", "below", 1) if i & 2 == 0 else ("below", "over", -1)
        switch = " month " + word + " "
        if (
            prompt.count(switch) != 1
            or prompt.replace(switch, " month " + other + " ") != prompts[j]
        ):
            raise ValueError("More than the question direction changed")
        y = v if verdicts[j] == -v else 0
        factors.append([0, 0, 0, q * y, q, y])
    return factors


def signs(source):
    record = read(evidence(source))
    if record["digest"] != digest(record["data"]) or record["config"]["arm"] != donor(
        source
    ):
        raise ValueError("Unverified donor")
    policy = trial.t.FIRST if source == SMALL else "768"
    rows = record["data"]["trials"][policy]["rows"][:n]
    prompts = [q["user"] for q in cases.cases()][:n]
    if len(rows) != n:
        raise ValueError("Missing fitting rows")
    return paired(rows, prompts)


def setup(source, k):
    return {
        "study": checksum(Path(__file__)),
        "base": ready.config(k),
        "donor": donor(source),
        "parser": checksum(Path(parser.__file__)),
        "responses": read(evidence(source))["digest"],
        "fit": digest(signs(source)),
    }


def train_design(x, labels, start, scale):
    import numpy as np

    accepted = labels[:, 2] != 0
    if (
        len(labels) != n
        or accepted.sum() < 4
        or not np.array_equal(accepted, accepted[np.arange(n) ^ 2])
    ):
        raise ValueError("Insufficient paired supervision")
    # The readiness switch uses the same positive and negative contexts for
    # both donors. Only the other directions depend on the accepted answers.
    r = ready.ridge(x, np.where(np.arange(len(x))[:, None] < n, 6.0, -10.0))[0]
    sub = labels[accepted]
    if not (np.all(abs(sub) == 1) and np.all(sub[:, 0] * sub[:, 1] == sub[:, 2])):
        raise ValueError("Invalid latent factors")
    v, q, y, bias, one = ready.ridge(
        x[:n][accepted],
        np.column_stack((sub, (-start * scale[:n])[accepted], np.ones(len(sub)))),
    )
    return np.stack((r + q, r - q, r, r, q, -q, one)), np.stack(
        (v, v, bias, y, v, v, bias)
    ) / 8


@cache
def family(source):
    donor(source)
    fit = cap.parent.isolated(ready)
    fit.marker = lambda k: (
        ready.marker(k).parent.parent / ("polar-" + source) / "fit.json"
    )
    fit.config = lambda k: setup(source, k)
    fit.old = SimpleNamespace(
        **{**vars(ready.old), "probes": SimpleNamespace(labels=lambda: signs(source))}
    )
    fit.design = train_design

    def coefficients(z, target):
        import numpy as np

        keep = np.array(signs(source))[:, -1] != 0
        return ready.coefficients(z[keep], target[keep])

    fit.coefficients = coefficients
    return fit


def jobs(source):
    from campaign import Work

    fit = family(source)
    for w, k in zip(ready.jobs(), fit.FILES, strict=True):
        yield Work(
            "polar-" + source + "-fit-" + k,
            fit.marker(k),
            (*w.command[:-2], "--polar-fit", source, k),
            (*w.requires, evidence(source)),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        family(sys.argv[1]).run(sys.argv[2])
