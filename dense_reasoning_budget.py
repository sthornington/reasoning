"""Run uncut students on independent, earned turns at the teacher's two token caps."""

import sys
from functools import cache
from pathlib import Path

import dense_three_blind_source as source
import dense_three_response_panel as test
import infer
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
ROOT = Path(".local/results/inquiry/dense-reasoning")
FORMS, q, ref = test.TEST, test.q, test.p.ref
DIRECT, LONG = ref.MODES
SMALL, MEDIUM = ROLES = ("student", "middle")
SOURCES = {
    SMALL: source.SOURCE,
    MEDIUM: "4cd84d90a41f2fa59e3da82c8186b64380110be243e9d553b12cdbceef02a03f",
}
NAMES = {SMALL: "3B", MEDIUM: "8B"}


def location(role, form, mode):
    if role not in ROLES or form not in FORMS or mode not in ref.MODES:
        raise ValueError("Unknown source, form or mode")
    return ROOT / role / form / (mode + ".json")


@cache
def config(role, form, mode):
    location(role, form, mode)
    suite = test.cohort()
    return {
        "scripts": [
            checksum(k) for k in (SCRIPT, ref.SCRIPT, q.SCRIPT, Path(infer.__file__))
        ],
        "panel": suite.validate(),
        "cases": digest(suite.panel(form)),
        "form": form,
        "model": list(infer.MODELS[role]),
        "source": SOURCES[role],
        "budget": ref.limit(mode),
        "batch": ref.BATCH,
        "mode": mode,
        "extra_system_guidance": False,
    }


@cache
def stage(role, form):
    # Reuse the exact teacher protocol for earning turns and validating responses.
    module = isolated(ref)
    module.ROOT = location(role, form, DIRECT).parent
    module.panel = test.cohort().reference(form).panel
    module.config = lambda mode: config(role, form, mode)
    for mode in ref.MODES:
        if module.marker(mode) != location(role, form, mode):
            raise ValueError("Unexpected destination")
    return module


class Engine:
    def __init__(self, model):
        if model.guidance:
            raise ValueError("Extra system text")
        self.model = model
        self.thinking = False

    def generate(self, prompts, budget):
        if budget != ref.limit(LONG if self.thinking else DIRECT):
            raise ValueError("Different student budget")
        self.model.thinking = self.thinking
        return [
            (answer, length + int(stop), stop)
            for answer, length, stop in self.model.generate(prompts, budget)
        ]


def checked(role, form, mode, file=None):
    out = stage(role, form).checked(mode, file)
    for answer, length, done in out[1] + out[2]:
        if type(length) is not int or (not done and length != ref.limit(mode)):
            raise ValueError("Unexplained stop")
    return out


def receipt(role, mode):
    return location(role, FORMS[-1], mode).parent.parent / (mode + "-done.json")


def record(role, mode):
    return {
        "inputs": [digest(config(role, s, mode)) for s in FORMS],
        "outputs": [read(location(role, s, mode))["digest"] for s in FORMS],
    }


def verified(role, mode, file=None):
    data = ref.STORE.load(file or receipt(role, mode), record(role, mode))
    if set(data) != {"parameters", "weights", "peak"} or any(
        type(x) is not int or x <= 0 for x in data.values()
    ):
        raise ValueError("Invalid resource count")
    if not data["parameters"] * 2 <= data["weights"] < data["parameters"] * 2 + 2**24:
        raise ValueError("Expected BF16 checkpoint including vision")
    for s in FORMS:
        checked(role, s, mode)
    return data


def run(role, mode):
    import torch

    from rule_cross import signature

    torch.set_num_threads(3)
    if receipt(role, mode).exists():
        return verified(role, mode)
    test.cohort().validate()
    if signature(role) != SOURCES[role]:
        raise ValueError("Unrecognized source weights")
    torch.cuda.reset_peak_memory_stats()
    model = Engine(infer.Student(role=role, direct=True))
    for s in FORMS:
        trial = stage(role, s)
        trial.ROOT.mkdir(parents=True, exist_ok=True)
        print("Uncut student, using shared reference runner", role, mode, s, flush=True)
        trial.run(mode, model)
        out = checked(role, s, mode)
        print(
            "Checked student decisions",
            s,
            sum(v[1] for v in out[0].values()),
            flush=True,
        )
    data = {
        "parameters": model.model.model.num_parameters(),
        "weights": sum(
            p.stat().st_size for p in infer.path_for(role).glob("*.safetensors")
        ),
        "peak": torch.cuda.max_memory_allocated(),
    }
    ref.STORE.save(
        receipt(role, mode),
        record(role, mode),
        data,
        lambda file: verified(role, mode, file),
    )
    return verified(role, mode)


def jobs(role):
    from campaign import Work

    # Require only the fixed prompts and their pre-existing student captures.
    start = test.capture().marker(FORMS[-1])
    for mode in ref.MODES:
        yield Work(
            "reasoning-budget-" + role + "-" + mode,
            receipt(role, mode),
            ("./torch-run", SCRIPT.name, role, mode),
            (start,),
        )
        start = receipt(role, mode)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        print("Verified student", run(*sys.argv[1:]))
