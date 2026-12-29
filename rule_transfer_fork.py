"""Change only the first action after 741 identical tokens of work."""

import time

import rule_transfer_stop as s
from binding_portable import checksum
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

w, e, r = s.w, s.e, s.reserve
ARM = "during"
ROOT = s.ROOT / "first"
DONE = ROOT / "paired.json"
POLICIES = ("original", "first")
CATALOGS = ("first", "second")


def job():
    from campaign import Work

    return Work(
        "rule-transfer-fork",
        DONE,
        (*w.job(ARM).command[:-2], "rule_transfer_fork.py"),
        (s.marker(ARM, "reserve"),),
    )


def config():
    return {
        **s.config(ARM, "reserve"),
        "role": "paired-during",
        "policy": "first-only-v1",
    }


class Tape:
    """Keep replies and eligible prefixes in RAM only for this catalog."""

    def __init__(self):
        self.prompts = {}
        self.openings = None
        self.forked = []

    def add(self, prompt, tokens):
        if prompt in self.prompts:
            raise ValueError("Duplicate input on original route")
        state, prefix = r.split(tokens)
        self.prompts[prompt] = prefix if state == "limit" else None


class Record(e.pr.Portable):
    def __init__(self, client, slots, tape):
        super().__init__(client, slots, s.MODE)
        self.tape = tape

    def generate(self, inputs, budget):
        first = self.tape.openings is None
        if first:
            self.tape.openings = list(inputs)
        self.branches = self.tape
        results = super().generate(inputs, budget)
        for prompt, result in zip(inputs, results, strict=True):
            prefix = self.tape.prompts[prompt]
            self.tape.prompts[prompt] = (
                tuple(self.ids[prompt]),
                result,
                prefix if first else None,
            )
        return results


class Branch(e.pr.Portable):
    def __init__(self, client, slots, tape):
        super().__init__(client, slots, s.MODE)
        self.tape = tape
        self.direct = e.pr.Portable(client, slots, "direct")

    def generate(self, inputs, budget):
        first = not self.tape.forked
        if budget != r.BUDGET or (first and list(inputs) != self.tape.openings):
            raise ValueError("Unmatched opening requests")
        fresh = []
        forced = []
        replies = [None] * len(inputs)
        start = time.monotonic()
        for i, key in enumerate(inputs):
            if key not in self.tape.prompts:
                if first:
                    raise ValueError("Unmatched first turn")
                fresh.append((i, key))
                continue
            saved, reply, prefix = self.tape.prompts[key]
            if tuple(self.ids[key]) != saved:
                raise ValueError("Changed tokenization")
            if first:
                self.tape.forked.append(prefix is not None)
            if first and prefix is not None:
                if len(prefix) != r.CAP or 35 in prefix or 2 in prefix:
                    raise ValueError("Unexpected response prefix")
                forced.append((i, list(saved) + prefix + r.END))
            else:
                replies[i] = reply
        for j in range(0, len(forced), self.slots):
            batch = forced[j : j + self.slots]
            raw = self.direct.complete([x for i, x in batch], r.LIMIT)
            for (i, _), value in zip(batch, raw, strict=True):
                answer, n, done = self.direct.decode(value, r.LIMIT)
                replies[i] = (answer, r.CAP + len(r.END) + n, done)
        self.calls.append(
            [
                len(inputs) - len(fresh),
                sum(v[1] + int(v[2]) for v in replies if v is not None),
                time.monotonic() - start,
            ]
        )
        if fresh:
            generated = super().generate([p for _, p in fresh], budget)
            for (i, _), reply in zip(fresh, generated, strict=True):
                replies[i] = reply
        if any(x is None or not 1 <= x[1] + int(x[2]) <= budget for x in replies):
            raise ValueError("Invalid opening replay")
        return replies


def validate_rows(prior, current, flags):
    for a, b, changed in zip(prior, current, flags, strict=True):
        x, y = a["actions"], b["actions"]
        if type(changed) is not bool or a["uid"] != b["uid"]:
            raise ValueError("Unmatched cases")
        if changed:
            if x[0][2] <= r.CAP or not r.CAP + len(r.END) < y[0][2] <= r.BUDGET:
                raise ValueError("Changed an ineligible opening")
            if x[0][:2] == y[0][:2] and x[1:] != y[1:]:
                raise ValueError("Same tool use diverged")
        elif x != y:
            raise ValueError("Untreated route diverged")


def checked(path=None):
    doc = read(path or DONE)
    cfg = config()
    data = doc["data"]
    if doc["config"] != cfg or doc["digest"] != digest(data):
        raise ValueError("Changed fork record")
    first, second = [data[k] for k in POLICIES]
    if first["buffers"] != second["buffers"]:
        raise ValueError("Deployment changed")
    for k in CATALOGS:
        validate_rows(first[k]["rows"], second[k]["rows"], data["flags"][k])
    return data, [w.score(d, cfg) for d in (first, second)]


def run():
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    model, adapter = w.files(ARM)
    if checksum(model) != cfg["model"]:
        raise ValueError("Changed student")
    tapes = {k: Tape() for k in CATALOGS}
    data = {}
    for name, kind in zip(POLICIES, (Record, Branch), strict=True):
        remaining = iter(tapes.values())

        def factory(client, mode, slots, cls=kind, iterator=remaining):
            student = e.Student(client, mode, slots)
            student.engine = cls(client, slots, next(iterator))
            return student

        data[name] = w.trial.live.collect(
            cfg["role"],
            "direct",
            model,
            cfg,
            adapter,
            ROOT / (name + ".log"),
            mode=s.MODE,
            student_factory=factory,
        )
        if next(remaining, None) is not None:
            raise ValueError("Missing catalog")
    data["flags"] = {k: t.forked for k, t in tapes.items()}
    tapes.clear()
    if checksum(model) != cfg["model"] or cfg != config():
        raise ValueError("Changed files")
    tmp = DONE.with_suffix(".pending.json")
    write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    checked(tmp)
    tmp.replace(DONE)
    print("Verified first-request experiment", flush=True)


def route_counts(prior, current, eligible, teacher, tool):
    """Follow exactly the same search from a possible opening change to its verdict."""
    from collections import Counter

    import rule_transfer_pairs as p

    if (
        not eligible <= prior.keys()
        or {k: v[0] for k, v in prior.items()} != {k: v[0] for k, v in current.items()}
        or not teacher <= prior.keys()
    ):
        raise ValueError("Mismatched search records")
    if any(current[k] != prior[k] for k in prior.keys() - eligible):
        raise ValueError("Untreated search changed")
    cases = {k for k in eligible if prior[k][0] == tool}
    old = {k for k in cases if prior[k][1] == "solved"}
    new = {k for k in cases if current[k][1] == "solved"}
    count = Counter(current[k][1] for k in cases)
    if set(count) - {*p.FAILURES, "solved"}:
        raise ValueError("Unknown search failure")
    return [
        len(cases),
        sum(prior[k][1] == "cutoff" for k in cases),
        len(old),
        len(new),
        len(new - old),
        len(old - new),
        *(count[k] for k in p.FAILURES),
        len(teacher & new),
        len((teacher & cases) - new),
    ]


def report():
    if not DONE.exists():
        return []
    import rule_transfer_pairs as p
    from rule_joint_report import categories

    data, scores = checked()
    panels = p.errors.panels("direct")
    target = categories("direct", w.work.target(s.MODE))
    _, goal = p.audit(p.teacher(s.MODE), panels, r.BUDGET, target)
    cases = [categories("direct", v) for v in scores]
    routes = [
        p.routes(data[name], panels, r.BUDGET, v)
        for name, v in zip(POLICIES, cases, strict=True)
    ]
    eligible = {
        (part, (q["name"], q["condition"], q["above"]))
        for part, label, (questions, _, _) in zip(
            ("Search A", "Search B"), CATALOGS, panels, strict=True
        )
        for q, flag in zip(questions, data["flags"][label], strict=True)
        if flag and q["need"] != "read"
    }
    flows = [
        row(tool, *route_counts(*routes, eligible, target[p.FIELDS[0]][1], tool))
        for tool in ("facts", "web")
    ]
    wins = [
        p.audit(data[name], panels, r.BUDGET, v)[1]
        for name, v in zip(POLICIES, cases, strict=True)
    ]
    counts = [0, 0]
    for label, (questions, _, _) in zip(CATALOGS, panels, strict=True):
        for q, flag in zip(questions, data["flags"][label], strict=True):
            counts[int(q["need"] == "read")] += int(flag)
    lines = []
    for i, key in enumerate(p.FIELDS):
        a, b = [x[key][1] for x in cases]
        old, new = [x[key] for x in wins]
        lines.append(
            row(
                key,
                counts[i],
                len(a),
                len(b),
                len(b - a),
                len(a - b),
                len(b & target[key][1]),
                len(target[key][1] - b),
                len(old),
                len(new),
                len(new - old),
                len(old - new),
                len(new & goal[key]),
                len(goal[key] - new),
            )
        )
    return [
        "### What changed when only the first tool decision could branch?",
        "",
        "The [shared prefix experiment](ACTIVATIONS.md#can-we-isolate-the-effect-of-closing-the-first-reply) uses the wider student. Eligible means the work field was still open at token 741 of the first request. Each row compares the same cases before and after the intervention. Pairs require both opposite decisions. Kept and missed refer to the deliberating teacher. This replay shares work across branches and cannot estimate independent latency.",
        "",
        "| Task | Eligible | Original | First only | Gained | Lost | Kept | Missed | Prior pairs | New pairs | Gained pairs | Lost pairs | Kept pairs | Missed pairs |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *lines,
        "",
        "Only eligible searches appear below. Each tool is the required first request. Prior cutoff counts original first-request timeouts. The six columns after Lost partition remaining failures. Later means the first request and its argument were correct, but the remaining actions failed. Kept and Missed count the eligible searches that the teacher solved.",
        "",
        "| First tool | Eligible | Prior cutoff | Original | First only | Gained | Lost | Cutoff | Invalid | Premature answer | Wrong tool | Wrong argument | Later | Kept | Missed |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *flows,
        "",
    ]


if __name__ == "__main__":
    run()
