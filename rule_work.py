"""Use structured calculations before a verified answer in the student's work field."""

import re
from collections import Counter

import rule_balance as balance
import rule_models as models
from skills_probe import digest

r = balance.r
names = balance.names
VALID, ROTATED, EMPTY, QUIET, PILOT = models.PROCESS
BOUNDARY = [35]
PILOT_BOUNDARY = r.live.reserve.END
TOKENS = {
    PILOT: "bfa2ea3c7a2a973541d800cdc80d3cd9eca01835b28e5e9eb9a8d660b60a4082",
    VALID: "de1ac3ca88a0add384b124e88004a54b2c9b8e2132c33b0b0a9e4110002ba910",
    ROTATED: "4b35873b3405eb979db5e26f5f0b28143b21639beb5639fc7a676f4a3ac169b9",
    EMPTY: "d03bd325f1b083da61f871c2d6c3b1a9945c7b2c070969b9666a6fa475ff4f6a",
}
TOKENS[QUIET] = TOKENS[VALID]
SLOTS = ("head", "middle", "tail")
INDEX = {"first": 0, "second": 1, "third": 2, "last": -1}
CLUE = re.compile(
    r"My (head|middle|tail) is the (first|second|third|last) letter of ([a-z]{4})\."
)


def calculation(uid, text, answer):
    if not uid.startswith(("train-logic-", "train-riddle-")):
        raise ValueError("Not a training item")
    return fields_for(uid.split("-")[1], text, answer)


def fields_for(skill, text, answer):
    if skill == "logic":
        if names.solve(text) != answer:
            raise ValueError("Logic answer disagrees with the training label")
        claims = names.CLAIM.findall(text)
        work = []
        counts = []
        for name in names.roles(text):
            bits = [int((name in (a, b)) != bool(neg)) for neg, a, b in claims]
            counts.append(sum(bits))
            work.append((name, "".join(map(str, bits)) + " = " + str(sum(bits))))
        if sorted(counts) != [1, 2, 2, 3]:
            raise ValueError("Invalid count reversal")
        return work
    if skill != "riddle":
        raise ValueError("Only training pairs may supply calculations")
    claims = CLUE.findall(text)
    table = {role: word[INDEX[pos]] for role, pos, word in claims}
    if (
        len(claims) != 3
        or set(table) != set(SLOTS)
        or len(set(table.values())) != 3
        or "".join(table[k] for k in SLOTS) != answer
    ):
        raise ValueError("Letter calculation disagrees with the training label")
    return [(key, table[key]) for key in SLOTS]


def render(fields, shift):
    if not 0 <= shift < len(fields):
        raise ValueError("Invalid calculation rotation")
    return "".join(
        f"{label} {fields[(i + shift) % len(fields)][1]}\n"
        for i, (label, _) in enumerate(fields)
    )


def lessons(pairs):
    epochs = balance.curriculum(pairs, True)
    result = []
    for epoch, groups in enumerate(epochs):
        fitted = []
        for pair in groups:
            examples = []
            for uid, text, gold in pair:
                fields = calculation(uid, text, gold)
                seed = int(digest(uid.rsplit("-", 1)[0])[:8], 16)
                shift = 1 + (seed + epoch) % (len(fields) - 1)
                real, wrong = render(fields, 0), render(fields, shift)
                if real == wrong or Counter(real) != Counter(wrong):
                    raise ValueError("Unmatched control")
                examples.append((uid, text, gold, real, wrong))
            fitted.append(examples)
        result.append(fitted)
    return result


class LocalDecoder:
    """Check training targets with the same answer extraction as the portable runner."""

    mode = "deliberating"

    def __init__(self, tok):
        self.tok = tok
        self.client = self

    def request(self, endpoint, body):
        if endpoint != "/detokenize":
            raise ValueError("Expected detokenization")
        return {"content": self.tok.decode(body["tokens"], skip_special_tokens=False)}

    def check(self, completion, expected):
        if 2 in completion[:-1] or completion[-1] != 2 or completion.count(35) != 1:
            raise ValueError("Invalid completion")
        record = {
            "stop_type": "eos",
            "truncated": False,
            "tokens": completion,
            "tokens_predicted": len(completion),
        }
        answer, _, finished = r.live.pr.Portable.decode(self, record, r.live.BUDGET)
        if not finished or answer != expected:
            raise ValueError("Training target changes the scored reply")


def encoded(tok, epochs, arm):
    if arm not in models.PROCESS:
        raise ValueError("Unknown training condition")
    prompts = sorted(
        {
            (r.live.DIRECT, text)
            for groups in epochs
            for pair in groups
            for _, text, *_ in pair
        }
    )
    tokens = r.live.pr.tokenize(tok, prompts)
    decoder = LocalDecoder(tok)
    close = PILOT_BOUNDARY if arm == PILOT else BOUNDARY
    expected = dict(zip(prompts, tokens["deliberating"], strict=True))
    result = []

    def encode(text):
        return tok.encode(text, add_special_tokens=False)

    for groups in epochs:
        fitted = []
        for pair in groups:
            examples = []
            for _, text, gold, real, wrong in pair:
                prompt = expected[r.live.DIRECT, text]
                target = encode(" " + gold) + [tok.eos_token_id]
                a, b = encode(real), encode(wrong)
                if (
                    prompt[-1:] != [34]
                    or PILOT_BOUNDARY != [35, 6566, 1058]
                    or tok.eos_token_id != 2
                    or not a
                    or a == b
                    or Counter(a) != Counter(b)
                    or set(a) & {2, 34, 35}
                    or len(a) > r.live.reserve.CAP
                ):
                    raise ValueError("Changed input, boundary, or work token counts")
                work = [] if arm == EMPTY else b if arm == ROTATED else a
                completion = work + close + target
                decoder.check(completion, ("Response: " if arm == PILOT else "") + gold)
                examples.append((prompt, completion))
            fitted.append(examples)
        result.append(fitted)
    return result


def split(target, *, boundary=BOUNDARY):
    if target.count(35) != 1 or target[-1:] != [2] or target.count(2) != 1:
        raise ValueError("Missing or repeated work boundary")
    start = target.index(35)
    end = start + len(boundary)
    if (
        target[start:end] != boundary
        or end + 1 >= len(target)
        or (boundary == BOUNDARY and target[start : start + 3] == PILOT_BOUNDARY)
    ):
        raise ValueError("Missing answer")
    return end, target[end:]


def objective(logits, labels, targets, *, boundary=BOUNDARY):
    import torch
    import torch.nn.functional as F

    import rule_fit as fit

    if not targets or len(targets) % 2 or sum(map(len, targets)) != len(labels):
        raise ValueError("Expected complete teaching pairs")
    sizes = list(map(len, targets))
    stops, answers = zip(*(split(t, boundary=boundary) for t in targets), strict=True)
    losses = F.cross_entropy(logits, labels, reduction="none").split(sizes)
    work = torch.stack(
        [v[:i].mean() for v, i in zip(losses, stops, strict=True)]
    ).mean()
    answer = torch.stack(
        [v[i:].mean() for v, i in zip(losses, stops, strict=True)]
    ).mean()
    offsets, alternate = [], []
    start = 0
    for i, a in enumerate(answers):
        b = answers[i ^ 1]
        token = fit.distinguishing(a, b)
        offsets.append(start + stops[i] + token)
        alternate.append(b[token])
        start += sizes[i]
    idx = labels.new_tensor(offsets)
    margin = logits[idx, labels[idx]] - logits[idx, labels.new_tensor(alternate)]
    return 0.5 * (work + answer) + fit.LAMBDA * F.softplus(-margin).mean()


REFERENCE = r.ROOT / "expected-calculation-digests.json"


def references():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        r.live.LAB / r.live.STUDENTS["core"] / "model",
        fix_mistral_regex=True,
        local_files_only=True,
    )
    expected = {}
    for q in r.validate_cases()["eval"]:
        fields = fields_for(q.domain, q.prompt, q.answer)
        values = [
            tok.encode(render(fields, i), add_special_tokens=False)
            for i in range(len(fields))
        ]
        expected[q.uid] = [[len(ids), digest(ids)] for ids in values]
    return expected


def verify_signatures(data):
    states = [state for _, items in data["calls"] for _, state in items]
    if len(states) != len(data["rows"]):
        raise ValueError("Missing work accounting")
    for label, signature in zip(states, data["work_signatures"], strict=True):
        if label in ("limit", "early"):
            if signature is not None:
                raise ValueError("Forced close counted as generated")
        elif (
            label != "closed"
            or not isinstance(signature, list)
            or len(signature) != 2
            or type(signature[0]) != int
            or not 0 <= signature[0] < r.live.reserve.CAP
            or not re.fullmatch("[0-9a-f]{64}", signature[1])
            or signature[0] == 0
            and signature[1] != digest([])
        ):
            raise ValueError("Invalid work signature")


def stats(qs, data, lookup, skill):
    verify_signatures(data)
    totals = Counter()
    for q, item, sig in zip(qs, data["rows"], data["work_signatures"], strict=True):
        if q.uid != item["uid"]:
            raise ValueError("Mixed work signatures")
        if q.domain != skill:
            continue
        totals["questions"] += 1
        if sig is None:
            key = "forced"
        elif sig[0] == 0:
            key = "empty"
        elif sig == lookup[q.uid][0]:
            key = "exact"
        elif sig in lookup[q.uid][1:]:
            key = "rotated"
        else:
            key = "other"
        totals[key] += 1
        if item["done"] and item["pred"].startswith("Response:"):
            totals["prefixed"] += 1
            totals["suffix"] += (
                item["pred"].removeprefix("Response:").strip().casefold()
                == q.answer.casefold()
            )
        if item["correct"]:
            totals["correct"] += 1
            totals["correct_" + key] += 1
    return [
        totals[k]
        for k in (
            "questions",
            "forced",
            "empty",
            "other",
            "rotated",
            "exact",
            "correct_exact",
            "prefixed",
            "suffix",
            "correct",
        )
    ]


EXPECTED = "432be898fe2305cea0a4942bf59355336326bad7b830782ba1c95aab1917be7c"


def job():
    from campaign import Work

    return Work(
        "rule-calculation-digests",
        REFERENCE,
        ("./torch-run", "rule_work.py"),
        (r.INPUTS,),
    )


def report():
    from followups import row
    from width_study import read

    if not REFERENCE.exists():
        return []
    lookup = read(REFERENCE)
    if digest(lookup) != EXPECTED:
        raise ValueError("Changed calculation reference")
    rows = []
    for k, label in models.WORK_FILES.items():
        if not r.marker(k).exists():
            continue
        data, _ = r.checked(k)
        for domain in r.DOMAINS:
            rows.append(
                row(
                    label,
                    domain,
                    *stats(r.validate_cases()["eval"], data, lookup, domain),
                )
            )
    if not rows:
        return []
    return [
        "### Did the student generate the correct calculation on its own?",
        "",
        "The [work-field experiment](ACTIVATIONS.md#can-intermediate-calculations-transfer-the-teachers-rule-following) used verified final answers from the 120B teacher and calculated the intermediate steps from the puzzle rules. Each file uses the same balanced names. The wrong assignments in Rotated preserve each training example’s work token counts. Empty learns to close immediately. Quiet uses correct calculations in four other layers.",
        "",
        "The 768-token test gives no worked example or answer prefix. We compare a digest of the work the student generated against independently computed token sequences. Forced means the controller inserted a boundary. Empty counts voluntary closures with no work. Exact and Rotated require a literal token match to the expected calculation or a cyclic reassignment of its results. Other includes different formats and potentially valid alternative methods. Only final answer correctness earns credit.",
        "",
        "The prefixed pilot mistakenly learned the literal text `Response:` after closing its work field. The evaluator received this text as part of the answer. We preserved its failures and removed the prefix from training targets in the four corrected runs. Prefixed counts such replies and Suffix counts those that would match after removing that text. Neither alters Correct.",
        "",
        "| File | Skill | Questions | Forced | Empty | Other | Rotated | Exact | Exact and correct | Prefixed | Suffix | Correct |",
        "|---|---|" + "---:|" * 10,
        *rows,
        "",
    ]


if __name__ == "__main__":
    from inquiry import write

    expected = references()
    if digest(expected) != EXPECTED:
        raise ValueError("Invalid evaluation template")
    write(REFERENCE, expected)
