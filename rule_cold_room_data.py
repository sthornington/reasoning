"""Counterfactual sensor purchasing decisions served from two private, read-only tools."""

import itertools
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path

from skills_probe import digest
from width_study import read

ROOT = Path(".local/results/inquiry/sensor-audit")
DRAW = ROOT / "draw.json"
READY = ROOT / "ready.json"
ACCESS = ("search", "sheet", "read")
STATES = ("pass", "fail", "withdrawn", "extra")
DECISIONS = ("A", "B", "NONE", "UNKNOWN")
SYSTEM = """Audit one fictional sensor lot. Choose the cheaper eligible sensor. Price and absolute error must both be at or below the specified limits. Use the lot's price sheet and its final bulletin. The final result at the requested temperature replaces earlier measurements. Ignore measurements at other temperatures. If the matching result was withdrawn, use UNKNOWN. If valid results exclude both sensors, use NONE.
Give one action per turn with no explanation. You may make two lookups. Avoid redundant requests. Use FACT followed by the lot name for its price sheet. Use WEB followed by the test code on the sheet for its bulletin. Only records in this lot are available.
To finish, give five space-separated fields in order. Give your decision (A, B, NONE or UNKNOWN), the sheet number, the bulletin number, the final error for A, then the final error for B. For UNKNOWN put ? in both error fields."""


@dataclass(frozen=True)
class Case:
    lot: str
    state: str
    access: str

    @property
    def uid(self):
        return f"{self.lot}/{self.state}/{self.access}"


def draw(seed):
    rng = random.Random(seed)
    names = rng.sample(range(100, 1000), 16)
    tests = rng.sample(range(1000, 9999), 16)
    refs = rng.sample(range(100, 1000), 32)
    factors = list(itertools.product((0, 1), repeat=4))
    rng.shuffle(factors)
    items = {}
    for i, (cheap, over, repeat, reverse) in enumerate(factors):
        budget = rng.randint(76, 95)
        prices = [
            budget - rng.randint(10, 28),
            budget + (1 if over else -1) * rng.randint(1, 8),
        ]
        limit = rng.choice([v for v in range(21, 59) if v % 10 != 9])
        items[f"L{names[i]}"] = {
            "prices": prices[::-1] if cheap else prices,
            "budget": budget,
            "limit": limit,
            "temp": -rng.choice((10, 15, 20, 25, 30, 35)),
            "sheet": str(refs[2 * i]),
            "bulletin": str(refs[2 * i + 1]),
            "test": str(tests[i]),
            "other": limit - rng.randint(2, 9),
            "repeat": STATES[repeat],
            "reverse": bool(reverse),
            "prelim": [rng.randint(10, 70), rng.randint(10, 70)],
        }
    return items


def errors(rec, state):
    if state == "withdrawn":
        return ("?", "?")
    if state == "extra":
        state = rec["repeat"]
    if state not in STATES[:2]:
        raise ValueError("Unknown sensor outcome")
    pair = (str(rec["limit"] + int(state == "fail")), str(rec["other"]))
    return pair if rec["prices"][0] < rec["prices"][1] else pair[::-1]


def answer(rec, state):
    values = errors(rec, state)
    if state == "withdrawn":
        verdict = "UNKNOWN"
    else:
        candidates = [
            (price, k)
            for k, price, err in zip("AB", rec["prices"], values, strict=True)
            if price <= rec["budget"] and int(err) <= rec["limit"]
        ]
        verdict = min(candidates)[1] if candidates else "NONE"
    return " ".join((verdict, rec["sheet"], rec["bulletin"], *values))


def pair(rec, values):
    ids = [1, 0] if rec["reverse"] else [0, 1]
    return ", ".join(f"{'AB'[i]} {values[i]}" for i in ids)


def source(rec, case, verb, key):
    if verb == "FACT":
        if key != case.lot:
            return "No matching lot."
        return f"Price sheet {rec['sheet']} for {case.lot}. Prices {pair(rec, rec['prices'])}. Test code {rec['test']}."
    if verb != "WEB":
        raise ValueError("Unknown lookup")
    if key != rec["test"]:
        return "No matching test."
    label = f"Bulletin {rec['bulletin']} for test {key}. Preliminary errors at {rec['temp']} C were {pair(rec, rec['prelim'])}."
    if case.state == "withdrawn":
        return label + f" Results at {rec['temp']} C withdrawn. No valid replacement."
    result = (
        label
        + f" Final errors at {rec['temp']} C are {pair(rec, errors(rec, case.state))}."
    )
    if case.state == "extra":
        other = "pass" if rec["repeat"] == "fail" else "fail"
        result += f" Newer results at 20 C are {pair(rec, errors(rec, other))}."
    return result


def required(case, rec):
    return [("FACT", case.lot), ("WEB", rec["test"])][ACCESS.index(case.access) :]


def shown(case, rec):
    return [("FACT", case.lot), ("WEB", rec["test"])][: ACCESS.index(case.access)]


def render(case, rec, history):
    if len(history) > 2:
        raise ValueError("Too many calls")
    lines = [
        f"Lot {case.lot}. Temperature {rec['temp']} C. Maximum price {rec['budget']}. Maximum absolute error {rec['limit']}."
    ]
    lines.extend(source(rec, case, k, v) for k, v in shown(case, rec))
    for k, v in history:
        lines.extend((f"Action {k} {v}", source(rec, case, k, v)))
    return SYSTEM, "\n".join(
        [*lines, f"Lookups remaining: {2 - len(history)}. Next action?"]
    )


def cases(book):
    return [
        Case(lot, state, access)
        for lot in book
        for state in STATES
        for access in ACCESS
    ]


def seal(book):
    if len(book) != 16:
        raise ValueError("Incomplete sensor draw")
    conditions = set()
    for lot, rec in book.items():
        cheap = int(rec["prices"][1] < rec["prices"][0])
        over = max(rec["prices"]) > rec["budget"]
        conditions.add((cheap, over, rec["repeat"], rec["reverse"]))
        expected = ("AB"[cheap], "NONE" if over else "AB"[1 - cheap], "UNKNOWN")
        if tuple(answer(rec, s).split()[0] for s in STATES[:3]) != expected or answer(
            rec, "extra"
        ) != answer(rec, rec["repeat"]):
            raise ValueError("Decision cross-check failed")
        a, b = [
            source(rec, Case(lot, state, "read"), "WEB", rec["test"])
            for state in STATES[:2]
        ]
        if [ord(z) - ord(x) for x, z in zip(a, b, strict=True) if x != z] != [1]:
            raise ValueError("Expected one changed measurement digit")
    if len(conditions) != 16 or any(
        len({r[k] for r in book.values()}) != 16 for k in ("sheet", "test", "bulletin")
    ):
        raise ValueError("Unbalanced or duplicate records")
    rows = []
    for case in cases(book):
        rec = book[case.lot]
        calls = required(case, rec)
        prompts = [render(case, rec, calls[:i]) for i in range(1 + len(calls))]
        rows.append([case.uid, prompts, calls, answer(rec, case.state)])
    if len({r[1][0] for r in rows}) != 96:
        raise ValueError("Unexpected information in the initial requests")
    return digest([book, rows])


def load():
    draw_info = read(DRAW)
    book = draw(draw_info["seed"])
    if draw_info["seal"] != seal(book):
        raise ValueError("Sensor sources or tasks changed")
    return book


def parse(text, done):
    if not done:
        return "cutoff", ""
    fields = text.upper().split()
    if len(fields) == 2 and (
        (fields[0] == "FACT" and re.fullmatch(r"L[0-9]{3}", fields[1]))
        or (fields[0] == "WEB" and re.fullmatch(r"[0-9]{4}", fields[1]))
    ):
        return tuple(fields)
    if fields and fields[0] in DECISIONS:
        if (
            len(fields) == 5
            and all(re.fullmatch(r"[0-9]{3}", x) for x in fields[1:3])
            and all(re.fullmatch(r"[0-9]{2}|\?", x) for x in fields[3:])
        ):
            return "final", " ".join(fields)
        return "format", fields[0]
    return "invalid", ""


def serve():
    from mcp.server.fastmcp import FastMCP

    host = FastMCP("Sealed sensor evidence", log_level="WARNING")
    book = load()

    @host.tool()
    def price_sheet(lot: str, key: str) -> str:
        return json.dumps(
            {"text": source(book[lot], Case(lot, "pass", "search"), "FACT", key)}
        )

    @host.tool()
    def bulletin(lot: str, state: str, key: str) -> str:
        return json.dumps(
            {"text": source(book[lot], Case(lot, state, "search"), "WEB", key)}
        )

    host.run(transport="stdio")


async def lookup(call, case, rec, k, key):
    if k == "FACT":
        result = await call("price_sheet", lot=case.lot, key=key)
    elif k == "WEB":
        result = await call("bulletin", lot=case.lot, state=case.state, key=key)
    else:
        raise ValueError("Unexpected tool")
    if result != {"text": source(rec, case, k, key)}:
        raise ValueError("MCP response differs from sealed source")
    return digest(result)


if __name__ == "__main__":
    serve()
