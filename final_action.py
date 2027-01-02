"""Extract a single unambiguous final action from a completed tool reply."""

import re


def final_action(text, stopped, allowed):
    """Return the original text unless exactly one legal command ends the reply."""
    if not stopped or not allowed:
        return text
    tokens = text.split()
    if not tokens or tokens[-1] not in allowed:
        return text
    commands = re.findall(
        r"(?<!\w)(?:" + "|".join(map(re.escape, allowed)) + r")(?!\w)", text
    )
    return tokens[-1] if commands == [tokens[-1]] else text
