"""Names shared by model loaders and independent rule evaluations."""

FILES = {
    "rule-selected": "Selected sites",
    "rule-quiet": "Quiet sites",
    "rule-reversed": "Reversed teaching",
}
REDUCED = {
    "rule-interaction": "Rank four interaction",
    "rule-remainder": "Rank four complement",
    "rule-singular": "Rank four SVD",
}
ADAPTERS = {**FILES, **REDUCED}
BALANCE = {
    "rule-balanced": "Balanced names",
    "rule-skewed": "Skewed names",
}
TRAINED = {**FILES, **BALANCE}
ALL = {**ADAPTERS, **BALANCE}
