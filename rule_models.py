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
PROCESS = {
    "rule-work-bare": "Verified calculation",
    "rule-work-rotated": "Rotated calculation",
    "rule-work-empty": "Empty calculation",
    "rule-work-quiet": "Calculation at quiet sites",
    "rule-work-valid": "Prefixed pilot",
}
TRAINED = {**FILES, **BALANCE, **PROCESS}
PROTECT = {
    "rule-search": "Rank seven search",
    "rule-neutral": "Rank seven low sensitivity",
    "rule-energy": "Rank seven SVD",
}
MATCH = {
    "rule-command": "Whole command",
    "rule-command-flip": "Whole command sign control",
    "rule-search-flip": "Search sign control",
}
BLEND = {
    "rule-blend": "Activation fit",
    "rule-blend-avg": "Mean response",
    "rule-blend-swap": "Reversed fit",
    "rule-blend-four": "Rank four activation fit",
    "rule-blend-smallmean": "Rank four mean",
}
REUSE = {
    "rule-remeasure": "Remeasured direction",
    "rule-reuse": "Transferred direction",
    "rule-remeasure-flip": "Remeasured reflection",
    "rule-reuse-flip": "Transferred reflection",
}
NULL = {
    "rule-input-eight": "Input projection rank eight",
    "rule-reflect-eight": "Input reflection rank eight",
    "rule-input-four": "Input projection rank four",
    "rule-reflect-four": "Input reflection rank four",
}
SUBSET = {
    "rule-preserve-two": "Two layers by premise response",
    "rule-disrupt-two": "Two layers by reversed score",
}
REPAIR = {
    "rule-repair-eight": "Calculation repair rank eight",
    "rule-repair-flip": "Repair reflection rank eight",
    "rule-repair-four": "Calculation repair rank four",
    "rule-repair-smallflip": "Repair reflection rank four",
}
WORK_FILES = {**PROCESS, **REUSE, **NULL, **SUBSET, **REPAIR}
ALL = {**ADAPTERS, **BALANCE, **PROTECT, **MATCH, **BLEND, **WORK_FILES}
