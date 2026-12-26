
## dense-direct-48-kernels-grouped-16

| Task | Condition | Exact | Abstain | Truncated | Both supports |
|---|---|---:|---:|---:|---:|
| control | closed | 47/50 | 0 | 0 | — |
| fiction | bm25 | 0/50 | 41 | 0 | 0 |
| fiction | changed | 48/50 | 0 | 0 | — |
| fiction | closed | 1/50 | 0 | 0 | — |
| fiction | missing | 0/50 | 0 | 0 | — |
| fiction | search | 2/50 | 0 | 0 | 0 |
| fiction | supplied | 48/50 | 0 | 0 | — |
| real | bm25 | 10/50 | 10 | 1 | 9 |
| real | closed | 5/50 | 3 | 1 | — |
| real | search | 6/50 | 9 | 1 | 0 |
| real | supplied | 27/50 | 4 | 0 | — |

- real (50 paired) — 23 supplied-only wins, 2 search-only wins. 0 of the supplied-only wins had both records in search. 0 retrieved both records, 30 issued no queries.
- fiction (50 paired) — 46 supplied-only wins, 0 search-only wins. 0 of the supplied-only wins had both records in search. 0 retrieved both records, 50 issued no queries.
- Correct in both the original and changed fictional archive on 47/50 cases.

## dense-direct-48-staged-kernels-grouped-16

| Task | Condition | Exact | Abstain | Truncated | Both supports |
|---|---|---:|---:|---:|---:|
| fiction | staged | 32/50 | 1 | 11 | 34 |
| real | staged | 13/50 | 6 | 9 | 10 |


## middle-direct-48-kernels-grouped-16

| Task | Condition | Exact | Abstain | Truncated | Both supports |
|---|---|---:|---:|---:|---:|
| control | closed | 43/50 | 0 | 5 | — |
| fiction | bm25 | 0/50 | 0 | 39 | 0 |
| fiction | changed | 17/50 | 0 | 5 | — |
| fiction | closed | 0/50 | 0 | 45 | — |
| fiction | missing | 0/50 | 0 | 38 | — |
| fiction | search | 1/50 | 0 | 6 | 0 |
| fiction | supplied | 18/50 | 0 | 1 | — |
| real | bm25 | 8/50 | 12 | 8 | 9 |
| real | closed | 0/50 | 0 | 41 | — |
| real | search | 0/50 | 0 | 21 | 0 |
| real | supplied | 21/50 | 4 | 3 | — |

- real (50 paired) — 21 supplied-only wins, 0 search-only wins. 0 of the supplied-only wins had both records in search. 0 retrieved both records, 50 issued no queries.
- fiction (50 paired) — 18 supplied-only wins, 1 search-only wins. 0 of the supplied-only wins had both records in search. 0 retrieved both records, 50 issued no queries.
- Correct in both the original and changed fictional archive on 10/50 cases.

## middle-direct-48-staged-kernels-grouped-16

| Task | Condition | Exact | Abstain | Truncated | Both supports |
|---|---|---:|---:|---:|---:|
| fiction | staged | 0/50 | 0 | 49 | 1 |
| real | staged | 0/50 | 0 | 50 | 0 |


## student-direct-48-kernels-grouped-16

| Task | Condition | Exact | Abstain | Truncated | Both supports |
|---|---|---:|---:|---:|---:|
| control | closed | 44/50 | 0 | 0 | — |
| fiction | bm25 | 0/50 | 36 | 12 | 0 |
| fiction | changed | 35/50 | 4 | 0 | — |
| fiction | closed | 0/50 | 50 | 0 | — |
| fiction | missing | 49/50 | 49 | 1 | — |
| fiction | search | 1/50 | 0 | 0 | 0 |
| fiction | supplied | 36/50 | 4 | 0 | — |
| real | bm25 | 9/50 | 16 | 0 | 9 |
| real | closed | 1/50 | 35 | 0 | — |
| real | search | 2/50 | 17 | 10 | 2 |
| real | supplied | 20/50 | 5 | 0 | — |

- real (50 paired) — 18 supplied-only wins, 0 search-only wins. 1 of the supplied-only wins had both records in search. 2 retrieved both records, 29 issued no queries.
- fiction (50 paired) — 35 supplied-only wins, 0 search-only wins. 0 of the supplied-only wins had both records in search. 0 retrieved both records, 50 issued no queries.
- Correct in both the original and changed fictional archive on 28/50 cases.

## student-direct-48-kernels

| Task | Condition | Exact | Abstain | Truncated | Both supports |
|---|---|---:|---:|---:|---:|
| control | closed | 43/50 | 0 | 0 | — |
| fiction | bm25 | 0/50 | 37 | 11 | 0 |
| fiction | changed | 34/50 | 5 | 0 | — |
| fiction | closed | 0/50 | 50 | 0 | — |
| fiction | missing | 49/50 | 49 | 1 | — |
| fiction | search | 1/50 | 0 | 0 | 0 |
| fiction | supplied | 39/50 | 2 | 0 | — |
| real | bm25 | 9/50 | 15 | 0 | 9 |
| real | closed | 1/50 | 34 | 1 | — |
| real | search | 1/50 | 19 | 10 | 2 |
| real | supplied | 20/50 | 5 | 0 | — |

- real (50 paired) — 19 supplied-only wins, 0 search-only wins. 1 of the supplied-only wins had both records in search. 2 retrieved both records, 32 issued no queries.
- fiction (50 paired) — 38 supplied-only wins, 0 search-only wins. 0 of the supplied-only wins had both records in search. 0 retrieved both records, 50 issued no queries.
- Correct in both the original and changed fictional archive on 28/50 cases.

## student-direct-48-refine-kernels

| Task | Condition | Exact | Abstain | Truncated | Both supports |
|---|---|---:|---:|---:|---:|
| fiction | refined | 32/50 | 3 | 0 | 47 |
| fiction | replay | 25/50 | 14 | 0 | 36 |
| real | refined | 11/49 | 10 | 0 | 15 |
| real | replay | 11/49 | 10 | 0 | 15 |

- real (49 paired) — refinement changed records on 2 questions. 0 answers improved and 0 regressed.
- fiction (50 paired) — refinement changed records on 11 questions. 7 answers improved and 0 regressed.

## student-direct-48-refine

| Task | Condition | Exact | Abstain | Truncated | Both supports |
|---|---|---:|---:|---:|---:|
| fiction | refined | 29/50 | 4 | 0 | 47 |
| fiction | replay | 22/50 | 13 | 0 | 38 |
| real | refined | 10/49 | 12 | 0 | 13 |
| real | replay | 10/49 | 12 | 0 | 13 |

- real (49 paired) — refinement changed records on 4 questions. 0 answers improved and 0 regressed.
- fiction (50 paired) — refinement changed records on 9 questions. 7 answers improved and 0 regressed.

## student-direct-48-staged-kernels-grouped-16

| Task | Condition | Exact | Abstain | Truncated | Both supports |
|---|---|---:|---:|---:|---:|
| fiction | staged | 23/50 | 14 | 0 | 36 |
| real | staged | 9/50 | 13 | 1 | 12 |


## student-direct-48-staged-kernels

| Task | Condition | Exact | Abstain | Truncated | Both supports |
|---|---|---:|---:|---:|---:|
| fiction | staged | 24/50 | 14 | 0 | 36 |
| real | staged | 11/50 | 10 | 1 | 15 |


## student-direct-48-staged

| Task | Condition | Exact | Abstain | Truncated | Both supports |
|---|---|---:|---:|---:|---:|
| fiction | staged | 23/50 | 12 | 0 | 38 |
| real | staged | 10/50 | 12 | 1 | 13 |


## student-direct-48-wording

| Task | Condition | Exact | Abstain | Truncated | Both supports |
|---|---|---:|---:|---:|---:|
| fiction | search | 1/50 | 0 | 0 | 0 |
| fiction | search-no-format | 0/50 | 29 | 17 | 0 |

- search used search on 0/50 questions.
- search-no-format used search on 0/50 questions.

## student-direct-48

| Task | Condition | Exact | Abstain | Truncated | Both supports |
|---|---|---:|---:|---:|---:|
| control | closed | 43/50 | 0 | 0 | — |
| fiction | bm25 | 0/50 | 33 | 14 | 0 |
| fiction | changed | 35/50 | 4 | 0 | — |
| fiction | closed | 0/50 | 50 | 0 | — |
| fiction | missing | 49/50 | 49 | 1 | — |
| fiction | search | 1/50 | 0 | 0 | 0 |
| fiction | supplied | 38/50 | 2 | 0 | — |
| real | bm25 | 8/50 | 16 | 0 | 9 |
| real | closed | 1/50 | 35 | 1 | — |
| real | search | 1/50 | 19 | 8 | 2 |
| real | supplied | 20/50 | 5 | 0 | — |

- real (50 paired) — 19 supplied-only wins, 0 search-only wins. 1 of the supplied-only wins had both records in search. 2 retrieved both records, 31 issued no queries.
- fiction (50 paired) — 37 supplied-only wins, 0 search-only wins. 0 of the supplied-only wins had both records in search. 0 retrieved both records, 50 issued no queries.
- Correct in both the original and changed fictional archive on 28/50 cases.

## student-think-1024

| Task | Condition | Exact | Abstain | Truncated | Both supports |
|---|---|---:|---:|---:|---:|
| control | closed | 9/10 | 0 | 1 | — |
| fiction | bm25 | 0/10 | 2 | 8 | 0 |
| fiction | changed | 7/10 | 0 | 3 | — |
| fiction | closed | 0/10 | 0 | 10 | — |
| fiction | missing | 3/10 | 3 | 7 | — |
| fiction | search | 0/10 | 0 | 10 | 0 |
| fiction | supplied | 5/10 | 0 | 5 | — |
| real | bm25 | 1/10 | 0 | 8 | 1 |
| real | closed | 0/10 | 0 | 6 | — |
| real | search | 0/10 | 0 | 9 | 0 |
| real | supplied | 2/10 | 0 | 7 | — |

- real (10 paired) — 2 supplied-only wins, 0 search-only wins. 0 of the supplied-only wins had both records in search. 0 retrieved both records, 10 issued no queries.
- fiction (10 paired) — 5 supplied-only wins, 0 search-only wins. 0 of the supplied-only wins had both records in search. 0 retrieved both records, 10 issued no queries.
- Correct in both the original and changed fictional archive on 5/10 cases.

## teacher-direct-48-staged

| Task | Condition | Exact | Abstain | Truncated | Both supports |
|---|---|---:|---:|---:|---:|
| fiction | staged | 49/50 | 0 | 0 | 50 |
| real | staged | 18/50 | 8 | 0 | 13 |


## teacher-direct-48

| Task | Condition | Exact | Abstain | Truncated | Both supports |
|---|---|---:|---:|---:|---:|
| control | closed | 50/50 | 0 | 0 | — |
| fiction | bm25 | 0/50 | 50 | 0 | 0 |
| fiction | changed | 50/50 | 0 | 0 | — |
| fiction | closed | 1/50 | 0 | 0 | — |
| fiction | missing | 50/50 | 50 | 0 | — |
| fiction | search | 0/50 | 49 | 0 | 0 |
| fiction | supplied | 50/50 | 0 | 0 | — |
| real | bm25 | 14/50 | 11 | 0 | 9 |
| real | closed | 7/50 | 9 | 0 | — |
| real | search | 5/50 | 13 | 0 | 0 |
| real | supplied | 29/50 | 3 | 0 | — |

- real (50 paired) — 26 supplied-only wins, 2 search-only wins. 0 of the supplied-only wins had both records in search. 0 retrieved both records, 50 issued no queries.
- fiction (50 paired) — 50 supplied-only wins, 0 search-only wins. 0 of the supplied-only wins had both records in search. 0 retrieved both records, 50 issued no queries.
- Correct in both the original and changed fictional archive on 50/50 cases.

### student-direct-48-kernels-grouped-16 compared with the original order

Of 550 matched outcomes, exact matches changed from 197 to 197. 3 improved and 3 regressed. 29 final strings and 5 query sequences changed.

### student-direct-48-refine with optional kernels

Of 198 matched outcomes, exact matches changed from 71 to 79. 9 improved and 1 regressed. 16 final strings and 0 query sequences changed.

### student-direct-48-staged-kernels-grouped-16 compared with the original order

Of 100 matched outcomes, exact matches changed from 35 to 32. 0 improved and 3 regressed. 7 final strings and 23 query sequences changed.

### student-direct-48-staged with optional kernels

Of 100 matched outcomes, exact matches changed from 33 to 35. 4 improved and 2 regressed. 11 final strings and 27 query sequences changed.

### student-direct-48 with optional kernels

Of 550 matched outcomes, exact matches changed from 196 to 197. 3 improved and 2 regressed. 24 final strings and 2 query sequences changed.

### real with staged on 50 paired questions

The teacher solved 18 questions that the closed-book student missed. Of those, the student solved 13 with supplied evidence and 8 with its own searches.

### fiction with staged on 50 paired questions

The teacher solved 49 questions that the closed-book student missed. Of those, the student solved 38 with supplied evidence and 22 with its own searches.

### real with search on 50 paired questions

The teacher solved 5 questions that the closed-book student missed. Of those, the student solved 4 with supplied evidence and 0 with its own searches.

### fiction with search on 50 paired questions

The teacher solved 0 questions that the closed-book student missed. Of those, the student solved 0 with supplied evidence and 0 with its own searches.
