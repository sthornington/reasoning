# Dense baselines with the same short-answer protocol

Counts are out of 50. The final columns compare the 14B and 8B models on identical questions. Changes are percentage points with exploratory paired percentile intervals from 5,000 resamples. A constant difference yields a zero-width empirical interval. These intervals have no correction for multiple comparisons. More truncation means worse performance. Query frequency alone has no preferred direction.

| Outcome | 3B | 8B | 14B | 14B only | 8B only | Change [95% interval] |
|---|---:|---:|---:|---:|---:|---:|
| Date arithmetic | 44 | 43 | 47 | 7 | 3 | +8 [-4, +20] |
| fiction · closed | 0 | 0 | 1 | 1 | 0 | +2 [+0, +6] |
| fiction · supplied | 36 | 18 | 48 | 30 | 0 | +60 [+46, +74] |
| fiction · optional query issued | 0 | 0 | 0 | 0 | 0 | +0 [+0, +0] |
| fiction · both supports found in staged | 36 | 1 | 34 | 33 | 0 | +66 [+52, +78] |
| fiction · staged exact | 23 | 0 | 32 | 32 | 0 | +64 [+50, +78] |
| fiction · staged exact with both supports | 23 | 0 | 32 | 32 | 0 | +64 [+50, +78] |
| fiction · staged truncated | 0 | 49 | 11 | 0 | 38 | -76 [-88, -64] |
| fiction · supplied and changed both exact | 28 | 10 | 47 | 37 | 0 | +74 [+62, +86] |
| fiction · abstained on missing record | 49 | 0 | 0 | 0 | 0 | +0 [+0, +0] |
| fiction · supplied accepting equation | 36 | 36 | 48 | 13 | 1 | +24 [+12, +38] |
| fiction · changed accepting equation | 35 | 34 | 48 | 16 | 2 | +28 [+14, +42] |
| fiction · both accepting equations | 28 | 28 | 47 | 21 | 2 | +38 [+22, +54] |
| real · closed | 1 | 0 | 5 | 5 | 0 | +10 [+2, +20] |
| real · supplied | 20 | 21 | 27 | 9 | 3 | +12 [-2, +24] |
| real · optional query issued | 21 | 0 | 20 | 20 | 0 | +40 [+26, +54] |
| real · both supports found in staged | 12 | 0 | 10 | 10 | 0 | +20 [+10, +32] |
| real · staged exact | 9 | 0 | 13 | 13 | 0 | +26 [+14, +38] |
| real · staged exact with both supports | 8 | 0 | 7 | 7 | 0 | +14 [+6, +24] |
| real · staged truncated | 1 | 50 | 9 | 0 | 41 | -82 [-92, -70] |
