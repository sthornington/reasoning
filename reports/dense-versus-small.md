# Dense baselines with the same short-answer protocol

Counts are out of 50. The final columns compare the 14B and 3B models on identical questions. Changes are percentage points with exploratory paired percentile intervals from 5,000 resamples. A constant difference yields a zero-width empirical interval. These intervals have no correction for multiple comparisons. More truncation means worse performance. Query frequency alone has no preferred direction.

| Outcome | 3B | 8B | 14B | 14B only | 3B only | Change [95% interval] |
|---|---:|---:|---:|---:|---:|---:|
| Date arithmetic | 44 | 43 | 47 | 3 | 0 | +6 [+0, +14] |
| fiction · closed | 0 | 0 | 1 | 1 | 0 | +2 [+0, +6] |
| fiction · supplied | 36 | 18 | 48 | 13 | 1 | +24 [+12, +38] |
| fiction · optional query issued | 0 | 0 | 0 | 0 | 0 | +0 [+0, +0] |
| fiction · both supports found in staged | 36 | 1 | 34 | 11 | 13 | -4 [-24, +16] |
| fiction · staged exact | 23 | 0 | 32 | 20 | 11 | +18 [-4, +40] |
| fiction · staged exact with both supports | 23 | 0 | 32 | 20 | 11 | +18 [-4, +40] |
| fiction · staged truncated | 0 | 49 | 11 | 11 | 0 | +22 [+12, +34] |
| fiction · supplied and changed both exact | 28 | 10 | 47 | 19 | 0 | +38 [+26, +52] |
| fiction · abstained on missing record | 49 | 0 | 0 | 0 | 49 | -98 [-100, -94] |
| fiction · supplied accepting equation | 36 | 36 | 48 | 13 | 1 | +24 [+12, +38] |
| fiction · changed accepting equation | 35 | 34 | 48 | 13 | 0 | +26 [+14, +38] |
| fiction · both accepting equations | 28 | 28 | 47 | 19 | 0 | +38 [+26, +52] |
| real · closed | 1 | 0 | 5 | 4 | 0 | +8 [+2, +16] |
| real · supplied | 20 | 21 | 27 | 8 | 1 | +14 [+2, +26] |
| real · optional query issued | 21 | 0 | 20 | 10 | 11 | -2 [-20, +16] |
| real · both supports found in staged | 12 | 0 | 10 | 3 | 5 | -4 [-16, +6] |
| real · staged exact | 9 | 0 | 13 | 6 | 2 | +8 [-2, +20] |
| real · staged exact with both supports | 8 | 0 | 7 | 2 | 3 | -2 [-10, +6] |
| real · staged truncated | 1 | 50 | 9 | 9 | 1 | +16 [+4, +28] |
