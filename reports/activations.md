# Where a changed measurement changes a decision

A single digit changes in a corrected reading. Does a particular block pass on the digit, or does its effect depend on whether the correct decision changes? We swap activations between matched inputs to find candidates. [Read the protocol and controls](ACTIVATIONS.md).

This map covers a 3.22B dense student after search training. The values are differences in A versus B logits. For a decision that should change, we measure how far the swap moves the model toward the other choice. We subtract the same shift when the identical digit change leaves the correct decision unchanged. A positive result suggests a role in the comparison. Only independent weight tests can show the consequences of editing that site.

## Explore the 52 sites

The unedited model generated both correct first tokens on 4 of 12 discovery families. The largest signed effect was at **0.mlp**. Layer and head numbers start at zero. Outlines mark sites selected for replication. Green indicates a positive effect, amber a negative one. Color intensity scales to the strongest absolute effect within each grid. Open any cell for the underlying shifts.

A flip counts a change from the correct side of the A versus B margin to the wrong one. Denominators include all attempts. The earlier margin can already be wrong. Neither the chosen word nor the margin guarantees an accurate report citation.

### Attention outputs

<div class="sitemap"><details class="cell" style="background:rgba(14,131,109,0.093);"><summary>0<br><b>+0.03</b></summary><p>Crossing +0.078<br>Control +0.048<br>Flips 0 of 24<br>Control flips 0 of 48</p></details><details class="cell" style="background:rgba(14,131,109,0.308);"><summary>1<br><b>+0.75</b></summary><p>Crossing +1.458<br>Control +0.704<br>Flips 3 of 24<br>Control flips 2 of 48</p></details><details class="cell" style="background:rgba(193,93,21,0.083);"><summary>2<br><b>-0.02</b></summary><p>Crossing -0.078<br>Control -0.059<br>Flips 0 of 24<br>Control flips 0 of 48</p></details><details class="cell" style="background:rgba(14,131,109,0.142);"><summary>3<br><b>+0.11</b></summary><p>Crossing +0.021<br>Control -0.089<br>Flips 0 of 24<br>Control flips 0 of 48</p></details><details class="cell" style="background:rgba(14,131,109,0.107);"><summary>4<br><b>+0.05</b></summary><p>Crossing -0.042<br>Control -0.089<br>Flips 0 of 24<br>Control flips 0 of 48</p></details><details class="cell" style="background:rgba(14,131,109,0.276);"><summary>5<br><b>+0.59</b></summary><p>Crossing +0.094<br>Control -0.493<br>Flips 0 of 24<br>Control flips 0 of 48</p></details><details class="cell" style="background:rgba(14,131,109,0.186);"><summary>6<br><b>+0.22</b></summary><p>Crossing +0.094<br>Control -0.129<br>Flips 0 of 24<br>Control flips 0 of 48</p></details><details class="cell" style="background:rgba(14,131,109,0.440);outline:2px solid currentColor;"><summary>7<br><b>+1.68</b></summary><p>Crossing +1.958<br>Control +0.276<br>Flips 3 of 24<br>Control flips 1 of 48</p></details><details class="cell" style="background:rgba(193,93,21,0.128);"><summary>8<br><b>-0.08</b></summary><p>Crossing -0.078<br>Control +0.003<br>Flips 0 of 24<br>Control flips 0 of 48</p></details><details class="cell" style="background:rgba(193,93,21,0.165);"><summary>9<br><b>-0.16</b></summary><p>Crossing +0.146<br>Control +0.310<br>Flips 0 of 24<br>Control flips 1 of 48</p></details><details class="cell" style="background:rgba(14,131,109,0.148);"><summary>10<br><b>+0.12</b></summary><p>Crossing +0.031<br>Control -0.091<br>Flips 0 of 24<br>Control flips 0 of 48</p></details><details class="cell" style="background:rgba(193,93,21,0.051);outline:2px solid currentColor;"><summary>11<br><b>-0.00</b></summary><p>Crossing +0.010<br>Control +0.012<br>Flips 0 of 24<br>Control flips 0 of 48</p></details><details class="cell" style="background:rgba(14,131,109,0.129);"><summary>12<br><b>+0.08</b></summary><p>Crossing +0.047<br>Control -0.036<br>Flips 1 of 24<br>Control flips 0 of 48</p></details><details class="cell" style="background:rgba(193,93,21,0.164);"><summary>13<br><b>-0.16</b></summary><p>Crossing +0.182<br>Control +0.345<br>Flips 0 of 24<br>Control flips 0 of 48</p></details><details class="cell" style="background:rgba(14,131,109,0.342);"><summary>14<br><b>+0.96</b></summary><p>Crossing +1.891<br>Control +0.931<br>Flips 4 of 24<br>Control flips 3 of 48</p></details><details class="cell" style="background:rgba(14,131,109,0.323);"><summary>15<br><b>+0.84</b></summary><p>Crossing +0.927<br>Control +0.087<br>Flips 2 of 24<br>Control flips 1 of 48</p></details><details class="cell" style="background:rgba(14,131,109,0.388);"><summary>16<br><b>+1.27</b></summary><p>Crossing +2.214<br>Control +0.941<br>Flips 3 of 24<br>Control flips 3 of 48</p></details><details class="cell" style="background:rgba(14,131,109,0.300);"><summary>17<br><b>+0.71</b></summary><p>Crossing +1.411<br>Control +0.702<br>Flips 1 of 24<br>Control flips 1 of 48</p></details><details class="cell" style="background:rgba(14,131,109,0.092);"><summary>18<br><b>+0.03</b></summary><p>Crossing -0.167<br>Control -0.195<br>Flips 0 of 24<br>Control flips 0 of 48</p></details><details class="cell" style="background:rgba(14,131,109,0.321);"><summary>19<br><b>+0.83</b></summary><p>Crossing +1.682<br>Control +0.852<br>Flips 2 of 24<br>Control flips 0 of 48</p></details><details class="cell" style="background:rgba(193,93,21,0.162);"><summary>20<br><b>-0.16</b></summary><p>Crossing -0.391<br>Control -0.233<br>Flips 0 of 24<br>Control flips 0 of 48</p></details><details class="cell" style="background:rgba(14,131,109,0.371);"><summary>21<br><b>+1.15</b></summary><p>Crossing +2.031<br>Control +0.882<br>Flips 3 of 24<br>Control flips 2 of 48</p></details><details class="cell" style="background:rgba(14,131,109,0.216);"><summary>22<br><b>+0.33</b></summary><p>Crossing +0.667<br>Control +0.340<br>Flips 0 of 24<br>Control flips 0 of 48</p></details><details class="cell" style="background:rgba(14,131,109,0.162);"><summary>23<br><b>+0.16</b></summary><p>Crossing +0.281<br>Control +0.124<br>Flips 0 of 24<br>Control flips 0 of 48</p></details><details class="cell" style="background:rgba(14,131,109,0.069);"><summary>24<br><b>+0.01</b></summary><p>Crossing -0.005<br>Control -0.014<br>Flips 0 of 24<br>Control flips 0 of 48</p></details><details class="cell" style="background:rgba(14,131,109,0.140);"><summary>25<br><b>+0.11</b></summary><p>Crossing +0.135<br>Control +0.030<br>Flips 0 of 24<br>Control flips 0 of 48</p></details></div>

### Feed-forward outputs

<div class="sitemap"><details class="cell" style="background:rgba(14,131,109,0.440);outline:2px solid currentColor;"><summary>0<br><b>+2.71</b></summary><p>Crossing +4.547<br>Control +1.836<br>Flips 8 of 24<br>Control flips 5 of 48</p></details><details class="cell" style="background:rgba(14,131,109,0.192);"><summary>1<br><b>+0.39</b></summary><p>Crossing +1.083<br>Control +0.693<br>Flips 1 of 24<br>Control flips 1 of 48</p></details><details class="cell" style="background:rgba(14,131,109,0.131);"><summary>2<br><b>+0.14</b></summary><p>Crossing +0.333<br>Control +0.193<br>Flips 0 of 24<br>Control flips 0 of 48</p></details><details class="cell" style="background:rgba(14,131,109,0.116);"><summary>3<br><b>+0.10</b></summary><p>Crossing +0.219<br>Control +0.120<br>Flips 0 of 24<br>Control flips 0 of 48</p></details><details class="cell" style="background:rgba(14,131,109,0.173);"><summary>4<br><b>+0.30</b></summary><p>Crossing +0.672<br>Control +0.372<br>Flips 0 of 24<br>Control flips 0 of 48</p></details><details class="cell" style="background:rgba(14,131,109,0.136);"><summary>5<br><b>+0.16</b></summary><p>Crossing +0.479<br>Control +0.322<br>Flips 1 of 24<br>Control flips 0 of 48</p></details><details class="cell" style="background:rgba(14,131,109,0.115);"><summary>6<br><b>+0.10</b></summary><p>Crossing +0.036<br>Control -0.060<br>Flips 0 of 24<br>Control flips 1 of 48</p></details><details class="cell" style="background:rgba(14,131,109,0.250);"><summary>7<br><b>+0.75</b></summary><p>Crossing +0.365<br>Control -0.383<br>Flips 0 of 24<br>Control flips 0 of 48</p></details><details class="cell" style="background:rgba(193,93,21,0.112);"><summary>8<br><b>-0.09</b></summary><p>Crossing +0.245<br>Control +0.333<br>Flips 0 of 24<br>Control flips 1 of 48</p></details><details class="cell" style="background:rgba(14,131,109,0.227);"><summary>9<br><b>+0.59</b></summary><p>Crossing +0.964<br>Control +0.374<br>Flips 0 of 24<br>Control flips 0 of 48</p></details><details class="cell" style="background:rgba(14,131,109,0.246);"><summary>10<br><b>+0.72</b></summary><p>Crossing +1.422<br>Control +0.703<br>Flips 3 of 24<br>Control flips 1 of 48</p></details><details class="cell" style="background:rgba(14,131,109,0.189);"><summary>11<br><b>+0.38</b></summary><p>Crossing +0.547<br>Control +0.172<br>Flips 2 of 24<br>Control flips 0 of 48</p></details><details class="cell" style="background:rgba(14,131,109,0.118);"><summary>12<br><b>+0.10</b></summary><p>Crossing +0.161<br>Control +0.059<br>Flips 0 of 24<br>Control flips 0 of 48</p></details><details class="cell" style="background:rgba(14,131,109,0.159);"><summary>13<br><b>+0.24</b></summary><p>Crossing +0.521<br>Control +0.283<br>Flips 1 of 24<br>Control flips 0 of 48</p></details><details class="cell" style="background:rgba(193,93,21,0.069);"><summary>14<br><b>-0.01</b></summary><p>Crossing -0.057<br>Control -0.043<br>Flips 1 of 24<br>Control flips 0 of 48</p></details><details class="cell" style="background:rgba(193,93,21,0.061);"><summary>15<br><b>-0.01</b></summary><p>Crossing -0.036<br>Control -0.029<br>Flips 0 of 24<br>Control flips 0 of 48</p></details><details class="cell" style="background:rgba(193,93,21,0.189);"><summary>16<br><b>-0.38</b></summary><p>Crossing -0.745<br>Control -0.370<br>Flips 0 of 24<br>Control flips 0 of 48</p></details><details class="cell" style="background:rgba(14,131,109,0.171);"><summary>17<br><b>+0.29</b></summary><p>Crossing +0.438<br>Control +0.146<br>Flips 0 of 24<br>Control flips 0 of 48</p></details><details class="cell" style="background:rgba(193,93,21,0.072);"><summary>18<br><b>-0.02</b></summary><p>Crossing -0.016<br>Control +0.001<br>Flips 0 of 24<br>Control flips 1 of 48</p></details><details class="cell" style="background:rgba(14,131,109,0.184);"><summary>19<br><b>+0.35</b></summary><p>Crossing +0.667<br>Control +0.314<br>Flips 0 of 24<br>Control flips 0 of 48</p></details><details class="cell" style="background:rgba(14,131,109,0.107);"><summary>20<br><b>+0.08</b></summary><p>Crossing +0.240<br>Control +0.163<br>Flips 0 of 24<br>Control flips 1 of 48</p></details><details class="cell" style="background:rgba(14,131,109,0.156);"><summary>21<br><b>+0.23</b></summary><p>Crossing +0.406<br>Control +0.178<br>Flips 0 of 24<br>Control flips 0 of 48</p></details><details class="cell" style="background:rgba(14,131,109,0.245);"><summary>22<br><b>+0.71</b></summary><p>Crossing +1.115<br>Control +0.402<br>Flips 0 of 24<br>Control flips 0 of 48</p></details><details class="cell" style="background:rgba(14,131,109,0.261);"><summary>23<br><b>+0.83</b></summary><p>Crossing +1.573<br>Control +0.743<br>Flips 2 of 24<br>Control flips 0 of 48</p></details><details class="cell" style="background:rgba(14,131,109,0.206);"><summary>24<br><b>+0.47</b></summary><p>Crossing +0.922<br>Control +0.453<br>Flips 0 of 24<br>Control flips 0 of 48</p></details><details class="cell" style="background:rgba(193,93,21,0.205);"><summary>25<br><b>-0.46</b></summary><p>Crossing -0.763<br>Control -0.299<br>Flips 0 of 24<br>Control flips 1 of 48</p></details></div>

## Replication on new cases

The same 24 new families appear with familiar and changed correction wording. Only the leading site also gets position-specific swaps. Intervals resample families together. A comparison is provisional when its interval includes zero. The pre-digit swap is a negative control.

### Familiar wording

The unedited model produced both correct first tokens on 10 of 24 families.

| Site | Crossing | Control | Difference | 95% interval | Decision flips | Control flips |
|---|---:|---:|---:|---:|---:|---:|
| 0.mlp.all | +4.719 | +1.932 | +2.787 | +1.842 to +3.983 | 19/48 | 9/96 |
| 0.mlp.digit | +4.628 | +1.904 | +2.723 | +1.822 to +3.976 | 19/48 | 8/96 |
| 0.mlp.later | +0.086 | +0.009 | +0.077 | -0.029 to +0.243 | 1/48 | 0/96 |
| 0.mlp.readout | +0.008 | +0.005 | +0.003 | -0.023 to +0.029 | 0/48 | 0/96 |
| 0.mlp.before | +0.000 | +0.000 | +0.000 | +0.000 to +0.000 | 0/48 | 0/96 |
| 7.attn.all | +2.607 | +0.720 | +1.887 | +1.257 to +2.633 | 10/48 | 6/96 |
| 11.attn.all | +0.117 | +0.051 | +0.066 | -0.065 to +0.209 | 1/48 | 1/96 |

### Changed wording

The unedited model produced both correct first tokens on 9 of 24 families.

| Site | Crossing | Control | Difference | 95% interval | Decision flips | Control flips |
|---|---:|---:|---:|---:|---:|---:|
| 0.mlp.all | +4.605 | +1.279 | +3.326 | +2.472 to +4.234 | 15/48 | 7/96 |
| 0.mlp.digit | +4.426 | +1.217 | +3.208 | +2.378 to +4.100 | 15/48 | 7/96 |
| 0.mlp.later | +0.049 | +0.020 | +0.030 | -0.019 to +0.088 | 0/48 | 0/96 |
| 0.mlp.readout | -0.010 | +0.005 | -0.015 | -0.039 to +0.008 | 0/48 | 0/96 |
| 0.mlp.before | +0.000 | +0.000 | +0.000 | +0.000 to +0.000 | 0/48 | 0/96 |
| 7.attn.all | +2.497 | +0.150 | +2.348 | +1.790 to +2.947 | 7/48 | 2/96 |
| 11.attn.all | +0.327 | +0.191 | +0.136 | -0.018 to +0.318 | 1/48 | 1/96 |

## Individual attention heads

At 7.attn, head 6 has the largest signed discovery effect. Head 22 is the quiet control. Head 12 is the control selected by weight norm. The grid shows discovery results. The table tests those choices on new cases.

<div class="sitemap"><details class="cell" style="background:rgba(193,93,21,0.071);"><summary>0<br><b>-0.00</b></summary><p>Crossing -0.021<br>Control -0.017<br>Flips 0 of 24<br>Control flips 0 of 48</p></details><details class="cell" style="background:rgba(14,131,109,0.103);"><summary>1<br><b>+0.02</b></summary><p>Crossing -0.005<br>Control -0.021<br>Flips 0 of 24<br>Control flips 0 of 48</p></details><details class="cell" style="background:rgba(14,131,109,0.125);"><summary>2<br><b>+0.03</b></summary><p>Crossing +0.016<br>Control -0.013<br>Flips 0 of 24<br>Control flips 0 of 48</p></details><details class="cell" style="background:rgba(193,93,21,0.066);"><summary>3<br><b>-0.00</b></summary><p>Crossing -0.010<br>Control -0.008<br>Flips 0 of 24<br>Control flips 0 of 48</p></details><details class="cell" style="background:rgba(14,131,109,0.108);"><summary>4<br><b>+0.02</b></summary><p>Crossing +0.016<br>Control -0.003<br>Flips 0 of 24<br>Control flips 0 of 48</p></details><details class="cell" style="background:rgba(193,93,21,0.121);"><summary>5<br><b>-0.03</b></summary><p>Crossing -0.010<br>Control +0.016<br>Flips 0 of 24<br>Control flips 0 of 48</p></details><details class="cell" style="background:rgba(14,131,109,0.440);outline:2px solid currentColor;"><summary>6<br><b>+0.63</b></summary><p>Crossing +0.224<br>Control -0.406<br>Flips 0 of 24<br>Control flips 0 of 48</p></details><details class="cell" style="background:rgba(14,131,109,0.119);"><summary>7<br><b>+0.02</b></summary><p>Crossing +0.010<br>Control -0.014<br>Flips 0 of 24<br>Control flips 0 of 48</p></details><details class="cell" style="background:rgba(14,131,109,0.131);"><summary>8<br><b>+0.03</b></summary><p>Crossing +0.031<br>Control -0.001<br>Flips 0 of 24<br>Control flips 0 of 48</p></details><details class="cell" style="background:rgba(14,131,109,0.095);"><summary>9<br><b>+0.01</b></summary><p>Crossing +0.005<br>Control -0.007<br>Flips 0 of 24<br>Control flips 0 of 48</p></details><details class="cell" style="background:rgba(193,93,21,0.076);"><summary>10<br><b>-0.01</b></summary><p>Crossing -0.016<br>Control -0.010<br>Flips 0 of 24<br>Control flips 0 of 48</p></details><details class="cell" style="background:rgba(14,131,109,0.058);"><summary>11<br><b>+0.00</b></summary><p>Crossing -0.005<br>Control -0.007<br>Flips 0 of 24<br>Control flips 0 of 48</p></details><details class="cell" style="background:rgba(14,131,109,0.097);outline:2px solid currentColor;"><summary>12<br><b>+0.01</b></summary><p>Crossing +0.000<br>Control -0.013<br>Flips 0 of 24<br>Control flips 0 of 48</p></details><details class="cell" style="background:rgba(14,131,109,0.085);"><summary>13<br><b>+0.01</b></summary><p>Crossing -0.005<br>Control -0.013<br>Flips 0 of 24<br>Control flips 0 of 48</p></details><details class="cell" style="background:rgba(14,131,109,0.123);"><summary>14<br><b>+0.03</b></summary><p>Crossing -0.016<br>Control -0.043<br>Flips 0 of 24<br>Control flips 0 of 48</p></details><details class="cell" style="background:rgba(14,131,109,0.088);"><summary>15<br><b>+0.01</b></summary><p>Crossing +0.000<br>Control -0.009<br>Flips 0 of 24<br>Control flips 0 of 48</p></details><details class="cell" style="background:rgba(193,93,21,0.095);"><summary>16<br><b>-0.01</b></summary><p>Crossing -0.026<br>Control -0.014<br>Flips 0 of 24<br>Control flips 0 of 48</p></details><details class="cell" style="background:rgba(193,93,21,0.129);"><summary>17<br><b>-0.03</b></summary><p>Crossing -0.021<br>Control +0.010<br>Flips 0 of 24<br>Control flips 0 of 48</p></details><details class="cell" style="background:rgba(14,131,109,0.108);"><summary>18<br><b>+0.02</b></summary><p>Crossing +0.005<br>Control -0.013<br>Flips 0 of 24<br>Control flips 0 of 48</p></details><details class="cell" style="background:rgba(193,93,21,0.066);"><summary>19<br><b>-0.00</b></summary><p>Crossing +0.005<br>Control +0.008<br>Flips 0 of 24<br>Control flips 0 of 48</p></details><details class="cell" style="background:rgba(14,131,109,0.058);"><summary>20<br><b>+0.00</b></summary><p>Crossing +0.005<br>Control +0.004<br>Flips 0 of 24<br>Control flips 0 of 48</p></details><details class="cell" style="background:rgba(193,93,21,0.071);"><summary>21<br><b>-0.00</b></summary><p>Crossing +0.005<br>Control +0.009<br>Flips 0 of 24<br>Control flips 0 of 48</p></details><details class="cell" style="background:rgba(14,131,109,0.040);outline:2px solid currentColor;"><summary>22<br><b>+0.00</b></summary><p>Crossing +0.010<br>Control +0.010<br>Flips 0 of 24<br>Control flips 0 of 48</p></details><details class="cell" style="background:rgba(14,131,109,0.076);"><summary>23<br><b>+0.01</b></summary><p>Crossing +0.005<br>Control +0.000<br>Flips 0 of 24<br>Control flips 0 of 48</p></details><details class="cell" style="background:rgba(193,93,21,0.058);"><summary>24<br><b>-0.00</b></summary><p>Crossing +0.073<br>Control +0.074<br>Flips 0 of 24<br>Control flips 0 of 48</p></details><details class="cell" style="background:rgba(14,131,109,0.115);"><summary>25<br><b>+0.02</b></summary><p>Crossing +0.026<br>Control +0.004<br>Flips 0 of 24<br>Control flips 0 of 48</p></details><details class="cell" style="background:rgba(193,93,21,0.088);"><summary>26<br><b>-0.01</b></summary><p>Crossing -0.042<br>Control -0.033<br>Flips 0 of 24<br>Control flips 0 of 48</p></details><details class="cell" style="background:rgba(14,131,109,0.400);"><summary>27<br><b>+0.51</b></summary><p>Crossing +0.906<br>Control +0.396<br>Flips 1 of 24<br>Control flips 0 of 48</p></details><details class="cell" style="background:rgba(193,93,21,0.066);"><summary>28<br><b>-0.00</b></summary><p>Crossing -0.005<br>Control -0.003<br>Flips 0 of 24<br>Control flips 0 of 48</p></details><details class="cell" style="background:rgba(193,93,21,0.081);"><summary>29<br><b>-0.01</b></summary><p>Crossing -0.021<br>Control -0.014<br>Flips 0 of 24<br>Control flips 0 of 48</p></details><details class="cell" style="background:rgba(193,93,21,0.071);"><summary>30<br><b>-0.00</b></summary><p>Crossing +0.005<br>Control +0.009<br>Flips 0 of 24<br>Control flips 0 of 48</p></details><details class="cell" style="background:rgba(14,131,109,0.040);"><summary>31<br><b>+0.00</b></summary><p>Crossing -0.005<br>Control -0.005<br>Flips 0 of 24<br>Control flips 0 of 48</p></details></div>

| Site | Crossing | Control | Difference | 95% interval | Decision flips | Control flips |
|---|---:|---:|---:|---:|---:|---:|
| Familiar · peak 6 | +0.159 | -0.242 | +0.400 | +0.111 to +0.694 | 1/48 | 1/96 |
| Familiar · quiet 22 | +0.008 | +0.009 | -0.001 | -0.033 to +0.027 | 0/48 | 0/96 |
| Familiar · matched 12 | +0.016 | +0.005 | +0.011 | -0.016 to +0.040 | 0/48 | 0/96 |
| Variant · peak 6 | +0.079 | -0.131 | +0.210 | +0.016 to +0.405 | 0/48 | 2/96 |
| Variant · quiet 22 | -0.017 | +0.007 | -0.023 | -0.053 to +0.007 | 0/48 | 0/96 |
| Variant · matched 12 | -0.036 | -0.001 | -0.036 | -0.060 to -0.012 | 0/48 | 0/96 |

## Do two heads work together?

This exploratory check swaps heads 6 and 27 together. The comparison swaps 6 with norm control 12. Interaction is the combined effect minus the sum of the individual effects. Nonzero values can arise from downstream nonlinearities. All results reuse the replication cases.

| Wording | Heads | Combined effect | Sum of individuals | Interaction | 95% interval | Flips /48 |
|---|---|---:|---:|---:|---:|---:|
| Familiar | 6 + 27 | +1.382 | +0.655 | +0.727 | +0.194 to +1.410 | 6 |
| Familiar | 6 + 12 | +0.426 | +0.411 | +0.014 | -0.038 to +0.062 | 1 |
| Variant | 6 + 27 | +1.458 | +1.348 | +0.111 | -0.082 to +0.314 | 6 |
| Variant | 6 + 12 | +0.230 | +0.174 | +0.055 | +0.017 to +0.092 | 0 |

## Direct changes to the weights

Each arm starts from the intact checkpoint. Zero removes one head's output contribution. Up multiplies it by 1.25. Both choices and citations must be right on each of 48 new pairs per wording. Losses and gains are counted against the unedited model across all three versions. The reasoning and search columns count correct answers and show the number of earlier successes lost in parentheses. No candidate is written back to the original checkpoint.

| Intervention | Familiar | Changed | New | Pairs lost | Pairs gained | Reasoning /96 | Decisions /40 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Unchanged | 21 | 13 | 32 | 0 | 0 | 46 (−0) | 38 (−0) |
| Peak Zero | 20 | 13 | 33 | 4 | 4 | 44 (−3) | 37 (−1) |
| Quiet Zero | 22 | 12 | 33 | 1 | 2 | 45 (−1) | 34 (−4) |
| Matched Zero | 19 | 14 | 33 | 2 | 2 | 44 (−2) | 38 (−0) |
| Peak Up | 21 | 14 | 32 | 1 | 2 | 45 (−1) | 39 (−0) |
| Matched Up | 22 | 13 | 32 | 0 | 1 | 45 (−1) | 38 (−0) |

## Does training move the signal?

This exploratory replay holds the prompts and selected sites fixed. Both checkpoints learned the same actions. One saw a single correction phrase and the other saw eight. Effects are signed differences in logits. The last column requires correct decisions with report numbers on all answers to each of 48 further pairs.

| Training | Wording | Leading block | Other block | Quiet block | Peak head | Complete pairs |
|---|---|---:|---:|---:|---:|---:|
| Single | familiar | +2.787 | +1.887 | +0.066 | +0.400 | 21 |
| Varied | familiar | +2.467 | +1.730 | +0.038 | +0.366 | 25 |
| Single, seed 2 | familiar | +2.018 | +1.385 | +0.071 | +0.295 | 20 |
| Varied, seed 2 | familiar | +1.447 | +1.066 | +0.012 | +0.197 | 22 |
| Single | variant | +3.326 | +2.348 | +0.136 | +0.210 | 13 |
| Varied | variant | +2.534 | +2.040 | +0.147 | +0.215 | 30 |
| Single, seed 2 | variant | +2.481 | +1.839 | +0.089 | +0.166 | 10 |
| Varied, seed 2 | variant | +1.513 | +1.268 | +0.025 | +0.129 | 24 |

## Rotation verification

The initial GPU run stopped at the orthogonality check. The container enables reduced-precision TF32 for float32 matrix products. The revised calculation checks orthogonality in double precision. An independent CPU check used the student's real layer-7 weights and synthetic attention patterns. Its maximum relative output error across three orientations was 1.5e-08. This tests the algebra. We report effects on real prompts separately when the complete BF16 comparison finishes.

## Can a rotation concentrate the signal?

We learn one axis from how the leading head changes when the corrected value crosses the comparison point. We rotate the corresponding value projection and all four output projections sharing it. In exact arithmetic, the two rotations cancel. A linear decision rule has an equivalent rule in the new basis. This tests how much useful variation fits in one coordinate.

Shares measure the fraction of squared interaction signal in that coordinate. Background uses ordinary activations. The strongest original coordinate and the aligned axis are selected on the discovery families. The random axis uses a fixed seed. Rotation changes and one-column removal changes count different top tokens across all 144 prompts, first against the original and then against the rotated model. A nonzero rotation count signals a precision confound. Pair counts require both correct initial tokens out of 24 changing decisions.

| Basis | Discovery share | Replication share | Background share | Rotation changes | Removal changes | Pairs before removal | Pairs after |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 10.59% | 8.73% | 0.61% | 0 | 2 | 10 | 9 |
| Random | 0.03% | 0.14% | 0.59% | 0 | 1 | 10 | 10 |
| Aligned | 87.05% | 80.53% | 3.60% | 0 | 7 | 10 | 9 |

## Does the signal depend on context at this site?

This exploratory follow-up holds the receiving prompt fixed. We add the activation change from a different comparison context at the same site. If a plain digit signal works equally well, the later network may do the context-dependent processing. A difference suggests the signal already depends on context. An artificial combination can be unfamiliar to the model. This reuses the 24 replication families.

| Site | Original change | Imported change | Difference | 95% interval |
|---|---:|---:|---:|---:|
| 0.mlp | +4.719 | +4.724 | -0.005 | -0.026 to +0.013 |
| 7.attn | +2.607 | +0.348 | +2.259 | +1.491 to +3.104 |

[Compare with removing whole layers](reports/inquiry.md) · [Check unaided reasoning and tool use](reports/cognition.md)
