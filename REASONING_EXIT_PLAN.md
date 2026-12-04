# R2: supervised correction at the repeat exit

R1's frozen mixer applied about 5% blend and capped the correction at 5% of
the first-pass RMS. In the first 80 updates, the median gradient norm was
0.089 for T=2 and 3.153 for matched T=1. Their held-out reasoning NLL fell by
0.097 and 0.698, respectively. These measurements support testing a different
location for the correction. They do not establish a change in solvability.

If R1 misses the screen, keep its fixed same-step one-pass control. Try one T=2 residual
at the block 13 exit, after the frozen mixer. It projects the difference
between the repeated and first pass to the residual stream. A rank-96
projection uses the same 393,216 trainable parameters as the four rank-16
projections of R1. Its zero output preserves the original loop. It bypasses
the fixed RMS cap; the original mixed signal is still present.

Train 80 steps from the unchanged v0.2 loop, with the same example prefix,
seed, optimizer, and token loss as R1. Screen this alternative only if its
16-example reasoning NLL falls by at least 0.25 and code NLL does not worsen.
Compare the new T=2 with the previously fixed T=1 from the same step, and apply
the original accuracy gates. R1 and R2 use different adapter sites, so report
the comparison as a practical control. A result on the reused screen is
exploratory; the locked confirmation and stock baselines still gate any spend.
