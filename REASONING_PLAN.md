# MiniCPM reasoning first: R1

**Mechanism.** Put a trainable rank-16 attention output residual on each of blocks
10–13. At depth two the residual is active only on the repeat. At depth one it is
active on the sole execution. Each arm has one application per layer and identical
zero-output initialization, data order, optimizer, and loss. Keep the 4-bit base,
the existing v0.2 mixer, and the language head fixed. The predicted effect is
that task supervision makes the repeated computation more useful than adapting a
single pass. Lower training loss alone cannot establish this.

**Data.** Use Open R1 CodeForces-CoTs `solutions_py_decontaminated`
revision `39ac85c150806230473c70ad72c31f6232fe3f41`. Keep pre-2024 standard
fixed-output tasks, a concise algorithm excerpt from the same generation, and
Python code verified on sampled public and private inputs in a networkless
container. A passing sample is evidence about the code, not a proof of the
explanation. De-duplicate contest aliases and normalized questions; keep source
shards and prepared rows outside release files. Cap the first pilot at 160
distinct training problems plus 16 for validation. Do not exceed 6,000 distinct
problems across expanded runs.

**Test.** Before training, freeze two disjoint, previously unused LiveCodeBench v6
cohorts from the 175-row increment: 12 screen and 24 confirm, each half Easy and
half Medium, balanced across Jan–Mar 2025. Exclude the 36 prior LoopCD and Direct
questions. Compare trained depth one and two with a 768-token cap, greedy native
thinking, the same model template and official judge. Also generate untrained
depth one and two at the same cap if the paired screen reaches its lead. Report
correctness after at most 6 seconds, unclosed thinking, tokens, and wall time
separately. No draft or LoopCD during this comparison. Preserve confirmation
until a candidate reaches the screen threshold.

**Promotion.** Advance if depth two leads trained depth one by at least 2/12 on
screen, including at least one net Medium gain, and matches or exceeds both
untrained baselines. Confirm at least +4/24 over trained depth one, a positive
Medium delta, and no drop versus either untrained baseline on the same cohort.
The time result is separate because the next stage targets brevity. If the
confirmation passes, measure actual paid throughput on a compatible Vast GPU
and extend the successful arm only within the cumulative $0.20 cap including
disk and traffic. Resume only with the same declared training identity.

**Direct branch.** After a successful thinking checkpoint is frozen, alternate
verified Direct code cross-entropy and preservation of that checkpoint's
thinking outputs and termination token. Grade Direct, thinking, and six-second
accuracy separately before draft training or release. A loss improvement by
itself authorizes neither paid training nor a release.
