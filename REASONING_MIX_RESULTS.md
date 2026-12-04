# R3 interface mix

Run on Apple M5 Pro, MLX 0.32.5, 2026-12-04. See the
[fixed plan](REASONING_MIX_PLAN.md) and [reproduction steps](REASONING_MIX_REPRO.md).

## Data and checkpoints

The pinned [LeetCodeDataset train file](https://huggingface.co/datasets/newfacade/LeetCodeDataset/blob/215604aeed660029df7de2fea5a4d7b6ed476a08/LeetCodeDataset-train.jsonl)
contained 2,641 rows. The filter found 944 with the right solution shape,
short reasoning from the same response, and enough literal cases. It
excluded 44 against the pinned LiveCodeBench increment by ID, slug, method,
or text match. Of the 252 candidates selected for local execution, 249
passed their sampled original assertions and three timed out. Of those that
passed, 233 fit the pinned MiniCPM template and token limits. The 40 training
and eight validation function examples passed 764 sampled cases. The judge
accepted a known positive and rejected the same program with an intentionally
wrong expected result. Execution verifies the code on selected inputs;
the explanation excerpts have no independent correctness label.

Both T=2 checkpoints use 393,216 trainable parameters at the loop exit.
The mixed arm replaced the even-numbered updates of the 80-step R2
standard-input schedule. The other 40 rows and their positions were identical.
Function rows had a median of 80 reasoning tokens versus 79.5 for the retained
standard-input rows. Their median prompt and final code lengths were longer
(408 versus 337.5 and 172 versus 141 tokens, respectively).

The mixed checkpoint trained for 80 steps. The 24-example mixed validation
set went from 1.777 to 1.392 reasoning NLL and from 0.299 to 0.305 code NLL.
The run took 146.9 seconds including load and validation, with 13.74 GiB
peak MLX memory. Its saved preview logits reproduced exactly on reload;
split-prefill and full-prefill chose the same greedy token on the check
prompt, with a 0.5 maximum absolute logit difference between the shapes.

## Fresh LiveCodeBench screen

The screen used six function and six standard-input problems, with one Easy
and five Medium in each group. The original 24-case confirmation was excluded
from this screen along with all 48 previously screened problems. Regenerating
the new manifest, prompts, and test file yielded identical bytes. Both arms
generated with native thinking, one greedy run per prompt, in alternating
order, and were judged by the same official test runner. Timings include
prompt prefill and exclude judging.

| T=2 training data | Interface | Solved by 768 tokens | Solved within 6 s | Closed thinking | Median tokens | Median seconds |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Standard input only | Function | 1/6 | 1/6 | 1/6 | 768 | 14.15 |
| 40 function + 40 standard input | Function | 1/6 | 1/6 | 6/6 | 312 | 6.76 |
| Standard input only | Standard input | 3/6 | 1/6 | 3/6 | 644.5 | 13.71 |
| 40 function + 40 standard input | Standard input | 2/6 | 1/6 | 5/6 | 411 | 10.52 |
| Standard input only | All | 4/12 | 2/12 | 4/12 | 768 | 13.71 |
| 40 function + 40 standard input | All | 3/12 | 2/12 | 11/12 | 349.5 | 8.56 |

Both arms solved the same one function problem and the same two tasks by six
seconds. All six mixed function outputs parsed as Python and defined the
requested method in `class Solution`. The five remaining function outputs
failed with three wrong answers and two runtime errors. The control had no
extractable answer on those five. This separates emitting a complete answer
from solving the problem within the tested cap.

## Decision

The mixed arm failed the predeclared domain gate: function accuracy did not
increase and overall accuracy fell by one. The matched mixed T=1, stock
arms, paid continuation, and locked confirmation remained unrun. Vast cost
was USD 0.00. Keep the mixed checkpoint as a research artifact.

The change also altered task and explanation sources, and only six
function questions were screened. The next discriminating experiment should
test code correctness after a complete answer: use a disjoint function
training pool to form same-problem pairs of passing and failing programs
from the mixed checkpoint and compare an outcome-based update against the
same-sized supervised continuation. Keep the original confirmation sealed.

## Run identity

- Function source SHA-256: `ef7d64d34b092859607c1010bdd23540860a8cfff2ed7aeb0fe82e0ad524919b`
- Mixed corpus SHA-256: `fac3cbc6b028c16a591e9e9f41369039a0e7df213d0fbda9fd630a09dba5c514`
- Screen SHA-256: `33ee95eb63db0716d8af52a01ff2058ae3902341ba0465ea2bb90f42ab7828be`
- R2 control weights SHA-256: `ff2ca5c8d942950a63252cf7a5f1c28e49399150abd1d138ea1b067fb2a71baa`
- R3 mixed weights SHA-256: `fc78568d9c887ed12e51c61ccc10835ebdc623bbf6c5d09c5067a94286a38d34`
- Local receipts: `.planning/loopedminicpm/skill-depth/interface-mix/` at the workspace root.
