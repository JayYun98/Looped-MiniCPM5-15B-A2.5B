# loopedminicpm — bounded release experiment

**Goal.** Train and package a two-pass target overlay for the final OpenBMB MiniCPM5-15B-A2.5B and continue the official DSpark draft against that overlay. Run the Apple Silicon MLX pilot locally. The [continuation plan](REASONING_SCALE_PLAN.md) sets a USD 0.20 limit for any eligible rental, including disk and transfers.

**Mechanism.** Keep all base weights frozen. Run decoder blocks 10–13 (zero-based) twice with shared weights and independent per-pass KV. A trainable channel gate and low-rank residual combine the two exits before the suffix. In a one-pass run the wrapper delegates to the native target. DSpark stays on original layer IDs `[1, 7, 13, 19, 25]`; the tap at 13 is the mixer output. The official draft's projector is the first and only continuation target in this pilot.

| Gate | Decision criterion before execution |
| --- | --- |
| E0, runtime | Native and wrapped T=1 logits match. T=2 allocates one KV state per execution and every offset tracks the committed prefix. A cached next-token run agrees with full-prefix greedy on the probe. |
| E1, target | Train finite nonzero updates, save/reload the mixer, and report assistant-only loss on disjoint data for T=1, the initial T=2, and trained T=2. Run the same held-out GSM8K requests with a common token cap. A tiny split establishes a pilot, not model quality or speed superiority. |
| E2, draft | Start with the exact official draft tensors, fit only its projector from frozen looped target distributions and the checked feature layout, and export an upstream-loadable draft. Compare official vs continued on the same disjoint requests. Speculative greedy must match target-only token IDs across the published smoke set; any discrepancy remains a failed gate. |
| E3, package | Collect source, exact dependency and input revisions, license/attribution, adapter, continued draft, checksums, run commands and measured limits. No full copy of the base in the upload folder. |

Training uses the seeded train split of GSM8K and sanitized MBPP. Omit examples that exceed the token bound. Draft calibration uses distinct rows from the train split. Validation uses distinct IDs from the official test splits. Keep data and weights outside source control and do not execute generated code during this pilot.
