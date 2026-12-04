# loopedminicpm DSpark draft

A continuation of [OpenBMB MiniCPM5-15B-A2.5B-DSpark](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-DSpark) at revision `085c6980b4773cfb99335368ea07603f66559505`. The exported BF16 `fc.weight` is trained on the released recurrent target. The remaining 61 checkpoint tensors and the upstream config are unchanged.

Use this subfolder together with its parent adapter and the pinned 4-bit MiniCPM5 MLX base. The five target taps remain `[1, 7, 13, 19, 25]` in original layer IDs. Tap 13 is captured after mixing the two passes. `target_contract.json` binds this checkpoint to the compatible target. The verified no-sampling CLI defaults to sequential verification. See the root card for experimental batched results and the runtime command.
