| setting | n | Task succ. | Hard sat. (acted) | Soft util. | Clarify | Abstain | Recall@k | LLM calls |
|---|---|---|---|---|---|---|---|---|
| candidates_Qwen3-14B_k10_B2 | 600 | 0.850 | 0.835 | 0.792 | 0.117 | 0.157 | 0.966 | 1.833 |

**Task success by bucket**

| setting | memory_conflict | no_slot | plain_feasible | request_override | superseded |
|---|---|---|---|---|---|
| candidates_Qwen3-14B_k10_B2 | 0.733 | 0.889 | 0.896 | 0.792 | 0.833 |

**Task success by # constraints**

| setting | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| candidates_Qwen3-14B_k10_B2 | 0.737 | 0.882 | 0.862 | 0.869 | 0.854 | 0.667 |
