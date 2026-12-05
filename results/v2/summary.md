| setting | n | Task succ. | Hard sat. (acted) | Soft util. | Clarify | Abstain | Recall@k | LLM calls |
|---|---|---|---|---|---|---|---|---|
| extract_only_Qwen3-14B_k10 | 600 | 0.262 | 0.293 | 0.809 | 0.200 | 0.105 | 0.966 | 2.000 |
| llm_only_Qwen3-14B_k10 | 600 | 0.193 | 0.217 | 0.596 | 0.045 | 0.225 | 0.966 | 1.000 |
| oracle_constraints_Qwen3-14B_k10_B2 | 600 | 0.768 | 1.000 | 0.721 | 0.150 | 0.382 | 0.966 | 1.507 |
| proposed_Qwen3-14B_k10_B2 | 600 | 0.695 | 0.872 | 0.695 | 0.117 | 0.375 | 0.966 | 2.557 |
| req_prompt_Qwen3-14B_k10 | 600 | 0.217 | 0.228 | 0.727 | 0.048 | 0.278 | 0.966 | 1.000 |

**Task success by bucket**

| setting | memory_conflict | no_slot | plain_feasible | request_override | superseded |
|---|---|---|---|---|---|
| extract_only_Qwen3-14B_k10 | 0.356 | 0.033 | 0.296 | 0.181 | 0.372 |
| llm_only_Qwen3-14B_k10 | 0.067 | 0.167 | 0.230 | 0.208 | 0.231 |
| oracle_constraints_Qwen3-14B_k10_B2 | 1.000 | 1.000 | 0.674 | 0.653 | 0.667 |
| proposed_Qwen3-14B_k10_B2 | 0.733 | 0.944 | 0.641 | 0.528 | 0.705 |
| req_prompt_Qwen3-14B_k10 | 0.111 | 0.311 | 0.237 | 0.139 | 0.231 |

**Task success by # constraints**

| setting | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| extract_only_Qwen3-14B_k10 | 0.211 | 0.275 | 0.254 | 0.288 | 0.236 | 0.370 |
| llm_only_Qwen3-14B_k10 | 0.105 | 0.157 | 0.210 | 0.203 | 0.212 | 0.037 |
| oracle_constraints_Qwen3-14B_k10_B2 | 0.895 | 0.784 | 0.819 | 0.752 | 0.736 | 0.741 |
| proposed_Qwen3-14B_k10_B2 | 0.737 | 0.725 | 0.739 | 0.673 | 0.679 | 0.630 |
| req_prompt_Qwen3-14B_k10 | 0.211 | 0.216 | 0.210 | 0.248 | 0.203 | 0.185 |
