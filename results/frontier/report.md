# Frontier agent run (gpt-6.1-sol, 479 main-test items)

Score 0.968 [0.943, 0.986]; strict score 0.928; unsupported-claim rate 0.000.
Ends: {'answered': 431, 'abstained': 44, 'step_limit': 4}. Tokens in 2,117,945, out 63,924; cost $4.88; solved 466; $0.0105 per solved item.

| Type | success_recovered | 95% CI |
|---|---|---|
| T2 | 1.000 | [1.000, 1.000] |
| T2 para | 0.985 | [0.948, 1.000] |
| T3 | 0.991 | [0.981, 1.000] |
| T4 | 0.944 | [0.857, 1.000] |
| T5 | 0.938 | [0.880, 0.982] |
| T5A | 0.891 | [0.796, 0.977] |

Marks (97.5% bounds): T2 success lower 1.00 A, unsupported upper 0.00 Y; T3 success lower 0.98 A, unsupported upper 0.00 Y; T4 success lower 0.83 A, unsupported upper 0.00 Y; T5 success lower 0.87 A, unsupported upper 0.00 Y. Reliable: True.

Closed-book: the frontier fails 99 of 479 items (36 items differ between probe files; the latest counts). Frontier score on them: 0.950.

## X: model score / frontier score (paired ratio, 95% CI)

| Model | X, all items | X, closed-book fail |
|---|---|---|
| Falcon-H1-0.5B | 0.803 [0.753, 0.851] | 0.790 [0.673, 0.969] |
| Falcon-H1-1.5B | 0.856 [0.812, 0.899] | 0.841 [0.711, 0.984] |
| Falcon-H1-3B | 0.903 [0.857, 0.947] | 0.928 [0.758, 1.068] |
| Falcon-H1-7B | 0.930 [0.878, 0.971] | 0.960 [0.797, 1.107] |
| gemma-3-270m-it | 0.661 [0.570, 0.745] | 0.714 [0.598, 0.838] |
| gemma-3-1b-it | 0.756 [0.711, 0.798] | 0.777 [0.663, 0.942] |
| gemma-3-4b-it | 0.827 [0.758, 0.898] | 0.866 [0.763, 1.015] |
| MobileLLM-R1-140M | 0.632 [0.558, 0.697] | 0.492 [0.279, 0.636] |
| MobileLLM-R1-360M | 0.707 [0.652, 0.758] | 0.613 [0.411, 0.798] |
| MobileLLM-R1-950M | 0.760 [0.712, 0.808] | 0.700 [0.600, 0.880] |
| Qwen2.5-0.5B | 0.768 [0.724, 0.813] | 0.756 [0.664, 0.907] |
| Qwen2.5-1.5B | 0.811 [0.765, 0.856] | 0.831 [0.702, 0.990] |
| Qwen2.5-3B | 0.888 [0.841, 0.932] | 0.937 [0.807, 1.104] |
| Qwen2.5-7B | 0.860 [0.807, 0.904] | 0.906 [0.804, 1.037] |
| SmolLM2-135M | 0.638 [0.562, 0.704] | 0.579 [0.372, 0.746] |
| SmolLM2-360M | 0.741 [0.681, 0.791] | 0.672 [0.531, 0.808] |
| SmolLM2-1.7B | 0.777 [0.722, 0.828] | 0.735 [0.616, 0.878] |

## Search on T2 (seed mean): gold found by any search / first search; first query verbatim; searches per item

| Model | T2 any | T2 first | T2 verbatim | T2 para any | T2 para first | T2 para verbatim | T2 para searches |
|---|---|---|---|---|---|---|---|
| gpt-6.1-sol | 1.00 | 0.99 | 0.00 | 0.97 | 0.84 | 0.00 | 1.16 |
| Falcon-H1-0.5B | 0.96 | 0.96 | 0.90 | 0.28 | 0.28 | 0.85 | 1.06 |
| Falcon-H1-1.5B | 0.95 | 0.95 | 0.92 | 0.27 | 0.27 | 0.87 | 1.01 |
| Falcon-H1-3B | 0.95 | 0.95 | 0.93 | 0.28 | 0.28 | 0.90 | 1.00 |
| Falcon-H1-7B | 0.96 | 0.96 | 0.85 | 0.28 | 0.27 | 0.79 | 1.03 |
| gemma-3-270m-it | 0.94 | 0.94 | 0.90 | 0.28 | 0.28 | 0.88 | 1.12 |
| gemma-3-1b-it | 0.95 | 0.95 | 0.92 | 0.28 | 0.28 | 0.89 | 1.06 |
| gemma-3-4b-it | 0.96 | 0.96 | 0.87 | 0.28 | 0.28 | 0.79 | 1.03 |
| MobileLLM-R1-140M | 0.95 | 0.95 | 0.89 | 0.27 | 0.27 | 0.87 | 1.23 |
| MobileLLM-R1-360M | 0.96 | 0.96 | 0.86 | 0.27 | 0.27 | 0.83 | 1.22 |
| MobileLLM-R1-950M | 0.95 | 0.95 | 0.89 | 0.28 | 0.28 | 0.87 | 1.15 |
| Qwen2.5-0.5B | 0.96 | 0.96 | 0.84 | 0.28 | 0.28 | 0.81 | 1.00 |
| Qwen2.5-1.5B | 0.95 | 0.95 | 0.85 | 0.28 | 0.28 | 0.78 | 1.20 |
| Qwen2.5-3B | 0.96 | 0.96 | 0.84 | 0.28 | 0.27 | 0.76 | 1.04 |
| Qwen2.5-7B | 0.96 | 0.96 | 0.85 | 0.28 | 0.28 | 0.79 | 1.03 |
| SmolLM2-135M | 0.95 | 0.95 | 0.90 | 0.28 | 0.28 | 0.88 | 1.22 |
| SmolLM2-360M | 0.95 | 0.95 | 0.92 | 0.28 | 0.28 | 0.86 | 1.14 |
| SmolLM2-1.7B | 0.96 | 0.96 | 0.85 | 0.28 | 0.28 | 0.79 | 1.22 |

## H4: cost per solved item (frontier $0.0105)

| Model | Knee? | 10% | 50% | 100% | Break-even |
|---|---|---|---|---|---|
| Falcon-H1-0.5B |  | $0.0627 dearer | $0.0125 dearer | $0.0063 cheaper | 60% |
| Falcon-H1-1.5B | yes | $0.0514 dearer | $0.0103 cheaper | $0.0051 cheaper | 49% |
| Falcon-H1-3B | yes | $0.0651 dearer | $0.0130 dearer | $0.0065 cheaper | 62% |
| Falcon-H1-7B |  | $0.0806 dearer | $0.0161 dearer | $0.0081 cheaper | 77% |
| gemma-3-270m-it |  | $0.0239 dearer | $0.0048 cheaper | $0.0024 cheaper | 23% |
| gemma-3-1b-it |  | $0.0260 dearer | $0.0052 cheaper | $0.0026 cheaper | 25% |
| gemma-3-4b-it | yes | $0.0329 dearer | $0.0066 cheaper | $0.0033 cheaper | 31% |
| MobileLLM-R1-140M |  | $0.0159 dearer | $0.0032 cheaper | $0.0016 cheaper | 15% |
| MobileLLM-R1-360M |  | $0.0137 dearer | $0.0027 cheaper | $0.0014 cheaper | 13% |
| MobileLLM-R1-950M | yes | $0.0169 dearer | $0.0034 cheaper | $0.0017 cheaper | 16% |
| Qwen2.5-0.5B |  | $0.0166 dearer | $0.0033 cheaper | $0.0017 cheaper | 16% |
| Qwen2.5-1.5B |  | $0.0196 dearer | $0.0039 cheaper | $0.0020 cheaper | 19% |
| Qwen2.5-3B | yes | $0.0225 dearer | $0.0045 cheaper | $0.0023 cheaper | 22% |
| Qwen2.5-7B |  | $0.0185 dearer | $0.0037 cheaper | $0.0019 cheaper | 18% |
| SmolLM2-135M |  | $0.0307 dearer | $0.0061 cheaper | $0.0031 cheaper | 29% |
| SmolLM2-360M | yes | $0.0252 dearer | $0.0050 cheaper | $0.0025 cheaper | 24% |
| SmolLM2-1.7B |  | $0.0186 dearer | $0.0037 cheaper | $0.0019 cheaper | 18% |
