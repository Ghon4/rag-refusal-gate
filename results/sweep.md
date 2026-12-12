# Sweep, run of 2026-12-12T16:04:41

Model gemini-3.5-flash-lite, embeddings gemini-embedding-001, k 5, 295 chunks.

- **Selection set**: 53 questions from the app's golden set (32 answerable, 21 unanswerable). Every cutoff is chosen here.
- **Held-out set**: 40 questions written for this experiment (10 answerable, 30 unanswerable). Scored once, at the chosen cutoff.

## The model on its own, with no cutoff

| set | group | questions | the model refused |
| --- | --- | --- | --- |
| selection | answerable | 32 | 0 |
| selection | unanswerable | 21 | 21 |
| held-out | answerable | 10 | 0 |
| held-out | unanswerable | 30 | 30 |

## Cutoff sweep on the selection set, top-1 distance

| cutoff | answerable refused | unanswerable stopped |
| --- | --- | --- |
| 0.20 | 18 (56%) | 21 (100%) |
| 0.22 | 8 (25%) | 21 (100%) |
| 0.24 | 5 (16%) | 21 (100%) |
| 0.26 | 3 (9%) | 21 (100%) |
| 0.28 | 0 (0%) | 21 (100%) |
| 0.30 | 0 (0%) | 19 (90%) |
| 0.32 | 0 (0%) | 15 (71%) |
| 0.34 | 0 (0%) | 12 (57%) |
| 0.36 | 0 (0%) | 9 (43%) |
| 0.38 | 0 (0%) | 9 (43%) |
| 0.40 | 0 (0%) | 8 (38%) |
| 0.42 | 0 (0%) | 8 (38%) |
| 0.44 | 0 (0%) | 7 (33%) |
| 0.46 | 0 (0%) | 6 (29%) |
| 0.48 | 0 (0%) | 4 (19%) |
| 0.50 | 0 (0%) | 3 (14%) |
| 0.52 | 0 (0%) | 1 (5%) |
| 0.54 | 0 (0%) | 0 (0%) |
| 0.56 | 0 (0%) | 0 (0%) |
| 0.58 | 0 (0%) | 0 (0%) |
| 0.60 | 0 (0%) | 0 (0%) | **<- the app's cutoff**
| 0.62 | 0 (0%) | 0 (0%) |
| 0.64 | 0 (0%) | 0 (0%) |
| 0.66 | 0 (0%) | 0 (0%) |
| 0.68 | 0 (0%) | 0 (0%) |
| 0.70 | 0 (0%) | 0 (0%) |
| 0.72 | 0 (0%) | 0 (0%) |
| 0.74 | 0 (0%) | 0 (0%) |
| 0.76 | 0 (0%) | 0 (0%) |
| 0.78 | 0 (0%) | 0 (0%) |
| 0.80 | 0 (0%) | 0 (0%) |
| 0.82 | 0 (0%) | 0 (0%) |
| 0.84 | 0 (0%) | 0 (0%) |
| 0.86 | 0 (0%) | 0 (0%) |
| 0.88 | 0 (0%) | 0 (0%) |
| 0.90 | 0 (0%) | 0 (0%) |

## Best cutoff per signal, chosen on the selection set

- **top-1 distance**
  - refusing nothing answerable: cutoff 0.28: refuses 0 (0%) of the answerable questions, stops 21 (100%) of the unanswerable ones
  - best trade-off: cutoff 0.28: refuses 0 (0%) of the answerable questions, stops 21 (100%) of the unanswerable ones
- **word overlap with the closest chunk**
  - refusing nothing answerable: cutoff 0.0: refuses 0 (0%) of the answerable questions, stops 0 (0%) of the unanswerable ones
  - best trade-off: cutoff 0.29: refuses 3 (9%) of the answerable questions, stops 18 (86%) of the unanswerable ones
- **margin between the top chunk and the top three**
  - refusing nothing answerable: cutoff 0.0: refuses 0 (0%) of the answerable questions, stops 0 (0%) of the unanswerable ones
  - best trade-off: cutoff 0.01: refuses 9 (28%) of the answerable questions, stops 18 (86%) of the unanswerable ones

## Held-out check

Each cutoff below was picked without seeing these 40 questions.

| choice | cutoff | answerable refused | unanswerable stopped | model calls avoided |
| --- | --- | --- | --- | --- |
| today's cutoff | 0.6 | 0 of 10 | 0 of 30 | 0 of 30 |
| top-1 distance, safest and best trade-off | 0.28 | 0 of 10 | 27 of 30 | 27 of 30 |
| word overlap with the closest chunk, safest | 0.0 | 0 of 10 | 0 of 30 | 0 of 30 |
| word overlap with the closest chunk, best trade-off | 0.29 | 0 of 10 | 9 of 30 | 9 of 30 |
| margin between the top chunk and the top three, safest | 0.0 | 0 of 10 | 0 of 30 | 0 of 30 |
| margin between the top chunk and the top three, best trade-off | 0.01 | 5 of 10 | 25 of 30 | 25 of 30 |
