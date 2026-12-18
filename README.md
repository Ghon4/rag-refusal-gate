# rag-refusal-gate

Does a retrieval distance cutoff separate the questions a document set can answer from the questions it cannot?

On 93 questions over the same eight documentation files, a top-1 cosine cutoff of 0.28 refused none of the 42 answerable questions and would have stopped 27 of the 30 held-out unanswerable ones before any model call. The cutoff my app actually uses, 0.6, stops none of them.

## The question

A document chat refuses in two places: a cosine distance cutoff that drops far chunks before any model call, and the model itself, which is told to reply with a fixed refusal when the excerpts do not cover the question. This repository measures whether the first one can do the job the second one is doing.

## Why I asked

My document chat answers only from eight markdown files, cites the chunks it used, and refuses when they do not cover the question. The cutoff is `MAX_DISTANCE = 0.6`. On 6 Dec the eval showed it never fires on this corpus: every refusal came from the model, which means a check meant to save a model call on unanswerable questions was doing nothing at all.

So: can a cutoff do that job, and what would it cost in questions the documents can answer?

## How it is measured

- **Corpus.** The same eight public documentation pages the app ingests (FastAPI, Pydantic, pytest, uv), 295 chunks, cut by the app's own chunker (`chunking.py`, copied unchanged).
- **Questions.** 93, each labelled answerable or unanswerable. 53 come from the app's eval golden set and are the **selection set**: every cutoff is chosen there. The other 40 were written for this experiment (10 answerable, 30 about features the corpus does not cover) and are **held out**: they are scored once, at the chosen cutoff, and never used to choose it.
- **Per question.** Embed it, retrieve the way the app retrieves (the whole question, plus one search per part of a compound question), then send the app's own prompt with every retrieved chunk, cutoff off. One embeddings call and one chat call.
- **Recorded.** Top-1 distance, the mean of the top three, the margin between them, the share of the question's content words that appear in the closest chunk, how many chunks the app's cutoff would have kept, the answer, and whether that answer was the refusal sentence.
- **Then.** Sweep a cutoff for each signal on the selection set and count, at each one, how many answerable questions it refuses and how many unanswerable ones it stops before the model. Take the safest cutoff and the best trade-off, and score both once on the held-out set.

## Results

From `results/run-2026-12-12-1604.json`: 93 questions, 295 chunks, `gemini-3.5-flash-lite` and `gemini-embedding-001`, run on 12 Dec 2026.

The gate is measured, not live. Every question goes to the model anyway so the run can see what the model would have done, so "model calls avoided" below is what a cutoff would have saved, not calls this run saved.

![Top-1 distance for the two groups](results/overlap.png)

The two groups separate cleanly on the selection set: the farthest answerable question sits at 0.279 and the closest unanswerable one at 0.293. The held-out set overlaps a little: three unanswerable questions land at 0.240 to 0.244, inside the range the answerable ones occupy.

![What each cutoff costs and what it catches](results/sweep.png)

### The model on its own

| group | questions | the model refused |
| --- | --- | --- |
| answerable | 42 | 0 |
| unanswerable | 51 | 51 |

### The cutoff sweep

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
| 0.60 | 0 (0%) | 0 (0%) |
| 0.62 | 0 (0%) | 0 (0%) |
| 0.64 | 0 (0%) | 0 (0%) |
| 0.66 | 0 (0%) | 0 (0%) |
| 0.68 | 0 (0%) | 0 (0%) |
| 0.70 | 0 (0%) | 0 (0%) |

The app's cutoff is the 0.60 row. The whole table from 0.20 to 0.90 is in `results/sweep.md`.

### The best cutoff

Top-1 distance at 0.28 is both the safest cutoff and the best trade-off on the selection set: it refuses 0 of the 32 answerable questions and stops all 21 unanswerable ones. The other two signals do worse. Word overlap needs 0.29 to stop 18 of the 21 unanswerable questions, and that costs 3 of the 32 answerable ones. The margin between the top chunk and the top three needs 0.01 to stop the same 18, and costs 9 of the 32. Neither is worth it next to distance.

So the cutoff goes in at 0.28, and what it costs is nothing on the questions it was chosen from.

### The held-out check

Chosen on the 53 selection questions and scored once on the 40 they never saw:

| choice | cutoff | answerable refused | unanswerable stopped | model calls avoided |
| --- | --- | --- | --- | --- |
| today's cutoff | 0.60 | 0 of 10 | 0 of 30 | 0 of 30 |
| top-1 distance | 0.28 | 0 of 10 | 27 of 30 | 27 of 30 |
| word overlap | 0.29 | 0 of 10 | 9 of 30 | 9 of 30 |
| margin | 0.01 | 5 of 10 | 25 of 30 | 25 of 30 |

At 0.28 the held-out set holds up: no answerable question refused, 27 of 30 unanswerable ones stopped, and the three that get through are the three that sit inside the answerable range.

![The held-out check](results/heldout.png)

## What failed

- **The model is already better than the gate at the job the gate was supposed to do.** It refused all 51 unanswerable questions and answered all 42 answerable ones, with no cutoff at all. So a cutoff here saves calls; it does not improve answers, and a pipeline without the model's refusal would be a different experiment.
- **Three unanswerable questions are inside the answerable range.** "How do I install a package into the current environment with uv pip?", "How do I accept a form field instead of a JSON body in FastAPI?" and "How do I publish my package to PyPI with uv?" sit at 0.240 to 0.244, closer than the farthest answerable question (0.269). They are near misses of the corpus, not off-topic questions, and no cutoff that catches them leaves the answerable questions alone.
- **0.28 sits in a 0.014 gap.** The gap between 0.279 and 0.293 is what makes the cutoff look clean, and it is fitted to 53 questions. A corpus with one more document could close it.
- **Word overlap and the margin do not separate the two groups.** Overlap catches unanswerable questions only by refusing answerable ones, and the margin between the top chunk and the top three is under 0.03 for most questions, so it needs a cutoff so tight it refuses a quarter of the answerable set.
- **The sample is small.** Eight documents, one model, one embedding model, 93 questions, 10 of them held-out answerable. This says how my pipeline behaves, not how RAG behaves in general.

## What I would try next

A second, cheap check on the question and the closest chunk together: send only the top chunk with a one-line "does this excerpt answer the question" prompt and compare its refusal rate with the distance rule, measured the same way, on the same 93 questions. If a single small call on one chunk separates the groups better than a distance does, that is the gate worth having.

## Run it yourself

Windows, from the repository root, with [uv](https://docs.astral.sh/uv/):

```powershell
python -m uv sync
Copy-Item .env.example .env      # then put your Gemini API key in it
python -m uv run python make_chunks.py
python -m uv run python probe.py --limit 3
python -m uv run python probe.py
python -m uv run python analyze.py
```

On macOS or Linux the commands are the same with `cp` and `uv` without `python -m`.

- The first `uv sync` may download Python 3.12 and matplotlib. That is expected and happens once.
- `make_chunks.py` embeds the corpus once and writes `data/chunks.json`. That file is committed, so this step is only needed if the corpus changes.
- `probe.py` runs the questions and appends each result to `results/partial.jsonl`. A rate limit or a closed laptop loses nothing: run it again and it carries on. `--split a` and `--split b` run every other question, which keeps a single day inside the free tier. `--limit 3` is a smoke test of the plumbing; it takes only selection questions, so the figures need the full run.
- When every question has a result, `probe.py` writes `results/run-<date>.json`.
- `analyze.py` reads the newest run and writes `results/sweep.md`, `results/overlap.png`, `results/sweep.png` and `results/heldout.png`. No API calls.

## Tests

```powershell
python -m uv run --with pytest pytest -q
```

`tests/test_published_numbers.py` recomputes every figure the write-up reports from `results/run-2026-12-12-1604.json`: the 93 questions and their 53/40 split, the 295 chunks the chunker cuts from the corpus, and what the two cutoffs do to the answerable and unanswerable questions. If a change to the chunker, the questions or the analysis moves one of those numbers, the test fails before the README can start disagreeing with the run. A new run means pinning its file here and updating the numbers in both places.

CI runs the same command on every push and pull request.

## What is copied from the app

`chunking.py` is the app's chunker unchanged, and `prompting.py` carries its `split_question` and `build_prompt`, both taken from [document-chat-rag](https://github.com/Ghon4/document-chat-rag) at commit `5457675` (the prompt lives in `src/python_ai/ask.py` there). I checked the copied chunker byte for byte and the prompt text line for line against that commit, so the chunks, the question splitting and the prompt are the ones the app really uses. If the app's prompt changes, they have to be copied again, or these numbers stop describing it.

## Notes and limits

- The corpus is eight public documentation pages, included here for the experiment. Each file keeps its own source and licence.
- Distances are cosine distances, the same measure behind the app's `<=>`, so a cutoff here means the same thing as a cutoff there.
- Free tier only: a full run is 93 embedding calls and 93 chat calls. The Gemini free tier limits requests per minute and per day, and a run that hits the daily limit stops cleanly and resumes the next morning.
- 93 questions is a small sample. Every number here is about this corpus and this model.
- The 40 new questions are deliberately balanced, 10 answerable and 30 unanswerable, because that is the split that measures a cutoff. Real traffic is not balanced, so these numbers are not an estimate of what the cutoff would do in production.
- Zero misses out of ten held-out answerable questions does not prove a cutoff is production-safe. Ten questions cannot tell a 0% false-refusal rate from a 10% one, and the held-out set is small enough that one unlucky question moves the result.
