# rag-refusal-gate

Does a retrieval distance cutoff separate the questions a document set can answer from the questions it cannot?

<!-- SLOT: headline. One sentence with the real numbers, written after the run. -->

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

<!-- SLOT: which run file, how many questions, model and embedding model, date. -->

![Top-1 distance for the two groups](results/overlap.png)

<!-- SLOT: two or three sentences on what the figure shows. -->

![What each cutoff costs and what it catches](results/sweep.png)

### The model on its own

| group | questions | the model refused |
| --- | --- | --- |
| answerable | <!-- SLOT --> | <!-- SLOT --> |
| unanswerable | <!-- SLOT --> | <!-- SLOT --> |

### The cutoff sweep

<!-- SLOT: paste the table from results/sweep.md. -->

### The best cutoff

<!-- SLOT: the safest cutoff (refuses nothing answerable), the best trade-off, and what each one costs and catches on the selection set. -->

### The held-out check

<!-- SLOT: which cutoffs were chosen, then what each one did to the 40 questions it never saw, next to what the app's 0.6 does to the same 40. -->

![The held-out check](results/heldout.png)

## What failed

<!-- SLOT: the unanswerable questions the model answered anyway, the signals that did not separate the two groups, and the honest limit of the sample: eight documents, one model, one embedding model, so this says how my pipeline behaves, not how RAG behaves in general. -->

## What I would try next

<!-- SLOT: a second, cheap check on the question and the closest chunk together, or a confidence the model reports itself, measured the same way. -->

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

## What is copied from the app

`chunking.py` and `prompting.py` are copied unchanged from [document-chat-rag](https://github.com/Ghon4/document-chat-rag) at commit `5457675`, so the chunks, the question splitting and the prompt are the ones the app really uses. If the app's prompt changes, they have to be copied again, or these numbers stop describing it.

## Notes and limits

- The corpus is eight public documentation pages, included here for the experiment. Each file keeps its own source and licence.
- Distances are cosine distances, the same measure behind the app's `<=>`, so a cutoff here means the same thing as a cutoff there.
- Free tier only: a full run is 93 embedding calls and 93 chat calls. The Gemini free tier limits requests per minute and per day, and a run that hits the daily limit stops cleanly and resumes the next morning.
- 93 questions is a small sample. Every number here is about this corpus and this model.
- The 40 new questions are deliberately balanced, 10 answerable and 30 unanswerable, because that is the split that measures a cutoff. Real traffic is not balanced, so these numbers are not an estimate of what the cutoff would do in production.
- Zero misses out of ten held-out answerable questions does not prove a cutoff is production-safe. Ten questions cannot tell a 0% false-refusal rate from a 10% one, and the held-out set is small enough that one unlucky question moves the result.
