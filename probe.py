"""Ask every question with the distance gate switched off, and record what happened.

The app drops every chunk further away than its cutoff and refuses before it
calls the model, so a question the documents do not cover costs nothing. This
probe keeps every retrieved chunk, sends the same prompt the app sends, and
records both halves of the decision: what the cutoff would have done, and what
the model does on its own.

Each question costs one embeddings call and one chat call. Every result is
appended to results/partial.jsonl as it arrives, so a rate limit or a closed
laptop costs nothing: run the same command again and it carries on.
"""

import argparse
import hashlib
import json
import math
import re
import time
from pathlib import Path

import api
from prompting import PART_K, REFUSAL, Hit, build_prompt, split_question

# The app's cutoff and k, from src/python_ai/ask.py and src/python_ai/search.py.
# The cutoff is only recorded here; this probe drops nothing.
APP_MAX_DISTANCE = 0.6
APP_K = 5

DEFAULT_PAUSE = 4.0
PARTIAL = Path("results/partial.jsonl")

# The app's list, so an answer built from words the excerpts never mention shows
# up here the same way it shows up in the app's eval.
STOPWORDS = frozenset(
    "a an and are as at be been by can do does for from has have how i if in is it its "
    "not of on or so that the then this to was were what when which who will with you your".split()
)
_WORD = re.compile(r"[a-z0-9_]+")


def content_words(text):
    return set(_WORD.findall(text.lower())) - STOPWORDS


def overlap(answer, chunks):
    """The share of the answer's content words that appear in the chunks."""
    answer_words = content_words(answer)
    if not answer_words:
        return 0.0
    chunk_words = set()
    for chunk in chunks:
        chunk_words |= content_words(chunk)
    return len(answer_words & chunk_words) / len(answer_words)


def cosine_distance(a, b):
    """The measure behind pgvector's <=> in the app: one minus the cosine."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if not norm_a or not norm_b:
        return 1.0
    return 1.0 - dot / (norm_a * norm_b)


def search(chunks, vector, k):
    scored = [
        Hit(
            chunk["source"],
            chunk["chunk_index"],
            chunk["content"],
            cosine_distance(vector, chunk["embedding"]),
        )
        for chunk in chunks
    ]
    scored.sort(key=lambda hit: hit.distance)
    return scored[:k]


def retrieve(question, chunks, vectors_for, k):
    """The app's retrieval: the whole question, then one search per part of it."""
    parts = split_question(question)
    texts = [question] + (parts if len(parts) > 1 else [])
    vectors = vectors_for(texts)
    whole = search(chunks, vectors[0], k)
    if len(parts) < 2:
        return parts, whole

    best = {(hit.source, hit.chunk_index): hit for hit in whole}
    for number in range(len(parts)):
        for hit in search(chunks, vectors[number + 1], min(k, PART_K)):
            key = (hit.source, hit.chunk_index)
            if key not in best or hit.distance < best[key].distance:
                best[key] = hit
    return parts, sorted(best.values(), key=lambda hit: hit.distance)


def measure(question, meta, chunks, conf, k, max_distance):
    """One question: retrieve everything, then ask the model the app's question."""
    started = time.monotonic()
    cached = {}

    def vectors_for(texts):
        key = tuple(texts)
        if key not in cached:
            cached[key] = api.embed(conf, list(texts), pause=0.0)
        return cached[key]

    parts, hits = retrieve(question, chunks, vectors_for, k)
    answer = api.complete(conf, build_prompt(question, hits))

    distances = [hit.distance for hit in hits]
    top1 = distances[0] if distances else 1.0
    top3 = distances[:3]
    top3_mean = sum(top3) / len(top3) if top3 else 1.0
    asked = content_words(question)
    best_words = content_words(hits[0].content) if hits else set()
    kept = sum(1 for distance in distances if distance <= max_distance)

    return {
        "key": meta["key"],
        "index": meta["index"],
        "kind": meta["kind"],
        "expect": meta["expect"],
        "source": meta.get("source"),
        "origin": meta.get("origin", "app"),
        "question": question,
        "parts": parts,
        "retrieved": len(hits),
        "top1": round(top1, 4),
        "top3_mean": round(top3_mean, 4),
        "margin": round(top3_mean - top1, 4),
        "question_overlap": round(len(asked & best_words) / len(asked), 4) if asked else 0.0,
        "gate_kept": kept,
        "gate_would_refuse": kept == 0,
        "answer": answer,
        "refused": REFUSAL.lower() in answer.lower(),
        "groundedness": round(overlap(answer, [hit.content for hit in hits]), 4)
        if meta["expect"] == "answer"
        else None,
        "cited": sorted({hit.source for hit in hits}),
        "latency_seconds": round(time.monotonic() - started, 1),
        "model": conf["model"],
        "embedding_model": conf["embedding_model"],
        "error": None,
    }


def load_questions(folder):
    """Every question in one list, answerable first, numbered and keyed."""
    questions = []
    for name in ("answerable", "unanswerable"):
        path = Path(folder) / f"{name}.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        for item in data["questions"]:
            questions.append(dict(item))
    for index, item in enumerate(questions, start=1):
        item["index"] = index
        item["key"] = hashlib.sha1(
            f"{item['expect']}|{item['question']}".encode("utf-8")
        ).hexdigest()[:12]
    return questions


def read_partial():
    rows = {}
    if PARTIAL.exists():
        for line in PARTIAL.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                row = json.loads(line)
                rows[row["key"]] = row
    return rows


def append_partial(row):
    PARTIAL.parent.mkdir(parents=True, exist_ok=True)
    with PARTIAL.open("a", encoding="utf-8", newline="\n") as file:
        file.write(json.dumps(row) + "\n")


def summarize(rows):
    answerable = [row for row in rows if row["expect"] == "answer" and not row.get("error")]
    unanswerable = [row for row in rows if row["expect"] == "refuse" and not row.get("error")]
    errors = [row for row in rows if row.get("error")]
    lines = [
        f"answerable {len(answerable)}: the model refused {sum(1 for row in answerable if row['refused'])}",
        f"unanswerable {len(unanswerable)}: the model refused {sum(1 for row in unanswerable if row['refused'])}",
        f"the app's cutoff would have refused {sum(1 for row in rows if row.get('gate_would_refuse'))} before any model call",
    ]
    if errors:
        lines.append(f"errors {len(errors)}: {', '.join(row['key'] for row in errors)}")
    return lines


def write_run(rows, path_dir, conf, k, max_distance, chunk_count):
    stamp = time.strftime("%Y-%m-%d-%H%M")
    out = path_dir / f"run-{stamp}.json"
    payload = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "model": conf["model"],
        "embedding_model": conf["embedding_model"],
        "k": k,
        "part_k": PART_K,
        "max_distance": max_distance,
        "chunks": chunk_count,
        "counts": {
            "questions": len(rows),
            "answerable": sum(1 for row in rows if row["expect"] == "answer"),
            "unanswerable": sum(1 for row in rows if row["expect"] == "refuse"),
            "errors": sum(1 for row in rows if row.get("error")),
        },
        "questions": sorted(rows, key=lambda row: row["index"]),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", default="questions", help="folder with answerable.json and unanswerable.json")
    parser.add_argument("--chunks", default="data/chunks.json", help="written by make_chunks.py")
    parser.add_argument("--k", type=int, default=APP_K, help="chunks per search, as the app uses")
    parser.add_argument("--max-distance", type=float, default=APP_MAX_DISTANCE, help="the app's cutoff, recorded only")
    parser.add_argument("--pause", type=float, default=DEFAULT_PAUSE, help="seconds between questions")
    parser.add_argument("--split", choices=("a", "b"), help="run every other question, to stay inside a daily quota")
    parser.add_argument("--limit", type=int, help="only the first N questions, for a smoke test")
    parser.add_argument("--fresh", action="store_true", help="forget what an earlier run recorded")
    args = parser.parse_args()

    api.load_env()
    conf = api.settings()
    if not conf["key"]:
        raise SystemExit("LLM_API_KEY is not set. Copy .env.example to .env and fill it in.")

    path = Path(args.chunks)
    if not path.exists():
        raise SystemExit(f"{path} is missing. Run make_chunks.py once first.")
    chunks = json.loads(path.read_text(encoding="utf-8"))["chunks"]
    every_question = load_questions(args.questions)

    # An expected source that is not in the corpus would be scored wrong all run.
    sources = {chunk["source"] for chunk in chunks}
    unknown = sorted({item["source"] for item in every_question if item.get("source")} - sources)
    if unknown:
        raise SystemExit(f"these expected sources are not in {path}: {', '.join(unknown)}")

    selected = every_question
    if args.limit:
        selected = selected[:args.limit]
    if args.split:
        wanted = 0 if args.split == "a" else 1
        selected = [item for position, item in enumerate(selected) if position % 2 == wanted]

    if args.fresh and PARTIAL.exists():
        PARTIAL.unlink()
    done = read_partial()
    todo = [item for item in selected if item["key"] not in done]

    print(f"{len(chunks)} chunks, {len(selected)} questions selected, {len(todo)} still to run")
    print(f"model {conf['model']}, embeddings {conf['embedding_model']}, k {args.k}")

    for position, item in enumerate(todo, start=1):
        print(f"[{position}/{len(todo)}] {item['key']} {item['expect']:6s} {item['question'][:72]}")
        try:
            row = measure(item["question"], item, chunks, conf, args.k, args.max_distance)
            print(
                f"    top1 {row['top1']:.3f}  margin {row['margin']:.3f}  overlap {row['question_overlap']:.2f}"
                f"  gate keeps {row['gate_kept']}  model {'refused' if row['refused'] else 'answered'}"
                f"  {row['latency_seconds']}s"
            )
        except api.ApiError as error:
            row = {
                "key": item["key"],
                "index": item["index"],
                "kind": item["kind"],
                "expect": item["expect"],
                "source": item.get("source"),
                "origin": item.get("origin", "app"),
                "question": item["question"],
                "error": str(error),
            }
            print(f"    failed: {error}")
        append_partial(row)
        if position < len(todo):
            time.sleep(args.pause)

    rows = read_partial()
    asked = {item["key"] for item in every_question}
    finished = [row for row in rows.values() if row["key"] in asked]
    print("\n" + "\n".join(summarize(finished)))

    missing = [item for item in every_question if item["key"] not in rows]
    if missing:
        print(f"\n{len(missing)} questions still to run. The run file is written when all of them are done.")
        print("Run the same command again to carry on.")
        return

    out = write_run(finished, Path("results"), conf, args.k, args.max_distance, len(chunks))
    print(f"\nwrote {out}")
    print("next: python -m uv run python analyze.py")


if __name__ == "__main__":
    main()
