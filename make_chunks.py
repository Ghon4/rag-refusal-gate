"""Chunk the corpus and embed every chunk once, into data/chunks.json.

Run this once. The file it writes is committed, so the probe and anyone
reading the repo never spend embedding calls on the corpus again.
"""

import argparse
import json
from pathlib import Path

import api
from chunking import DEFAULT_OVERLAP, DEFAULT_TARGET, chunk_text

# What the app stores for these eight files. A different count means the
# chunker or the corpus changed, and the distances here would no longer be
# comparable with the app's cutoff.
EXPECTED_CHUNKS = 295


def build(corpus_dir):
    chunks = []
    for path in sorted(corpus_dir.glob("*.md")):
        for index, text in enumerate(chunk_text(path.read_text(encoding="utf-8"))):
            chunks.append({"source": path.name, "chunk_index": index, "content": text})
    return chunks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default="corpus", help="folder of markdown files")
    parser.add_argument("--out", default="data/chunks.json", help="where to write the chunks")
    parser.add_argument("--pause", type=float, default=1.0, help="seconds between embedding batches")
    args = parser.parse_args()

    api.load_env()
    conf = api.settings()

    chunks = build(Path(args.corpus))
    files = sorted({chunk["source"] for chunk in chunks})
    print(f"{len(chunks)} chunks from {len(files)} files")
    if len(chunks) != EXPECTED_CHUNKS:
        print(f"warning: the app stores {EXPECTED_CHUNKS} chunks for this corpus, so these distances")
        print("         will not line up with its cutoff")

    vectors = api.embed(conf, [chunk["content"] for chunk in chunks], pause=args.pause)
    for chunk, vector in zip(chunks, vectors):
        chunk["embedding"] = vector

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "embedding_model": conf["embedding_model"],
        "target": DEFAULT_TARGET,
        "overlap": DEFAULT_OVERLAP,
        "count": len(chunks),
        "chunks": chunks,
    }
    out.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
