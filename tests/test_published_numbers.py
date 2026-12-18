"""The numbers in the README, recomputed from the run they came from.

Every figure in README.md comes from one file,
results/run-2026-12-12-1604.json. These tests recompute them from that file,
so a change to the analysis, the chunker or the question sets cannot quietly
change what the write-up claims. A new run means a new pinned file here and a
new set of numbers in both places.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results" / "run-2026-12-12-1604.json"
QUESTION_FILES = (
    ROOT / "questions" / "answerable.json",
    ROOT / "questions" / "unanswerable.json",
)

# What README.md says. The tests hold the run to these.
PUBLISHED = {
    "questions": 93,
    "selection": 53,
    "held_out": 40,
    "selection_answerable": 32,
    "selection_unanswerable": 21,
    "held_out_answerable": 10,
    "held_out_unanswerable": 30,
    "chunks": 295,
    "cutoff": 0.28,
    "app_cutoff": 0.6,
    "held_out_stopped_at_cutoff": 27,
}

sys.path.insert(0, str(ROOT))
from chunking import chunk_text  # noqa: E402  (needs the path above)


def run():
    return json.loads(RUN.read_text(encoding="utf-8"))


def rows():
    return [row for row in run()["questions"] if not row.get("error")]


def by_origin(origin):
    return [row for row in rows() if row["origin"] == origin]


def stopped(selected, cutoff, expect):
    """How many questions of one expectation the cutoff would refuse."""
    return sum(1 for row in selected if row["expect"] == expect and row["top1"] > cutoff)


def test_the_run_has_no_failed_questions():
    assert len(run()["questions"]) == PUBLISHED["questions"]
    assert rows() == run()["questions"], "a question in the pinned run has an error"


def test_the_sets_are_the_size_the_write_up_says():
    selection, held_out = by_origin("app"), by_origin("new")
    assert len(selection) == PUBLISHED["selection"]
    assert len(held_out) == PUBLISHED["held_out"]
    assert sum(1 for row in selection if row["expect"] == "answer") == PUBLISHED["selection_answerable"]
    assert sum(1 for row in selection if row["expect"] == "refuse") == PUBLISHED["selection_unanswerable"]
    assert sum(1 for row in held_out if row["expect"] == "answer") == PUBLISHED["held_out_answerable"]
    assert sum(1 for row in held_out if row["expect"] == "refuse") == PUBLISHED["held_out_unanswerable"]


def test_the_question_files_are_the_questions_that_were_run():
    asked = []
    for path in QUESTION_FILES:
        asked.extend(json.loads(path.read_text(encoding="utf-8"))["questions"])
    assert len(asked) == PUBLISHED["questions"]
    in_files = {(q["question"], q["expect"], q["origin"]) for q in asked}
    in_run = {(row["question"], row["expect"], row["origin"]) for row in rows()}
    assert in_files == in_run


def test_the_chunker_still_cuts_the_corpus_into_the_chunks_the_run_used():
    chunks = []
    for path in sorted((ROOT / "corpus").glob("*.md")):
        chunks.extend(chunk_text(path.read_text(encoding="utf-8")))
    assert len(chunks) == PUBLISHED["chunks"] == run()["chunks"]
    assert all(chunk.strip() for chunk in chunks)


def test_the_chunker_is_deterministic():
    path = sorted((ROOT / "corpus").glob("*.md"))[0]
    text = path.read_text(encoding="utf-8")
    assert chunk_text(text) == chunk_text(text)


def test_the_chosen_cutoff_refuses_no_answerable_question():
    for origin in ("app", "new"):
        selected = by_origin(origin)
        assert stopped(selected, PUBLISHED["cutoff"], "answer") == 0


def test_the_chosen_cutoff_stops_the_unanswerable_questions_the_write_up_counts():
    assert stopped(by_origin("new"), PUBLISHED["cutoff"], "refuse") == PUBLISHED["held_out_stopped_at_cutoff"]
    assert stopped(by_origin("app"), PUBLISHED["cutoff"], "refuse") == PUBLISHED["selection_unanswerable"]


def test_the_cutoff_the_app_uses_stops_nothing():
    for origin in ("app", "new"):
        assert stopped(by_origin(origin), PUBLISHED["app_cutoff"], "refuse") == 0


def test_the_readme_still_states_the_numbers_these_tests_recompute():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    stopped_held_out = stopped(by_origin("new"), PUBLISHED["cutoff"], "refuse")
    assert f"{stopped_held_out} of the {PUBLISHED['held_out_unanswerable']}" in readme
    assert f"{PUBLISHED['chunks']} chunks" in readme
    assert f"{PUBLISHED['questions']} questions" in readme
    assert str(PUBLISHED["cutoff"]) in readme
