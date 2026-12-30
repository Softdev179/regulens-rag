"""Regression tests from a real upload: a Python interview handbook PDF.

The first answer to "difference between List versus tuple" quoted the running page header,
a code snippet and the question heading. Causes and the tests that pin each fix:
  1. running header "PYTHON / INTERVIEW HANDBOOK 4" on every page -> strip_running_lines
  2. question-style headings not detected; a body line "0.3. Use ..." taken as a numbered
     heading -> HEADING_RE
  3. the offline model scored a code block + heading as one "sentence" -> _prose_sentences
"""
import pytest

from app.ingestion.chunker import HEADING_RE, chunk_document, split_sections
from app.ingestion.loader import RawDocument, strip_running_lines
from app.llm import FakeLLM, _prose_sentences

# --- 1. running headers and footers -------------------------------------------------------


def test_running_header_with_changing_page_number_is_removed():
    pages = [f"PYTHON / INTERVIEW HANDBOOK {n}\nBody text of page {n}.\nClosing line {chr(64 + n)}."
             for n in range(1, 6)]
    out = strip_running_lines(pages)
    assert all("HANDBOOK" not in p for p in out)
    assert out[2] == "Body text of page 3.\nClosing line C."  # body kept, even on a 3-line page


def test_footer_page_numbers_are_removed():
    pages = [f"Real content {n}.\nSecond line.\nPage {n} of 9" for n in range(1, 5)]
    assert all("Page" not in p for p in strip_running_lines(pages))


def test_repeated_body_lines_are_kept():
    # The same sentence repeated in the middle of pages is content, not a header.
    pages = [f"Header {n}\nTop line {n}\nRepeated rule applies.\nMiddle {n}\nEnd {n}\nLast {n}"
             for n in range(4)]
    assert all("Repeated rule applies." in p for p in strip_running_lines(pages))


def test_short_documents_are_untouched():
    pages = ["Title\nA", "Title\nB"]
    assert strip_running_lines(pages) == pages


# --- 2. headings --------------------------------------------------------------------------


@pytest.mark.parametrize("line", [
    "List versus tuple versus set versus dictionary?",
    "What is the GIL?",
    "02 / Collections and complexity",
    "Explain positional-only, keyword-only, args and kwargs.",
    "Two sum | Hash map",
    "Predict output: iterator exhaustion",
    "4.2 Re-KYC frequency",          # regulatory clauses still work
    "## Markdown heading",
    "Section 7",
])
def test_heading_lines(line):
    assert HEADING_RE.match(line)


@pytest.mark.parametrize("line", [
    "0.3. Use math.isclose for approximate comparison and Decimal from strings for financial decimal",
    "3. The bank shall send at least three reminders. One must be by registered post.",
    "assert sorted(rows, key=lambda r: (-r[1], r[0]))[0][0] == 'B'",
    "elif c not in pairs or not stack or stack.pop()!=pairs[c]:",
])
def test_body_lines_are_not_headings(line):
    assert not HEADING_RE.match(line)


HANDBOOK = """Mutable versus immutable objects?
Lists, dictionaries and sets are mutable. A tuple can contain a mutable list, so immutability is shallow.
What are strings and bytes?
str represents Unicode text; bytes represents binary data.
text = 'hello'
assert text.encode('utf-8').decode('utf-8') == text
02 / Collections and complexity
List versus tuple versus set versus dictionary?
List is a dynamic array: indexing O(1), append amortized O(1). Tuple is immutable and supports indexing.
How does a dictionary work internally?
A hash selects candidate slots; equality resolves collisions."""


def test_each_question_becomes_its_own_section():
    sections = [h for h, _ in split_sections(HANDBOOK)]
    assert "List versus tuple versus set versus dictionary?" in sections
    chunks = chunk_document(RawDocument("hb", "Handbook", HANDBOOK, "hb.txt"))
    target = next(c for c in chunks if c.section.startswith("List versus tuple"))
    assert target.text.split("\n", 1)[1].startswith("List is a dynamic array")
    assert "assert" not in target.text  # the strings snippet stays in its own section


# --- 3. the offline extractive model ------------------------------------------------------


def test_prose_sentences_skip_code_and_question_headings():
    body = ("text = 'hello'\nassert text.encode('utf-8').decode('utf-8') == text\n"
            "List versus tuple versus set versus dictionary?\n"
            "List is a dynamic array: indexing O(1). Tuple is immutable and supports indexing.")
    assert _prose_sentences(body) == ["List is a dynamic array: indexing O(1).",
                                      "Tuple is immutable and supports indexing."]


def _prompt(*blocks: str, question: str) -> str:
    ctx = "\n".join(f"[{i}] (source: s{i})\n{b}" for i, b in enumerate(blocks, 1))
    return f"Context:\n{ctx}\nQuestion: {question}"


def test_offline_answer_quotes_the_explanation_not_the_snippet():
    prompt = _prompt(
        "text = 'hello'\nassert ','.join(['a', 'b']) == 'a,b'\n"
        "List versus tuple versus set versus dictionary?\n"
        "List is a dynamic array: indexing O(1), append amortized O(1). Tuple is immutable and supports indexing.",
        "A tuple can contain a mutable list, so immutability is shallow.",
        question="difference between List versus tuple")
    answer = FakeLLM().complete("", prompt).text
    assert "assert" not in answer and "?" not in answer
    assert "Tuple is immutable" in answer and "[1]" in answer and "[2]" in answer


def test_offline_answer_does_not_repeat_a_sentence_from_overlapping_chunks():
    same = "Defaults are evaluated once at function definition, not on each call."
    answer = FakeLLM().complete("", _prompt(same, same, question="mutable default arguments")).text
    assert answer.count(same) == 1


def test_offline_answer_with_no_overlap_says_not_found():
    answer = FakeLLM().complete("", _prompt("Unrelated words only here.", question="kubernetes")).text
    assert "could not find" in answer


def test_bullet_list_facts_without_full_stops_are_kept():
    # Regression: requiring a final full stop dropped the answer to "How long is CCTV footage kept?"
    body = ("- Transaction records: 10 years from the date of transaction\n"
            "- CCTV footage from branches and ATMs: 90 days, or longer if linked to an open investigation")
    assert any("CCTV footage" in x for x in _prose_sentences(body))
    answer = FakeLLM().complete("", _prompt(body, "Submission of the PAN or Form 60 is mandatory for all accounts.",
                                            question="How long is CCTV footage from ATMs kept?")).text
    assert answer.startswith("CCTV footage from branches and ATMs: 90 days")
