from app.db.schema import QUESTION_TYPE_LONG, QUESTION_TYPE_SHORT
from app.ingestion.parser import parse_question_bank


def test_parses_plain_numbered_short_and_long_blocks():
    text = """
Section A - 25 %
1. Computer Networks
Short Questions [5 Marks]
1.1 Protocol Stack
  1. Define a computer network. Explain its major objectives.
  2. What is a protocol stack? Explain its importance in
     network communication.

1.2 Link Layer
  1. Explain the functions of the Data Link Layer.

Long Questions [10 Marks]
1.1 Protocol Stack
Q.No. 1. Explain the OSI reference model with a neat diagram. Describe the
functions, protocols, and data units of all seven layers.

Q.No. 2. Explain circuit switching and packet switching in detail with suitable
diagrams and compare their advantages.
"""
    result = parse_question_bank(text)

    assert result.warnings == []
    assert len(result.questions) == 5
    short = [q for q in result.questions if q.question_type == QUESTION_TYPE_SHORT]
    long = [q for q in result.questions if q.question_type == QUESTION_TYPE_LONG]
    assert len(short) == 3
    assert len(long) == 2
    assert short[0].marks == 5
    assert long[0].marks == 10
    assert short[1].text.endswith("network communication.")
    assert short[0].subject == "Computer Networks"
    assert short[0].topic == "1.1 Protocol Stack"


def test_parses_part_i_q1_format_and_stops_at_section_d():
    text = """
Section B - 25%
6.1 Data types, ADT
PART I: PROBABLE SHORT QUESTIONS (5 MARKS)
Q1. What are data types? Explain the classification with examples.
Q2. Differentiate between primitive and non-primitive data types.

PART II: PROBABLE LONG QUESTIONS (10)
Q1. Explain abstract data types in detail with suitable examples and applications.

Section D: Technical Writing and Case Study
Part 1: Technical Writing [10 Marks]
Q.No. 1. Prepare a technical proposal for an integrated e-Governance system.
"""
    result = parse_question_bank(text)

    assert [q.question_type for q in result.questions] == [
        QUESTION_TYPE_SHORT,
        QUESTION_TYPE_SHORT,
        QUESTION_TYPE_LONG,
    ]
    assert all(q.text != "" for q in result.questions)
    assert result.warnings == []


def test_parses_part_a_qno_format_and_number_restart_per_topic():
    text = """
Section C - 20%
PART A: SHORT QUESTIONS [5 MARKS]
11.1 Search
Q.No. 1. Define search. Explain its objectives.
Q.No. 2. Differentiate between BFS and DFS.
11.2 NLP
Q.No. 1. Define natural language processing.
"""
    result = parse_question_bank(text)

    assert len(result.questions) == 3
    assert [q.number for q in result.questions] == [1, 2, 1]
    assert result.questions[0].subject_no == 11
    assert result.questions[0].subject == "Artificial Intelligence"


def test_question_numbered_like_a_subject_heading_is_not_a_heading():
    text = """
Section A - 25 %
1. Computer Networks
Short Questions [5 Marks]
1.1 Protocol Stack
  1. Define a computer network.
  2. Explain the concept of a protocol.

Long Questions [10 Marks]
1.1 Protocol Stack
Q.No. 29. Explain the following:
  1. Binary Search Tree.
  2. AVL Tree.
Q.No. 30. Explain the TCP/IP reference model with a neat diagram.
"""
    result = parse_question_bank(text)

    long = [q for q in result.questions if q.question_type == QUESTION_TYPE_LONG]
    assert len(long) == 2
    assert "Binary Search Tree" in long[0].text
    assert long[0].text.endswith("AVL Tree.")


def test_question_key_is_stable_and_content_sensitive():
    text = """
Section A - 25 %
1. Computer Networks
Short Questions [5 Marks]
1.1 Protocol Stack
  1. Define a computer network.
"""
    first = parse_question_bank(text).questions[0]
    second = parse_question_bank(text).questions[0]
    changed = parse_question_bank(text.replace("computer network", "computer protocol"))

    assert first.question_key == second.question_key
    assert first.question_key != changed.questions[0].question_key
    assert len(first.question_key) == 64


def test_unknown_numbering_falls_back_without_crashing():
    text = """
Section A - 25 %
1. Computer Networks
Short Questions [5 Marks]
Something unstructured with no numbered questions.
"""
    result = parse_question_bank(text)

    assert result.questions == []
    assert result.warnings
