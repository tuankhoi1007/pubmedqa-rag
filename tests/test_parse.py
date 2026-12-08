from rag.core import parse_label


def test_parse_yes_with_conclusion():
    raw = "Conclusion: Authors found an effect.\nAnswer: yes\nSources: 1, 2"
    assert parse_label(raw) == "yes"


def test_parse_case_insensitive():
    assert parse_label("Answer: NO") == "no"
    assert parse_label("Answer: Maybe") == "maybe"


def test_parse_fail_garbage():
    assert parse_label("I am not sure") == "parse_fail"
    assert parse_label("") == "parse_fail"


def test_parse_requires_a_whole_word_label():
    assert parse_label("Answer: Not enough evidence") == "parse_fail"
    assert parse_label("Answer: nothing") == "parse_fail"
    assert parse_label("Answer: No.") == "no"
    # A bare label is required. The previous pattern also missed this line,
    # so stored predictions do not change for markdown answers.
    assert parse_label("Answer: **yes**") == "parse_fail"
    assert parse_label("Answer: no, the effect was absent") == "no"
