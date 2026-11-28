from finance_ai_core.common.textmatch import contains_keyword, find_keywords


def test_whole_word_only():
    assert not contains_keyword("Barnes & Noble", "bar")
    assert not contains_keyword("barber shop", "bar")
    assert not contains_keyword("current account", "rent")
    assert contains_keyword("Night BAR tab", "bar")
    assert contains_keyword("Monthly rent payment", "rent")


def test_phrases_and_symbols():
    assert contains_keyword("Disney+ annual plan", "disney+")
    assert contains_keyword("UBER EATS order 123", "uber eats")
    assert not contains_keyword("groceries", "grocery")


def test_find_keywords_preserves_input_order():
    assert find_keywords("rent and electric bill", ["electric", "rent", "gym"]) == ["electric", "rent"]
