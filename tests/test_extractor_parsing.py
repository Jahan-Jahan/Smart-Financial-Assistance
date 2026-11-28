from datetime import date
from decimal import Decimal

from finance_ai_core.ocr.extractor import (
    ReceiptExtractor, _parse_date, find_amounts, group_boxes_into_lines, parse_date_with_ambiguity,
)


def lines(*texts):
    return [(t, 0.9) for t in texts]


def parse(*texts, dayfirst=False):
    return ReceiptExtractor(engine=None, dayfirst=dayfirst).from_lines(lines(*texts))


# ---- amounts ----------------------------------------------------------------

def test_amount_formats():
    assert find_amounts("Total: $42.99") == [Decimal("42.99")]
    assert find_amounts("TOTAL 1.234,50") == [Decimal("1234.50")]   # European format
    assert find_amounts("Total 12,99") == [Decimal("12.99")]         # decimal comma, not thousands
    assert find_amounts("Total 1,234") == [Decimal("1234")]          # thousands separator
    assert find_amounts("Total 1,234,567.89") == [Decimal("1234567.89")]
    assert find_amounts("Total 15") == [Decimal("15")]


def test_amounts_ignore_percent_dates_and_phone_numbers():
    assert find_amounts("Tax 8.25%") == []
    assert find_amounts("Date 03/15/2024") == []
    assert find_amounts("Date 2024-03-15") == []
    assert find_amounts("Tel 555-1234") == []


def test_money_format_only_skips_plain_integers():
    assert find_amounts("Qty 3 Price 4.50", money_format_only=True) == [Decimal("4.50")]


# ---- total selection ----------------------------------------------------------

def test_total_is_not_confused_with_subtotal():
    receipt = parse("CAFE ROMA", "03/15/2024", "Subtotal 10.00", "Tax 0.80", "Total 10.80")
    assert receipt.amount == Decimal("10.80")
    assert receipt.warnings == []


def test_strong_label_beats_plain_total():
    receipt = parse("Shop", "Total 20.00", "Amount due 17.00")
    assert receipt.amount == Decimal("17.00")


def test_total_with_item_count_on_the_same_line():
    assert parse("Shop", "TOTAL 3 ITEMS 10.80").amount == Decimal("10.80")


def test_label_and_value_on_separate_lines():
    assert parse("Shop", "Milk 2.50", "TOTAL", "5.60").amount == Decimal("5.60")


def test_total_savings_line_is_ignored():
    assert parse("Shop", "Total savings 3.00", "TOTAL 12.00").amount == Decimal("12.00")


def test_amount_inferred_when_no_total_line_and_flagged():
    receipt = parse("Corner Shop", "Milk 2.50", "Bread 3.10", "Change 1.00")
    assert receipt.amount == Decimal("3.10")
    assert any("inferred" in w for w in receipt.warnings)


def test_no_amount_at_all_is_reported():
    receipt = parse("Corner Shop", "Thank you")
    assert receipt.amount is None
    assert any("total amount" in w for w in receipt.warnings)


# ---- dates ---------------------------------------------------------------------

def test_date_formats():
    expected = date(2024, 3, 15)
    for text in ["03/15/24", "15 March 2024", "15 Mar 2024", "15/03/2024", "2024-03-15",
                 "March 15, 2024", "Mar 15th, 2024"]:
        assert _parse_date(text) == expected, text


def test_invalid_dates_are_rejected():
    assert _parse_date("13/13/2024") is None
    assert _parse_date("02/30/2024") is None
    assert _parse_date("12/05/1999") is None   # outside the plausible range


def test_ambiguous_numeric_date_and_dayfirst_option():
    assert parse_date_with_ambiguity("03/04/2024") == (date(2024, 3, 4), True)
    assert parse_date_with_ambiguity("03/04/2024", dayfirst=True) == (date(2024, 4, 3), True)
    assert parse_date_with_ambiguity("15/03/2024")[1] is False
    receipt = parse("Shop", "03/04/2024", "TOTAL 5.00")
    assert any("ambiguous" in w for w in receipt.warnings)


# ---- merchant / misc -----------------------------------------------------------

def test_merchant_skips_generic_headers_and_numbers():
    receipt = parse("RECEIPT", "03/15/2024", "Corner Shop", "TOTAL 5.00")
    assert receipt.merchant_name == "Corner Shop"


def test_empty_ocr_output():
    receipt = ReceiptExtractor(engine=None).from_lines([])
    assert receipt.amount is None and receipt.confidence == 0.0 and receipt.warnings


def test_group_boxes_into_lines_joins_label_and_value():
    box = lambda x, y, text: ([[x, y], [x + 50, y], [x + 50, y + 20], [x, y + 20]], text, 0.9)
    result = group_boxes_into_lines([box(300, 102, "10.80"), box(10, 100, "TOTAL"), box(10, 40, "Shop")])
    assert [text for text, _ in result] == ["Shop", "TOTAL 10.80"]
