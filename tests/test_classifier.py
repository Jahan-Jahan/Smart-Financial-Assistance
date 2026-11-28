from finance_ai_core.common.types import Category
from finance_ai_core.nlp.classifier import KeywordRuleClassifier, MLCategoryClassifier, TransactionClassifier

import pytest

TRAIN = [
    ("Blue Door Cafe", "Food"), ("Sunrise Bakery", "Food"), ("Metro Diner lunch", "Food"),
    ("Pine Grill dinner", "Food"), ("Oak Pharmacy", "Health"), ("Delta Clinic", "Health"),
    ("Harbor Dental", "Health"), ("Maple Wellness", "Health"), ("Atlas Taxi", "Transport"),
    ("Summit Fuel", "Transport"), ("Cedar Transit", "Transport"), ("Nova Parking", "Transport"),
]


def trained(analyzer="char_wb") -> MLCategoryClassifier:
    model = MLCategoryClassifier(analyzer=analyzer)
    model.train([d for d, _ in TRAIN], [c for _, c in TRAIN])
    return model


# ---- rules ----------------------------------------------------------------------

def test_rules_use_whole_words():
    rules = KeywordRuleClassifier()
    assert rules.classify("Barnes & Noble books").category == Category.OTHER
    assert rules.classify("Barber shop haircut").category == Category.OTHER
    assert rules.classify("Night bar tab").category == Category.ENTERTAINMENT


def test_rules_longest_match_wins_over_substring_keyword():
    rules = KeywordRuleClassifier()
    assert rules.classify("Uber Eats order").category == Category.FOOD
    assert rules.classify("Uber ride to airport").category == Category.TRANSPORT


def test_rules_brand_beats_generic_word():
    assert KeywordRuleClassifier().classify("Netflix subscription").category == Category.ENTERTAINMENT


def test_rules_no_match_defaults_to_other_with_low_confidence():
    result = KeywordRuleClassifier().classify("zzz qqq")
    assert result.category == Category.OTHER and result.confidence == 0.2 and result.source == "rules"


def test_rules_confidence_grows_with_distinct_hits_and_is_capped():
    rules = KeywordRuleClassifier()
    assert rules.classify("coffee").confidence < rules.classify("coffee restaurant").confidence
    assert rules.classify("coffee cafe pizza lunch dinner food").confidence == 0.9


# ---- ML -------------------------------------------------------------------------

def test_ml_learns_category_words_and_reports_source():
    for analyzer in ("char_wb", "word"):
        result = trained(analyzer).classify("Lakeside Pharmacy")
        assert result.category == Category.HEALTH and result.source == "ml"
        assert abs(sum(result.scores.values()) - 1.0) < 1e-6


def test_ml_ignores_store_numbers():
    model = trained()
    assert model.classify("Oak Pharmacy #4821").category == model.classify("Oak Pharmacy").category


def test_ml_training_validation():
    with pytest.raises(ValueError):
        MLCategoryClassifier().train(["a", "b"], ["Food", "Food"])          # one class only
    with pytest.raises(ValueError):
        MLCategoryClassifier().train(["a", "b"], ["Food", "NotACategory"])  # unknown label
    with pytest.raises(ValueError):
        MLCategoryClassifier().train(["a"], ["Food", "Health"])             # length mismatch
    with pytest.raises(ValueError):
        MLCategoryClassifier(analyzer="bogus")
    with pytest.raises(RuntimeError):
        MLCategoryClassifier().classify("untrained")


def test_ml_save_and_load_roundtrip(tmp_path):
    model = trained()
    path = tmp_path / "model.joblib"
    model.save(path)
    loaded = MLCategoryClassifier()
    loaded.load(path)
    assert loaded.analyzer == "char_wb"
    assert loaded.classify("Oak Pharmacy").category == model.classify("Oak Pharmacy").category


# ---- composed ---------------------------------------------------------------------

def test_composed_without_model_uses_rules():
    result = TransactionClassifier().classify("Starbucks coffee run")
    assert result.category == Category.FOOD and result.source == "rules"


def test_composed_trusts_confident_ml():
    composed = TransactionClassifier(ml_classifier=trained(), ml_confidence_threshold=0.0)
    assert composed.classify("Lakeside Pharmacy").source == "ml"


def test_composed_low_confidence_prefers_a_rule_match():
    composed = TransactionClassifier(ml_classifier=trained(), ml_confidence_threshold=1.01)  # force fallback
    result = composed.classify("netflix")
    assert result.source == "rules" and result.category == Category.ENTERTAINMENT


def test_composed_low_confidence_without_rule_match_keeps_the_ml_guess():
    composed = TransactionClassifier(ml_classifier=trained(), ml_confidence_threshold=1.01)
    result = composed.classify("qzxv wmpl")
    assert result.source == "ml"   # not the rules' default "Other"
