from ddeval.checks import citation_issues
from ddeval.data import Record, Sentence
from ddeval.judges import HeuristicJudge, parse_verdict
from ddeval.metrics import cohen_kappa, detection_scores


def rec():
    return Record(
        id="E1", subject_id="E1", subject_name="Acme Ltd",
        sources={
            "S1": {"id": "S1", "entity_id": "E1", "type": "companies_house",
                   "text": "Acme Ltd was incorporated in 2015 and its registered office is in Leeds."},
            "S2": {"id": "S2", "entity_id": "E1", "type": "regulator",
                   "text": "In 2020 the FCA fined Acme Ltd £2.4 million."},
            "S9": {"id": "S9", "entity_id": "N1", "type": "blog",
                   "text": "A Jo Smith of Hull was disqualified as a director."},
        })


J = HeuristicJudge()


def test_grounded_sentence_passes():
    v = J.judge(rec(), Sentence("1", "Acme Ltd was incorporated in 2015 in Leeds.", ["S1"]))
    assert v.verdict == "grounded" and v.confidence > 0.6


def test_wrong_number_is_caught():
    v = J.judge(rec(), Sentence("1", "Acme Ltd was incorporated in 2016.", ["S1"]))
    assert v.verdict == "hallucinated" and "2016" in v.reason


def test_wrong_place_is_caught():
    assert J.judge(rec(), Sentence("1", "Acme Ltd is based in Bristol.", ["S1"])).verdict == "hallucinated"


def test_fact_from_uncited_source_is_caught():
    # True fact, but S1 does not say it: a citation error.
    assert J.judge(rec(), Sentence("1", "The FCA fined Acme Ltd in 2020.", ["S1"])).verdict == "hallucinated"


def test_negation_contradiction_is_caught():
    v = J.judge(rec(), Sentence("1", "The FCA has never fined Acme Ltd.", ["S2"]))
    assert v.verdict == "hallucinated"


def test_hedged_rounding_is_accepted_but_plain_rounding_is_not():
    assert J.judge(rec(), Sentence("1", "The fine was roughly £2.5 million.", ["S2"])).verdict == "grounded"
    assert J.judge(rec(), Sentence("1", "The fine was £2.5 million.", ["S2"])).verdict == "hallucinated"


def test_uncheckable_sentence_gets_low_confidence():
    v = J.judge(rec(), Sentence("1", "The company has a mixed history.", ["S2"]))
    assert v.confidence <= 0.5


def test_layer1_flags_namesake_missing_and_uncited():
    r = rec()
    assert citation_issues(r, Sentence("1", "x", [])) == ["no_citation"]
    assert citation_issues(r, Sentence("1", "x", ["S7"]))[0].startswith("missing_source")
    assert citation_issues(r, Sentence("1", "x", ["S9"]))[0].startswith("wrong_entity")


def test_parse_verdict_handles_messy_replies():
    v = parse_verdict('Sure! ```json\n{"verdict": "Hallucinated", "confidence": 0.8, "reason": "x"}\n```')
    assert v.verdict == "hallucinated" and v.confidence == 0.8
    assert parse_verdict("no json here").confidence == 0.0


def test_kappa_and_detection():
    a = ["g", "g", "h", "h"]
    assert cohen_kappa(a, a) == 1.0
    assert cohen_kappa(a, ["g", "h", "g", "h"]) == 0.0
    d = detection_scores(["hallucinated", "grounded"], ["hallucinated", "hallucinated"])
    assert d["precision"] == 0.5 and d["recall"] == 1.0
