from agent.brief import (
    _numbers,
    build_insights,
    confidence_for,
    decide_outlook,
    narrative_problem,
)
from agent.nodes import route_after_fetch
from agent.schemas import BriefNarrative

STATS = {
    "status": "ok",
    "counts": {"fetched": 187, "analysed": 187, "unanalysed": 0, "relevant": 62},
    "demand": {
        "relevant_postings": 62,
        "postings_with_date": 62,
        "median_age_days": 9.3,
        "posted_last_7_days": 20,
        "posted_last_30_days": 62,
        "distinct_employers": 45,
        "top_employers": [{"name": "Eurofins", "postings": 3}],
    },
    "compensation": {
        "currency": "INR",
        "period": "year",
        "postings_with_pay": 5,
        "disclosure_rate": 0.081,
        "median": 1450000,
        "p25": 1100000,
        "p75": 1600000,
        "excluded": {},
    },
    "skills": [
        {"skill": "SQL", "postings": 6, "share": 0.1},
        {"skill": "Python", "postings": 3, "share": 0.05},
    ],
    "postings_with_skills": 11,
}


def stats_with(n):
    return {"status": "ok", "counts": {"relevant": n}}


def test_confidence_thresholds():
    assert confidence_for(30) == "High"
    assert confidence_for(29) == "Medium"
    assert confidence_for(10) == "Medium"
    assert confidence_for(9) == "Low"
    assert confidence_for(500, cap="Medium") == "Medium"


def test_outlook_rules():
    assert decide_outlook({"status": "insufficient_data", "counts": {"relevant": 0}}) == "Hard to fill"
    assert decide_outlook(stats_with(9)) == "Hard to fill"
    assert decide_outlook(stats_with(10)) == "Favourable"
    assert decide_outlook(stats_with(29)) == "Favourable"
    assert decide_outlook(stats_with(30)) == "Competitive"
    assert decide_outlook(stats_with(99)) == "Competitive"
    assert decide_outlook(stats_with(100)) == "Hard to fill"


def test_outlook_depends_on_rate_not_window():
    # 104 postings over 90 days is about 35 per 30 days: Competitive, not Hard to fill
    assert decide_outlook(stats_with(104), window=90) == "Competitive"
    # 40 postings over 180 days is about 7 per 30 days: thin
    assert decide_outlook(stats_with(40), window=180) == "Hard to fill"


def test_narrative_check():
    allowed = _numbers('{"relevant_postings": 62, "window_days": 30, "pay": 1450000}')
    good = BriefNarrative(
        summary="62 postings were found over 30 days. Pay is rarely stated.",
        outlook_reason="62 postings show many employers hiring.",
    )
    assert narrative_problem(good, allowed) is None
    invented = BriefNarrative(
        summary="62 postings were found. Median pay is 14 lakh.",
        outlook_reason="Demand is high.",
    )
    assert "14" in narrative_problem(invented, allowed)
    comma_form = BriefNarrative(
        summary="62 postings were found. The median pay is 1,450,000.",
        outlook_reason="Demand is high.",
    )
    assert narrative_problem(comma_form, allowed) is None
    one_sentence = BriefNarrative(summary="62 postings were found.", outlook_reason="Demand is high.")
    assert narrative_problem(one_sentence, allowed) is not None
    raw_name = BriefNarrative(
        summary="62 postings were found. Demand is high.",
        outlook_reason="Hard to fill because there are 62 matching_postings_per_30_days.",
    )
    assert narrative_problem(raw_name, allowed) == "the text contains a raw field name"
    spoken_name = BriefNarrative(
        summary="62 postings were found. The share stating pay percent is 62.",
        outlook_reason="Demand is high.",
    )
    assert narrative_problem(spoken_name, allowed) == "the text contains a raw field name"


def test_insights():
    insights = build_insights(STATS, 30)
    assert insights[0].confidence == "High" and insights[0].postings == 62
    salary = [i for i in insights if "median" in i.text][0]
    assert salary.confidence == "Low" and salary.postings == 5
    skills = [i for i in insights if i.text.startswith("Skills are named")][0]
    assert skills.confidence == "Medium" and skills.postings == 11


def test_empty_market():
    insights = build_insights({"status": "insufficient_data", "counts": {"fetched": 0}}, 180)
    assert len(insights) == 1 and insights[0].confidence == "Low"


def test_routing():
    # API failure with nothing fetched: retry the same search, do not broaden
    failed = {"postings": [], "last_fetch_api_failed": True, "api_retries": 1, "broaden_attempts": 0}
    assert route_after_fetch(failed) == "fetch_postings"
    # retries used up: fall back to the normal rule
    failed["api_retries"] = 3
    assert route_after_fetch(failed) == "broaden_search"
    # genuinely thin results: broaden twice, then continue with what was found
    thin = {"postings": [], "last_fetch_api_failed": False, "api_retries": 0, "broaden_attempts": 0}
    assert route_after_fetch(thin) == "broaden_search"
    thin["broaden_attempts"] = 2
    assert route_after_fetch(thin) == "analyse"
    enough = {"postings": [{}] * 30, "last_fetch_api_failed": False, "broaden_attempts": 0}
    assert route_after_fetch(enough) == "analyse"


if __name__ == "__main__":
    test_confidence_thresholds()
    test_outlook_rules()
    test_outlook_depends_on_rate_not_window()
    test_narrative_check()
    test_insights()
    test_empty_market()
    test_routing()
    print("all brief tests passed")