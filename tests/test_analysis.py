from datetime import datetime, timezone

from agent.analysis import canonical_skill, compute_stats, salary_midpoint, title_matches


def test_skill_variants_merge():
    assert canonical_skill("Postgres")[0] == canonical_skill("PostgreSQL")[0] == "postgresql"
    assert canonical_skill(" PowerBI ")[0] == "power bi"


def test_salary_rules():
    assert salary_midpoint({"salary_min": 600000, "salary_max": 800000}, "in") == (700000, "ok")
    assert salary_midpoint({"salary_min": None, "salary_max": None}, "in") == (None, "none")
    assert salary_midpoint({"salary_min": 600000, "salary_max": 800000, "salary_is_predicted": "1"}, "in")[1] == "predicted"
    assert salary_midpoint({"salary_min": 500, "salary_max": 700}, "in")[1] == "implausible"


def test_title_matching():
    names = ["Data Analyst", "Data Analytics Specialist"]
    assert title_matches("Senior Data Analyst - Finance", names)
    assert title_matches("Data Analysts", names)
    assert title_matches("Data Analytics Specialist II", names)
    assert not title_matches("Business Analyst", names)
    assert not title_matches("Data Engineer", names)
    assert not title_matches(None, names)


def test_stats():
    now = datetime(2026, 12, 12, tzinfo=timezone.utc)
    postings = [
        {"id": "1", "company": "A", "created": "2026-12-10T00:00:00Z", "salary_min": 600000, "salary_max": 800000, "salary_is_predicted": "0"},
        {"id": "2", "company": "A", "created": "2026-12-01T00:00:00Z", "salary_min": None, "salary_max": None},
        {"id": "3", "company": "B", "created": "2026-11-20T00:00:00Z", "salary_min": 1000000, "salary_max": 1000000, "salary_is_predicted": "0"},
        {"id": "4", "company": "C", "created": "2026-12-11T00:00:00Z"},  # not relevant
        {"id": "5", "company": "D", "created": "2026-12-11T00:00:00Z"},  # never analysed
    ]
    extractions = {
        "1": {"relevant": True, "skills": ["SQL", "sql", "Postgres"]},
        "2": {"relevant": True, "skills": ["PostgreSQL", "Python"]},
        "3": {"relevant": True, "skills": ["Python"]},
        "4": {"relevant": False, "skills": ["Welding"]},
    }
    s = compute_stats(postings, extractions, "in", now=now)
    assert s["counts"] == {"fetched": 5, "analysed": 4, "unanalysed": 1, "relevant": 3}
    assert s["demand"]["top_employers"][0] == {"name": "A", "postings": 2}
    assert s["demand"]["median_age_days"] == 11.0
    assert s["demand"]["posted_last_7_days"] == 1
    assert s["compensation"]["postings_with_pay"] == 2
    assert s["compensation"]["median"] == 850000
    skills = {x["skill"]: x["postings"] for x in s["skills"]}
    assert skills == {"PostgreSQL": 2, "Python": 2, "SQL": 1}  # once per posting
    assert "Welding" not in skills  # irrelevant posting ignored


def test_empty_is_safe():
    assert compute_stats([], {}, "in")["status"] == "insufficient_data"


if __name__ == "__main__":
    test_skill_variants_merge()
    test_salary_rules()
    test_title_matching()
    test_stats()
    test_empty_is_safe()
    print("all analysis tests passed")