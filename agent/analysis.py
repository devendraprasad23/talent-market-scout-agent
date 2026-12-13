import statistics
import re
from collections import Counter
from datetime import datetime, timezone

# Currency is inferred from the Adzuna country code (an assumption, noted in run notes).
CURRENCY_BY_COUNTRY = {
    "in": "INR", "us": "USD", "gb": "GBP", "ca": "CAD", "au": "AUD", "nz": "NZD",
    "sg": "SGD", "za": "ZAR", "br": "BRL", "mx": "MXN", "pl": "PLN", "ch": "CHF",
    "at": "EUR", "be": "EUR", "de": "EUR", "es": "EUR", "fr": "EUR", "it": "EUR", "nl": "EUR",
}

# Annual amounts below these look like hourly or monthly figures, not yearly pay.
MIN_PLAUSIBLE_ANNUAL = {"in": 100_000, "us": 15_000, "gb": 10_000}
DEFAULT_MIN_PLAUSIBLE_ANNUAL = 5_000

# Spelling variants merged into one skill (lowercase variant -> display name).
ALIASES = {
    "postgres": "PostgreSQL", "postgre sql": "PostgreSQL", "psql": "PostgreSQL",
    "js": "JavaScript", "node": "Node.js", "nodejs": "Node.js", "node js": "Node.js",
    "reactjs": "React", "react.js": "React", "react js": "React",
    "ml": "Machine Learning", "k8s": "Kubernetes",
    "ms excel": "Excel", "microsoft excel": "Excel",
    "powerbi": "Power BI", "power-bi": "Power BI", "microsoft power bi": "Power BI",
    "gcp": "Google Cloud", "amazon web services": "AWS", "tableau desktop": "Tableau",
}


def canonical_skill(name: str) -> tuple[str, str]:
    """Return (counting key, display name) for a skill, merging spelling variants."""
    cleaned = " ".join(str(name).strip().strip(".,;:()[]").split())
    display = ALIASES.get(cleaned.lower(), cleaned)
    return display.lower(), display
STOPWORDS = {"a", "an", "and", "the", "of", "for", "in", "at", "to", "with"}


def _tokens(text) -> set:
    """Lowercase words of a title, with a simple plural fix (analysts -> analyst)."""
    words = re.findall(r"[a-z0-9+#]+", str(text or "").lower())
    return {w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words if w not in STOPWORDS}


def title_matches(title, names: list[str]) -> bool:
    """True if the posting title contains every word of at least one searched title."""
    title_tokens = _tokens(title)
    for name in names:
        wanted = _tokens(name)
        if wanted and wanted <= title_tokens:
            return True
    return False


def salary_midpoint(job: dict, country: str):
    """Return (annual midpoint or None, status).

    Status is one of: ok, none (no pay shown), predicted (estimated by Adzuna,
    not stated by the employer), implausible (looks hourly or monthly).
    """
    values = [
        v for v in (job.get("salary_min"), job.get("salary_max"))
        if isinstance(v, (int, float)) and v > 0
    ]
    if not values:
        return None, "none"
    if str(job.get("salary_is_predicted")) == "1":
        return None, "predicted"
    midpoint = sum(values) / len(values)
    if midpoint < MIN_PLAUSIBLE_ANNUAL.get(country, DEFAULT_MIN_PLAUSIBLE_ANNUAL):
        return None, "implausible"
    return midpoint, "ok"


def _age_days(created, now):
    try:
        moment = datetime.fromisoformat(str(created))
    except (TypeError, ValueError):
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return max((now - moment).total_seconds() / 86400, 0)


def compute_stats(postings: list[dict], extractions: dict, country: str, now=None) -> dict:
    """All counting happens here. `extractions` maps posting id -> {relevant, skills}."""
    now = now or datetime.now(timezone.utc)
    analysed = [p for p in postings if str(p.get("id")) in extractions]
    relevant = [p for p in analysed if extractions[str(p.get("id"))].get("relevant")]
    counts = {
        "fetched": len(postings),
        "analysed": len(analysed),
        "unanalysed": len(postings) - len(analysed),
        "relevant": len(relevant),
    }
    if not relevant:
        return {"status": "insufficient_data", "counts": counts}

    # Demand and volume
    ages = [a for a in (_age_days(p.get("created"), now) for p in relevant) if a is not None]
    employers = Counter(p["company"] for p in relevant if p.get("company"))
    demand = {
        "relevant_postings": len(relevant),
        "postings_with_date": len(ages),
        "median_age_days": round(statistics.median(ages), 1) if ages else None,
        "posted_last_7_days": sum(1 for a in ages if a <= 7),
        "posted_last_30_days": sum(1 for a in ages if a <= 30),
        "distinct_employers": len(employers),
        "top_employers": [{"name": n, "postings": c} for n, c in employers.most_common(5)],
    }

    # Compensation (employer-stated annual pay only)
    pay, excluded = [], Counter()
    for p in relevant:
        value, status = salary_midpoint(p, country)
        if status == "ok":
            pay.append(value)
        elif status != "none":
            excluded[status] += 1
    compensation = {
        "currency": CURRENCY_BY_COUNTRY.get(country, "unknown"),
        "period": "year",
        "postings_with_pay": len(pay),
        "disclosure_rate": round(len(pay) / len(relevant), 3),
        "median": None,
        "p25": None,
        "p75": None,
        "excluded": dict(excluded),
    }
    if len(pay) >= 2:
        q1, q2, q3 = statistics.quantiles(pay, n=4, method="inclusive")
        compensation.update(median=round(q2), p25=round(q1), p75=round(q3))
    elif len(pay) == 1:
        compensation["median"] = round(pay[0])

    # Skills, counted once per posting
    skill_counts, display = Counter(), {}
    postings_with_skills = 0
    for p in relevant:
        keys = set()
        for raw in extractions[str(p.get("id"))].get("skills", []):
            if not str(raw).strip():
                continue
            key, shown = canonical_skill(raw)
            display.setdefault(key, shown)
            keys.add(key)
        if keys:
            postings_with_skills += 1
        skill_counts.update(keys)
    ranked = sorted(skill_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:15]
    skills = [
        {"skill": display[k], "postings": c, "share": round(c / len(relevant), 3)}
        for k, c in ranked
    ]

    return {
        "status": "ok",
        "counts": counts,
        "demand": demand,
        "compensation": compensation,
        "skills": skills,
        "postings_with_skills": postings_with_skills,
    }