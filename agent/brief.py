import json
import re
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage

from agent.schemas import (
    BriefNarrative,
    HiringOutlook,
    Insight,
    MarketBrief,
    QuestionAnswer,
    Recommendations,
    RunNotes,
    SalaryBand,
)

# Thresholds. Each one must be justified in the write-up.
HIGH_MIN = 30  # postings behind an insight for "High" confidence
MEDIUM_MIN = 10  # postings behind an insight for "Medium" confidence
THIN_MARKET = 10  # fewer matching postings (per 30 days) than this: scarce or niche
COMPETITIVE_MIN = 30
VERY_HIGH_DEMAND = 100
MIN_PAY_FOR_BAND = 3
MIN_SKILL_POSTINGS = 2
CAP_SHARE = 0.9  # fetching at least this share of the target means the search hit its limit

# Phrases that appear when the model reads field names out loud.
BANNED_PHRASES = [
    "share stating pay",
    "salary per year middle",
    "middle range low",
    "middle range high",
    "hiring outlook label",
    "median age days",
    "window days",
    "pay percent",
]

_ORDER = ["Low", "Medium", "High"]

NARRATIVE_SYSTEM_PROMPT = """You write short text for a labour-market brief that a customer
success manager will hand to a client.

Use ONLY the facts provided. Copy numbers exactly as given. Never round, convert units
(for example to lakh or thousands), estimate, or add a number that is not in the facts.
Do not mention anything the facts do not cover (for example how many candidates exist).

summary: 2 to 3 sentences about the market for this role and location. Write in plain
English and never write field names. Write percentages like "8%" and pay like "USD 122,400
to 192,800 per year". Mention only the number of relevant postings, the number of distinct
employers, how many postings state pay, and the pay range.

outlook_reason: exactly one sentence explaining the given hiring_outlook_label. Use only
the number of matching postings per 30 days and the number of distinct employers, written
as plain English (for example "178 matching postings per 30 days"). Never write field
names or words joined with underscores. Do not mention any other measure (such as posting
age). Meaning of the labels:
- Favourable: modest demand, little competition for talent.
- Competitive: many employers hiring for the same profile.
- Hard to fill: very high demand, or very few postings."""


def confidence_for(n: int, cap: str = "High") -> str:
    level = "High" if n >= HIGH_MIN else "Medium" if n >= MEDIUM_MIN else "Low"
    return _ORDER[min(_ORDER.index(level), _ORDER.index(cap))]


def decide_outlook(stats: dict, window: int = 30) -> str:
    """Rule-based outlook from matching postings per 30 days, so the window length
    does not change the answer."""
    n = stats["counts"]["relevant"]
    monthly = n * 30 / max(window, 1)
    if monthly < THIN_MARKET:
        return "Hard to fill"
    if monthly < COMPETITIVE_MIN:
        return "Favourable"
    if monthly < VERY_HIGH_DEMAND:
        return "Competitive"
    return "Hard to fill"


def salary_band(stats: dict):
    if stats["status"] != "ok":
        return None
    comp = stats["compensation"]
    if (
        comp["postings_with_pay"] >= MIN_PAY_FOR_BAND
        and comp["p25"] is not None
        and comp["p75"] is not None
    ):
        return SalaryBand(
            currency=comp["currency"],
            period=comp["period"],
            low=comp["p25"],
            high=comp["p75"],
            postings_with_pay=comp["postings_with_pay"],
        )
    return None


def build_insights(stats: dict, window: int) -> list[Insight]:
    c = stats["counts"]
    if stats["status"] != "ok":
        return [
            Insight(
                text=f"No postings matching the role title were found ({c['fetched']} postings "
                "fetched), so the market cannot be sized.",
                confidence="Low",
                postings=0,
            )
        ]

    n = c["relevant"]
    d, comp = stats["demand"], stats["compensation"]
    pay = comp["postings_with_pay"]
    out = [
        Insight(
            text=f"{n} postings matching the role title were found in the last {window} days, "
            f"from {d['distinct_employers']} different employers.",
            confidence=confidence_for(n),
            postings=n,
        )
    ]
    if d["postings_with_date"]:
        out.append(
            Insight(
                text=f"The typical matching posting is {d['median_age_days']} days old, and "
                f"{d['posted_last_7_days']} of {d['postings_with_date']} dated postings are "
                "from the last 7 days.",
                confidence=confidence_for(d["postings_with_date"]),
                postings=d["postings_with_date"],
            )
        )
    if d["top_employers"]:
        top = d["top_employers"][0]
        share = round(100 * top["postings"] / n)
        out.append(
            Insight(
                text=f"The most active employer, {top['name']}, has {top['postings']} postings "
                f"({share}% of matches).",
                confidence=confidence_for(n),
                postings=n,
            )
        )

    pct = round(100 * pay / n)
    if pay == 0:
        pay_text = f"None of the {n} matching postings state pay."
    else:
        pay_text = f"Only {pay} of {n} matching postings ({pct}%) state pay."
    out.append(Insight(text=pay_text, confidence=confidence_for(n), postings=n))

    if pay >= MIN_PAY_FOR_BAND:
        out.append(
            Insight(
                text=f"Among the {pay} postings that state pay, the median is "
                f"{comp['currency']} {comp['median']:,} per year and the middle 50% range from "
                f"{comp['p25']:,} to {comp['p75']:,}.",
                confidence=confidence_for(pay),
                postings=pay,
            )
        )
    elif pay > 0:
        out.append(
            Insight(
                text=f"Only {pay} postings state pay, too few to give a reliable salary range.",
                confidence=confidence_for(pay),
                postings=pay,
            )
        )

    with_skills = stats["postings_with_skills"]
    top_skills = [s for s in stats["skills"] if s["postings"] >= MIN_SKILL_POSTINGS][:3]
    if with_skills == 0:
        skill_text = "No skills were named in the available posting excerpts."
    else:
        skill_text = (
            f"Skills are named in only {with_skills} of {n} matching postings because Adzuna "
            "provides short description excerpts, so counts understate demand."
        )
        if top_skills:
            listing = ", ".join(f"{s['skill']} ({s['postings']})" for s in top_skills)
            skill_text += f" Most named: {listing}."
        else:
            skill_text += " No skill appears in more than one posting."
    out.append(
        Insight(
            text=skill_text,
            confidence=confidence_for(with_skills, cap="Medium"),
            postings=with_skills,
        )
    )
    return out


def build_recommendations(stats: dict, title: str) -> Recommendations:
    if stats["status"] != "ok":
        return Recommendations(
            job_title=title,
            basis="No matching postings were found, so no salary band or skills can be recommended.",
        )
    comp = stats["compensation"]
    pay = comp["postings_with_pay"]
    band = salary_band(stats)
    skills = [s["skill"] for s in stats["skills"] if s["postings"] >= MIN_SKILL_POSTINGS][:5]

    parts = ["The job title is the main title that was searched."]
    if band:
        low_note = " Treat it as low confidence." if pay < MEDIUM_MIN else ""
        parts.append(
            f"The salary band is the middle 50% of the {pay} postings that state pay.{low_note}"
        )
    elif pay == 0:
        parts.append("No matching posting states pay, so no salary band is suggested.")
    else:
        parts.append(f"Only {pay} postings state pay, too few for a salary band.")
    if skills:
        parts.append(
            f"Skills are those named in at least {MIN_SKILL_POSTINGS} postings; excerpts are "
            "short, so this understates demand."
        )
    else:
        parts.append(f"No skill was named in at least {MIN_SKILL_POSTINGS} postings.")
    return Recommendations(
        job_title=title, salary_band=band, top_skills=skills, basis=" ".join(parts)
    )


def build_facts(state: dict, stats: dict, label: str, window: int, title: str, loc: str) -> dict:
    c = stats["counts"]
    facts = {
        "role": title,
        "location": loc,
        "window_days": window,
        "broadening_attempts": state.get("broaden_attempts", 0),
        "postings_fetched": c["fetched"],
        "relevant_postings": c["relevant"],
        "hiring_outlook_label": label,
    }
    if stats["status"] == "ok":
        d, comp = stats["demand"], stats["compensation"]
        n = c["relevant"]
        facts.update(
            distinct_employers=d["distinct_employers"],
            median_age_days=d["median_age_days"],
            posted_last_7_days=d["posted_last_7_days"],
            matching_postings_per_30_days=round(n * 30 / max(window, 1)),
            postings_stating_pay=comp["postings_with_pay"],
            share_stating_pay_percent=round(100 * comp["postings_with_pay"] / n),
            currency=comp["currency"],
        )
        band = salary_band(stats)
        if band:
            facts["salary_per_year_middle_range_low"] = band.low
            facts["salary_per_year_middle_range_high"] = band.high
        facts["most_named_skills"] = [
            {"skill": s["skill"], "postings": s["postings"]}
            for s in stats["skills"]
            if s["postings"] >= MIN_SKILL_POSTINGS
        ][:3]
    return facts


def fallback_summary(state: dict, stats: dict, title: str, window: int, loc: str) -> str:
    if stats["status"] != "ok":
        return (
            f"No postings matching '{title}' were found in {loc} in the last {window} days "
            f"after {state.get('broaden_attempts', 0)} broadening attempt(s). "
            "There is not enough evidence to describe this market."
        )
    n = stats["counts"]["relevant"]
    d, comp = stats["demand"], stats["compensation"]
    pay = comp["postings_with_pay"]
    first = (
        f"{n} postings matching '{title}' were found in {loc} over the last {window} days, "
        f"from {d['distinct_employers']} employers."
    )
    band = salary_band(stats)
    if band:
        second = (
            f"Only {pay} postings state pay; their middle 50% range is "
            f"{band.currency} {band.low:,} to {band.high:,} per year."
        )
    else:
        second = f"Only {pay} of {n} postings state pay, too few to give a salary range."
    return f"{first} {second}"


def fallback_reason(label: str, stats: dict, window: int = 30) -> str:
    n = stats["counts"]["relevant"]
    monthly = round(n * 30 / max(window, 1))
    if monthly < THIN_MARKET:
        found = "No matching postings were" if n == 0 else f"Only {n} matching postings were"
        return (
            f"{found} found over {window} days (about {monthly} per 30 days), which suggests "
            "a scarce or niche role or little hiring activity; the evidence is thin."
        )
    employers = stats["demand"]["distinct_employers"]
    base = (
        f"{n} matching postings over {window} days (about {monthly} per 30 days) "
        f"from {employers} employers"
    )
    if label == "Favourable":
        return f"{base} suggest modest demand and little competition for talent."
    if label == "Competitive":
        return f"{base} show many employers hiring for the same profile."
    return f"{base} indicate very high demand."


_NUMBER = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")


def _numbers(text: str) -> set:
    return {m.replace(",", "") for m in _NUMBER.findall(text)}


def narrative_problem(narr: BriefNarrative, allowed: set):
    """Return a description of what is wrong with the LLM text, or None if it is fine."""
    text = narr.summary + " " + narr.outlook_reason
    extra = _numbers(text) - allowed
    if extra:
        return f"numbers not found in the facts: {sorted(extra)}"
    if "_" in text or any(p in text.lower() for p in BANNED_PHRASES):
        return "the text contains a raw field name"
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", narr.summary.strip()) if s]
    if not 2 <= len(sentences) <= 3:
        return "the summary is not 2 to 3 sentences"
    reason = narr.outlook_reason.strip()
    if not reason or "\n" in reason or len(reason) > 300:
        return "the outlook reason is not one line"
    return None


def build_brief(state: dict, llm):
    stats = state["merged_analysis"]
    plan = state.get("search_plan", {})
    window = plan.get("max_days_old", 30)
    target = plan.get("target_postings", 200)
    title = (plan.get("title_variants") or [state["role"]])[0]
    loc = plan.get("where") or state["location"]
    label = decide_outlook(stats, window)
    capped = stats["counts"]["fetched"] >= CAP_SHARE * target

    insights = build_insights(stats, window)
    recs = build_recommendations(stats, title)
    facts = build_facts(state, stats, label, window, title, loc)
    allowed = _numbers(json.dumps(facts))

    summary = fallback_summary(state, stats, title, window, loc)
    reason = fallback_reason(label, stats, window)

    # With no matching postings there is nothing for the LLM to describe,
    # so the fixed wording is used and no LLM call is made.
    use_llm = stats["status"] == "ok"
    problem = "no attempt was made"
    for _ in range(2 if use_llm else 0):
        try:
            narr = llm.with_structured_output(BriefNarrative).invoke(
                [
                    SystemMessage(content=NARRATIVE_SYSTEM_PROMPT),
                    HumanMessage(content=json.dumps(facts)),
                ]
            )
        except Exception as exc:
            problem = f"the LLM call failed ({type(exc).__name__})"
            continue
        if narr is None:
            problem = "the LLM returned nothing"
            continue
        problem = narrative_problem(narr, allowed)
        if problem is None:
            summary, reason = narr.summary.strip(), narr.outlook_reason.strip()
            break

    if not use_llm:
        narrative_note = (
            "No matching postings were found, so the summary and outlook reason use fixed "
            "wording and no LLM text."
        )
    elif problem is None:
        narrative_note = (
            "The summary and outlook reason were written by the LLM and checked: every number "
            "in them appears in the computed statistics."
        )
    else:
        narrative_note = (
            f"The summary and outlook reason use a fixed template because the LLM text was "
            f"rejected ({problem})."
        )

    c = stats["counts"]
    cap_note = []
    if capped:
        summary = (
            f"{summary} The search stopped at about {target} postings, so these counts are "
            "lower bounds on the true market size."
        )
        cap_note = [
            f"The search is limited to about {target} postings ({c['fetched']} were fetched), "
            "so counts of postings and employers are lower bounds and the true market is "
            "likely larger."
        ]

    questions = [
        QuestionAnswer(question=q, answer=a)
        for q, a in (state.get("clarifying_answers") or {}).items()
    ]
    notes = (
        list(state.get("run_notes", []))
        + [narrative_note]
        + cap_note
        + [
            f"Hiring outlook is a rule-based estimate from matching postings per 30 days "
            f"(under {THIN_MARKET}: Hard to fill; {THIN_MARKET} to {COMPETITIVE_MIN - 1}: "
            f"Favourable; {COMPETITIVE_MIN} to {VERY_HIGH_DEMAND - 1}: Competitive; "
            f"{VERY_HIGH_DEMAND} or more: Hard to fill). No talent-supply data was used.",
            f"Confidence tags: High means {HIGH_MIN} or more postings behind the insight, Medium "
            f"{MEDIUM_MIN} to {HIGH_MIN - 1}, Low fewer than {MEDIUM_MIN}. Skill insights are "
            "capped at Medium.",
            "The same job posted in several cities counts once per city. "
            "All postings come from Adzuna and cover only part of the market.",
        ]
    )
    brief = MarketBrief(
        role=title,
        location=loc,
        summary=summary,
        insights=insights,
        recommendations=recs,
        hiring_outlook=HiringOutlook(outlook=label, reason=reason),
        run_notes=RunNotes(
            questions_and_answers=questions,
            postings_fetched=c["fetched"],
            postings_analysed=c["analysed"],
            postings_relevant=c["relevant"],
            notes=notes,
        ),
    )
    return brief, [narrative_note] + cap_note


def render_markdown(brief: MarketBrief) -> str:
    r, rn = brief.recommendations, brief.run_notes
    lines = [
        f"# Talent market brief: {brief.role}, {brief.location}",
        "",
        "## Summary",
        brief.summary,
        "",
        "## Insights",
    ]
    for i in brief.insights:
        lines.append(f"- **{i.confidence}** ({i.postings} postings): {i.text}")
    lines += ["", "## Recommendations", f"- **Suggested job title:** {r.job_title}"]
    if r.salary_band:
        b = r.salary_band
        lines.append(
            f"- **Salary band:** {b.currency} {b.low:,} to {b.high:,} per {b.period} "
            f"(middle 50% of {b.postings_with_pay} postings that state pay)"
        )
    else:
        lines.append("- **Salary band:** not enough postings state pay to suggest one")
    skills = ", ".join(r.top_skills) if r.top_skills else "not enough evidence in the postings"
    lines.append(f"- **Skills to lead with:** {skills}")
    lines.append(f"- **Basis:** {r.basis}")
    lines += [
        "",
        f"## Hiring outlook: {brief.hiring_outlook.outlook}",
        brief.hiring_outlook.reason,
        "",
        "## Run notes",
        "",
    ]
    if rn.questions_and_answers:
        lines.append("**Questions asked and answers given**")
        lines.append("")
        for qa in rn.questions_and_answers:
            lines.append(f"- Q: {qa.question} A: {qa.answer}")
    else:
        lines.append("**Questions asked:** none (the request was clear)")
    lines += [
        "",
        f"**Postings:** {rn.postings_fetched} fetched, {rn.postings_analysed} analysed, "
        f"{rn.postings_relevant} relevant",
        "",
        "**Notes and assumptions**",
        "",
    ]
    lines += [f"- {n}" for n in rn.notes]
    return "\n".join(lines) + "\n"


def save_brief(brief: MarketBrief, folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "brief.json").write_text(brief.model_dump_json(indent=2), encoding="utf-8")
    (folder / "brief.md").write_text(render_markdown(brief), encoding="utf-8")
    return folder