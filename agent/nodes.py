import json
import time

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt

from agent.analysis import compute_stats, title_matches
from agent.brief import build_brief
from agent.llm import get_llm
from agent.schemas import BatchExtraction, ClarityCheck, TitleList
from agent.state import AgentState, SearchPlan
from agent.tools import search_jobs

MIN_POSTINGS = 30  # below this, we try to broaden the search
MAX_BROADEN = 2  # the assignment's retry limit for thin results
MAX_API_RETRIES = 2  # re-run an unchanged search that failed only because the API errored
MAX_PAGES_PER_TITLE = 5  # 5 pages x 50 = at most 250 postings per title

BATCH_SIZE = 25
DESCRIPTION_CHARS = 600
EXTRACT_ATTEMPTS = 3

CLARITY_SYSTEM_PROMPT = """You review hiring requests for a job market research tool.

Classify the request with issue_type:
- "generic_role": the role is generic and could mean very different jobs
  (e.g. "Engineer" could be software, civil or mechanical).
- "ambiguous_location": the location could mean several places or scopes
  (e.g. "Texas" could mean the whole state or one city, or a place name is shared
  by several regions).
- "missing_input": the role or the location is empty.
- "none": everything else. This includes roles that are rare, niche or unusual for the
  location (for example "Underwater Welder" in an inland city). Whether such jobs
  exist is something the search will find out. Never question whether a role suits a
  location, and never suggest a different location.

If issue_type is not "none", write 1 to 3 short, specific questions that would resolve it.
Do not ask about details that were already provided.
Ask one question per unclear item. If only the role is unclear, ask exactly one question.
Do not ask about optional details such as seniority.
If issue_type is "none", return an empty list of questions."""

PLAN_SYSTEM_PROMPT = """You turn a hiring request into a job search plan.
Use the user's clarifying answers to resolve any ambiguity in the role or location.

Fields:
- title_variants: 2 to 4 realistic job titles employers use for this role. Put the main title first.
- where: the most specific location the user gave (a city if known).
- country: two-letter lowercase country code for the search (e.g. "in" India, "us" United States, "gb" United Kingdom).
- max_days_old: 30
- target_postings: 200"""

FETCH_SYSTEM_PROMPT = """You collect job postings using the search_jobs tool.
Call search_jobs once for each title variant in the search plan. Use the plan's
location and country. Do not write a text answer; only call the tool."""

BROADEN_SYSTEM_PROMPT = """A job search returned too few postings. Suggest 2 to 3 broader
or closely related job titles that employers use for similar work.
Do not repeat any title that was already searched."""

EXTRACT_SYSTEM_PROMPT = """You extract facts from job postings for a labour-market report.

Return exactly one item per posting in the input.
- id: copy the posting id exactly.
- relevant: judge by the job title first. True if the title is the target role or one of the
  searched title variants, allowing a seniority level, team or industry prefix or suffix
  (e.g. "Senior X", "X - Finance"). False if the title names a different job family, even
  when the description mentions similar tools or tasks.
- skills: the technical skills, tools, technologies and certifications that the posting
  text explicitly names. Use short standard names (e.g. "SQL", "Power BI", "PostgreSQL").
  Ignore generic soft skills. Never add a skill that is not written in the text. If the
  text names none, return an empty list.
Use only the text provided. Do not use outside knowledge about the employer."""


# ---------------------------------------------------------------- step 1
def intake(state: AgentState) -> dict:
    """Step 1: clean the request and initialise counters."""
    role = state["role"].strip()
    location = state["location"].strip()
    return {
        "role": role,
        "location": location,
        "broaden_attempts": 0,
        "api_retries": 0,
        "last_fetch_api_failed": False,
        "run_notes": [f"Request received: role='{role}', location='{location}'"],
    }


# ---------------------------------------------------------------- step 2
def check_clarity(state: AgentState) -> dict:
    """Step 2a: ask the LLM whether the request is clear."""
    llm = get_llm().with_structured_output(ClarityCheck)
    request_text = (
        f"Role: {state['role']}\n"
        f"Location: {state['location']}\n"
        f"Seniority: {state.get('seniority') or 'not given'}\n"
        f"Work mode: {state.get('work_mode') or 'not given'}"
    )
    try:
        check = llm.invoke(
            [SystemMessage(content=CLARITY_SYSTEM_PROMPT), HumanMessage(content=request_text)]
        )
    except Exception as exc:
        return {
            "clarifying_questions": [],
            "errors": [f"clarity check failed: {type(exc).__name__}"],
            "run_notes": ["Clarity check failed; assumed the request is clear."],
        }

    if check.issue_type == "none":
        return {
            "clarifying_questions": [],
            "run_notes": [f"Request judged clear: {check.reason}"],
        }

    questions = [q.strip() for q in check.questions if q.strip()][:3]
    if not questions:
        return {
            "clarifying_questions": [],
            "run_notes": ["Request judged unclear but no questions were given; continuing."],
        }
    return {
        "clarifying_questions": questions,
        "run_notes": [f"Request judged unclear: {check.reason}"],
    }


def route_after_clarity(state: AgentState) -> str:
    """Decision #1: ask the user, or go straight to planning."""
    if state.get("clarifying_questions"):
        return "ask_user"
    return "plan_search"


def ask_user(state: AgentState) -> dict:
    """Step 2b: pause the graph, show the questions, resume with the answers."""
    questions = state["clarifying_questions"]
    # Nothing with side effects may happen before interrupt(): on resume,
    # this function runs again from the top.
    answers = interrupt({"questions": questions})
    return {
        "clarifying_answers": dict(zip(questions, answers)),
        "run_notes": [f"Asked {len(questions)} clarifying question(s); answers received."],
    }


# ---------------------------------------------------------------- step 3
def plan_search(state: AgentState) -> dict:
    """Step 3a: turn the request and the user's answers into a SearchPlan."""
    lines = [f"Role: {state['role']}", f"Location: {state['location']}"]
    if state.get("seniority"):
        lines.append(f"Seniority: {state['seniority']}")
    if state.get("work_mode"):
        lines.append(f"Work mode: {state['work_mode']}")
    for question, answer in (state.get("clarifying_answers") or {}).items():
        lines.append(f"Clarifying question: {question}\nUser's answer: {answer}")

    try:
        plan = get_llm().with_structured_output(SearchPlan).invoke(
            [SystemMessage(content=PLAN_SYSTEM_PROMPT), HumanMessage(content="\n".join(lines))]
        )
        notes = ["Search plan created by the LLM."]
        errors = []
    except Exception as exc:
        plan = SearchPlan(title_variants=[state["role"]], where=state["location"], country="in")
        notes = ["Planning failed; assumed the plain request and country 'in' (India)."]
        errors = [f"plan_search failed: {type(exc).__name__}"]

    # Clean up whatever the model returned instead of trusting it blindly.
    titles = [t.strip() for t in plan.title_variants if t.strip()][:4] or [state["role"]]
    clean = {
        "title_variants": titles,
        "where": plan.where.strip() or state["location"],
        "country": (plan.country.strip().lower() or "in")[:2],
        "max_days_old": min(max(plan.max_days_old, 7), 180),
        "target_postings": 200,
    }
    notes.append(
        f"Plan: titles={clean['title_variants']}, where='{clean['where']}', "
        f"country='{clean['country']}', last {clean['max_days_old']} days."
    )
    return {"search_plan": clean, "run_notes": notes, "errors": errors}


def _norm(text) -> str:
    return " ".join((text or "").lower().split())


def dedupe(postings: list[dict]) -> list[dict]:
    """Remove duplicates by posting id, and by (title, company, location)."""
    seen_ids, seen_keys, unique = set(), set(), []
    for p in postings:
        key = (_norm(p.get("title")), _norm(p.get("company")), _norm(p.get("location")))
        if (p.get("id") and p["id"] in seen_ids) or key in seen_keys:
            continue
        if p.get("id"):
            seen_ids.add(p["id"])
        seen_keys.add(key)
        unique.append(p)
    return unique


def fetch_postings(state: AgentState) -> dict:
    """Step 3b: the model chooses tool arguments; our code runs and paginates."""
    plan = state["search_plan"]
    notes, errors = [], []

    retries = state.get("api_retries", 0)
    if retries:
        time.sleep(10 * retries)  # give the API time to recover before trying again

    # 1. The model decides how to call the tool (one call per title variant).
    calls = []
    try:
        ai_msg = get_llm().bind_tools([search_jobs]).invoke(
            [
                SystemMessage(content=FETCH_SYSTEM_PROMPT),
                HumanMessage(content=json.dumps(plan)),
            ]
        )
        for call in ai_msg.tool_calls:
            if call["name"] == "search_jobs":
                args = call["args"]
                calls.append(
                    {
                        "what": args.get("what") or plan["title_variants"][0],
                        "where": args.get("where") or plan["where"],
                        "country": (args.get("country") or plan["country"]).lower(),
                    }
                )
    except Exception as exc:
        errors.append(f"fetch planning failed: {type(exc).__name__}")

    if not calls:
        calls = [
            {"what": t, "where": plan["where"], "country": plan["country"]}
            for t in plan["title_variants"]
        ]
        notes.append("Model made no usable tool calls; used the search plan directly.")

    # 2. Our code runs the tool, page by page. The date window comes from the
    #    plan (not the model) so that broadening is reliable.
    per_title_target = max(50, plan["target_postings"] // len(calls))
    fetched = []
    api_failures = 0
    for args in calls:
        collected = 0
        for page in range(1, MAX_PAGES_PER_TITLE + 1):
            try:
                result = search_jobs.invoke(
                    {**args, "max_days_old": plan["max_days_old"], "page": page}
                )
            except Exception as exc:
                errors.append(f"search_jobs call invalid: {type(exc).__name__}")
                break
            if result.get("error"):
                api_failures += 1
                errors.append(f"search_jobs failed on page {page}: {result['error']}")
                break
            jobs = result["jobs"]
            fetched.extend(jobs)
            collected += len(jobs)
            if not jobs or collected >= per_title_target or collected >= result["total_count"]:
                break

    # A pass where every call failed is an API problem, not a thin market.
    all_failed = api_failures > 0 and not fetched
    if all_failed:
        if retries < MAX_API_RETRIES:
            notes.append(
                f"All search calls failed in this pass ({api_failures} API error(s)); "
                f"retrying the same search without broadening "
                f"(retry {retries + 1} of {MAX_API_RETRIES})."
            )
        else:
            notes.append(
                f"All search calls failed in this pass ({api_failures} API error(s)) and the "
                f"{MAX_API_RETRIES} retries are used up; the empty result reflects an API "
                "problem, not a lack of postings."
            )

    # 3. Merge with anything already fetched (matters on retries) and dedupe.
    merged = dedupe((state.get("postings") or []) + fetched)
    notes.append(
        f"Fetched {len(fetched)} postings in this pass; "
        f"{len(merged)} unique postings in total after removing duplicates."
    )
    return {
        "postings": merged,
        "last_fetch_api_failed": all_failed,
        "api_retries": retries + 1 if all_failed else 0,
        "run_notes": notes,
        "errors": errors,
    }


def route_after_fetch(state: AgentState) -> str:
    """Decision #2: enough postings? If not, broaden (at most twice).
    A pass that failed only because the API errored is retried unchanged."""
    if state.get("last_fetch_api_failed") and state.get("api_retries", 0) <= MAX_API_RETRIES:
        return "fetch_postings"
    enough = len(state.get("postings", [])) >= MIN_POSTINGS
    if not enough and state.get("broaden_attempts", 0) < MAX_BROADEN:
        return "broaden_search"
    return "analyse"


def broaden_search(state: AgentState) -> dict:
    """Widen the search: first the date window, then also the job titles."""
    attempt = state.get("broaden_attempts", 0) + 1
    plan = dict(state["search_plan"])
    notes, errors = [], []

    if attempt == 1:
        plan["max_days_old"] = 90
        notes.append("Too few postings. Broadening (attempt 1): date window widened to 90 days.")
    else:
        plan["max_days_old"] = 180
        notes.append("Still too few postings. Broadening (attempt 2): window 180 days, more titles.")
        try:
            result = get_llm().with_structured_output(TitleList).invoke(
                [
                    SystemMessage(content=BROADEN_SYSTEM_PROMPT),
                    HumanMessage(
                        content=f"Role: {state['role']}\n"
                        f"Titles already searched: {plan['title_variants']}"
                    ),
                ]
            )
            existing = {t.lower() for t in plan["title_variants"]}
            extra = [t.strip() for t in result.titles if t.strip() and t.lower() not in existing]
            plan["title_variants"] = plan["title_variants"] + extra[:3]
            notes.append(f"Added related titles: {extra[:3]}")
        except Exception as exc:
            errors.append(f"broaden titles failed: {type(exc).__name__}")

    return {
        "search_plan": plan,
        "broaden_attempts": attempt,
        "api_retries": 0,
        "last_fetch_api_failed": False,
        "run_notes": notes,
        "errors": errors,
    }


# ---------------------------------------------------------------- step 4
def _extract_batch(extractor, target: str, batch: list[dict]):
    """Ask the model to extract facts for one batch. Retries; never raises."""
    payload = [
        {
            "id": str(p.get("id")),
            "title": p.get("title"),
            "company": p.get("company"),
            "description": (p.get("description") or "")[:DESCRIPTION_CHARS],
        }
        for p in batch
    ]
    message = f"Target role: {target}\n\nPostings (JSON):\n{json.dumps(payload)}"
    last_error = "unknown"
    for attempt in range(EXTRACT_ATTEMPTS):
        try:
            result = extractor.invoke(
                [SystemMessage(content=EXTRACT_SYSTEM_PROMPT), HumanMessage(content=message)]
            )
            if result is not None and result.items:
                return result.items, None
            last_error = "empty_output"
        except Exception as exc:
            last_error = type(exc).__name__
        if attempt < EXTRACT_ATTEMPTS - 1:
            time.sleep(3 * (attempt + 1))
    return [], last_error


def analyse(state: AgentState) -> dict:
    """Step 4: Python decides relevance by title; the LLM extracts skills; Python counts."""
    postings = state.get("postings", [])
    plan = state.get("search_plan", {})
    country = plan.get("country", "in")
    variants = plan.get("title_variants", [])
    names = variants[:1]  # relevance is judged against the main title only
    notes, errors = [], []
    n = len(postings)

    if n < MIN_POSTINGS:
        notes.append(
            f"Only {n} postings found (wanted at least {MIN_POSTINGS}) after "
            f"{state.get('broaden_attempts', 0)} broadening attempt(s); "
            "continuing with what was found."
        )

    # Relevance is decided here, in Python, so the same postings give the same count.
    extractions, matching = {}, []
    for p in postings:
        if title_matches(p.get("title"), names):
            matching.append(p)
        else:
            extractions[str(p.get("id"))] = {"relevant": False, "skills": []}

    failed_batches, batches = 0, []
    if matching:
        target = (
            f"{state['role']} (searched as: {', '.join(variants)}); "
            f"location: {plan.get('where', state['location'])}"
        )
        extractor = get_llm().with_structured_output(BatchExtraction)
        batches = [matching[i : i + BATCH_SIZE] for i in range(0, len(matching), BATCH_SIZE)]
        for number, batch in enumerate(batches, start=1):
            items, error = _extract_batch(extractor, target, batch)
            if error:
                failed_batches += 1
                errors.append(f"analysis batch {number} failed: {error}")
                continue
            valid_ids = {str(p.get("id")) for p in batch}
            for item in items:
                if str(item.id) in valid_ids:  # ignore ids the model made up
                    extractions[str(item.id)] = {"relevant": True, "skills": item.skills}

    # A title match always counts as relevant, even if the model returned nothing for that
    # posting; such postings just have no skills read.
    missing = 0
    for p in matching:
        pid = str(p.get("id"))
        if pid not in extractions:
            extractions[pid] = {"relevant": True, "skills": []}
            missing += 1

    stats = compute_stats(postings, extractions, country)
    c = stats["counts"]
    notes.append(
        f"Relevance rule: a posting counts as relevant if its title contains all the words "
        f"of the main searched title {names}. {c['relevant']} of {c['fetched']} postings "
        f"matched. Postings found through the other title variants {variants[1:]} were "
        f"fetched but are not counted as relevant. Skills were extracted from the matches "
        f"in {len(batches)} batch(es)."
    )
    if missing:
        notes.append(
            f"Skills could not be read for {missing} of {len(matching)} matching posting(s) "
            f"({failed_batches} batch(es) failed after {EXTRACT_ATTEMPTS} attempts; "
            "otherwise the model left them out). They still count as relevant."
        )
    if stats["status"] == "ok":
        comp = stats["compensation"]
        notes.append(
            f"Salaries are treated as annual amounts in {comp['currency']} "
            f"(currency inferred from country code '{country}')."
        )
        if comp["excluded"]:
            notes.append(f"Excluded from salary statistics: {comp['excluded']}.")
        avg_len = round(sum(len(p.get("description") or "") for p in postings) / n)
        notes.append(
            f"Skills were read from descriptions averaging {avg_len} characters, "
            "so skill counts may undercount."
        )
    return {"merged_analysis": stats, "run_notes": notes, "errors": errors}


# ---------------------------------------------------------------- step 5
def write_brief(state: AgentState) -> dict:
    """Step 5: Python builds the facts and the structure; the LLM only writes the wording."""
    brief, notes = build_brief(state, get_llm())
    return {"brief": brief.model_dump(), "run_notes": notes}