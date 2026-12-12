from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt

from agent.llm import get_llm
from agent.schemas import ClarityCheck
from agent.state import AgentState

CLARITY_SYSTEM_PROMPT = """You review hiring requests for a job market research tool.

A request is CLEAR if:
- the role maps to one recognisable job family (e.g. "Data Analyst", "Java Developer"), and
- the location is specific enough to search (e.g. a city).

A request is UNCLEAR if:
- the role is generic and could mean very different jobs (e.g. "Engineer" could be software,
  civil or mechanical), or
- the location is ambiguous (e.g. "Texas" could mean the whole state or one city,
  or a place name is shared by several regions).

If the request is unclear, write 1 to 3 short, specific questions that would resolve it.
Do not ask about details that were already provided.
Do not ask about optional details such as seniority unless the role is unusable without it.
If the request is clear, return an empty list of questions."""


def intake(state: AgentState) -> dict:
    """Step 1: clean the request and initialise counters."""
    role = state["role"].strip()
    location = state["location"].strip()
    return {
        "role": role,
        "location": location,
        "broaden_attempts": 0,
        "run_notes": [f"Request received: role='{role}', location='{location}'"],
    }


def check_clarity(state: AgentState) -> dict:
    """Step 2a: ask the LLM whether the request is clear. Fills clarifying_questions."""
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
        # Never crash the run. Record the failure and continue with the request as given.
        # (Only the error type is stored: messages can contain URLs or keys.)
        return {
            "clarifying_questions": [],
            "errors": [f"clarity check failed: {type(exc).__name__}"],
            "run_notes": ["Clarity check failed; assumed the request is clear."],
        }

    if check.is_clear:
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
    """Decision #1 of the assignment: ask the user, or go straight to planning."""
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


def plan_search(state: AgentState) -> dict:
    """Placeholder. The real planning step comes in the next lesson."""
    return {"run_notes": ["plan_search reached (placeholder)."]}