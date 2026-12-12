from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt, Command


class State(TypedDict):
    role: str
    location: str
    message: str


VAGUE_ROLES = {"engineer", "developer", "manager", "analyst"}


def intake(state: State) -> dict:
    return {
        "role": state["role"].strip().title(),
        "location": state["location"].strip().title(),
    }


def is_request_clear(state: State) -> str:
    if state["role"].lower() in VAGUE_ROLES:
        return "unclear"
    return "clear"


def ask_user(state: State) -> dict:
    # The graph STOPS here and sends this question out.
    # When resumed, "answer" is whatever the user sent back.
    answer = interrupt(
        {"question": f"Which kind of {state['role']} in {state['location']}?"}
    )
    return {"role": answer["role"], "location": answer["location"]}


def plan_search(state: State) -> dict:
    return {"message": f"Planning search for {state['role']} in {state['location']}"}


builder = StateGraph(State)
builder.add_node("intake", intake)
builder.add_node("ask_user", ask_user)
builder.add_node("plan_search", plan_search)

builder.add_edge(START, "intake")
builder.add_conditional_edges(
    "intake",
    is_request_clear,
    {"clear": "plan_search", "unclear": "ask_user"},
)
builder.add_edge("ask_user", "plan_search")  # after the answer, continue
builder.add_edge("plan_search", END)

# The checkpointer is what makes pause/resume possible.
graph = builder.compile(checkpointer=MemorySaver())


# ---- Run 1: ambiguous request, so the graph pauses ----
config = {"configurable": {"thread_id": "run-1"}}

first = graph.invoke({"role": "engineer", "location": "texas"}, config)
print("PAUSED. Question:", first["__interrupt__"][0].value["question"])
print("Next step waiting:", graph.get_state(config).next)

# ---- Resume the SAME run with the user's answer ----
final = graph.invoke(
    Command(resume={"role": "Software Engineer", "location": "Texas"}),
    config,
)
print("RESUMED. Final:", final)

# ---- Run 2: clear request, so no pause (different thread_id) ----
config2 = {"configurable": {"thread_id": "run-2"}}
print("CLEAR REQUEST:", graph.invoke({"role": "data analyst", "location": "bangalore"}, config2))