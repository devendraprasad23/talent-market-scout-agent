from typing import TypedDict
from langgraph.graph import StateGraph, START, END


class State(TypedDict):
    role: str
    location: str
    message: str


# Roles that are too general to search for
VAGUE_ROLES = {"engineer", "developer", "manager", "analyst"}


def intake(state: State) -> dict:
    return {
        "role": state["role"].strip().title(),
        "location": state["location"].strip().title(),
    }


# The decision function: returns a label, "clear" or "unclear"
def is_request_clear(state: State) -> str:
    if state["role"].lower() in VAGUE_ROLES:
        return "unclear"
    return "clear"


def ask_user(state: State) -> dict:
    return {
        "message": f"Request is unclear: which kind of {state['role']} in {state['location']}?"
    }


def plan_search(state: State) -> dict:
    return {"message": f"Planning search for {state['role']} in {state['location']}"}


builder = StateGraph(State)
builder.add_node("intake", intake)
builder.add_node("ask_user", ask_user)
builder.add_node("plan_search", plan_search)

builder.add_edge(START, "intake")

# The new part: after "intake", call is_request_clear and
# go to whichever step matches the label it returns.
builder.add_conditional_edges(
    "intake",
    is_request_clear,
    {
        "clear": "plan_search",
        "unclear": "ask_user",
    },
)

builder.add_edge("ask_user", END)
builder.add_edge("plan_search", END)

graph = builder.compile()

print(graph.invoke({"role": "data analyst", "location": "bangalore"}))
print(graph.invoke({"role": "engineer", "location": "texas"}))