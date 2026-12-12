from typing import TypedDict
from langgraph.graph import StateGraph, START, END


class State(TypedDict):
    role: str
    location: str
    days_back: int
    search_query: str


def clean_input(state: State) -> dict:
    return {
        "role": state["role"].strip().title(),
        "location": state["location"].strip().title(),
    }


def add_date_range(state: State) -> dict:
    return {"days_back": 30}


def build_query(state: State) -> dict:
    query = f"{state['role']} jobs in {state['location']} (last {state['days_back']} days)"
    return {"search_query": query}


builder = StateGraph(State)
builder.add_node("clean_input", clean_input)
builder.add_node("add_date_range", add_date_range)
builder.add_node("build_query", build_query)

builder.add_edge(START, "clean_input")
builder.add_edge("clean_input", "add_date_range")
builder.add_edge("add_date_range", "build_query")
builder.add_edge("build_query", END)

graph = builder.compile()

result = graph.invoke({"role": "  data analyst ", "location": "bangalore"})
print(result)