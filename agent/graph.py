from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph, START, END

from agent.nodes import (
    intake,
    check_clarity,
    route_after_clarity,
    ask_user,
    plan_search,
    fetch_postings,
    route_after_fetch,
    broaden_search,
    analyse,
    write_brief,
)
from agent.state import AgentState


def build_graph():
    builder = StateGraph(AgentState)

    builder.add_node("intake", intake)
    builder.add_node("check_clarity", check_clarity)
    builder.add_node("ask_user", ask_user)
    builder.add_node("plan_search", plan_search)
    builder.add_node("fetch_postings", fetch_postings)
    builder.add_node("broaden_search", broaden_search)
    builder.add_node("analyse", analyse)
    builder.add_node("write_brief", write_brief)

    builder.add_edge(START, "intake")
    builder.add_edge("intake", "check_clarity")
    builder.add_conditional_edges(
        "check_clarity",
        route_after_clarity,
        {"ask_user": "ask_user", "plan_search": "plan_search"},
    )
    builder.add_edge("ask_user", "plan_search")
    builder.add_edge("plan_search", "fetch_postings")
    builder.add_conditional_edges(
        "fetch_postings",
        route_after_fetch,
        {
            "fetch_postings": "fetch_postings",
            "broaden_search": "broaden_search",
            "analyse": "analyse",
        },
    )
    builder.add_edge("broaden_search", "fetch_postings")
    builder.add_edge("analyse", "write_brief")
    builder.add_edge("write_brief", END)

    return builder.compile(checkpointer=MemorySaver())