from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph, START, END

from agent.nodes import intake, check_clarity, route_after_clarity, ask_user, plan_search
from agent.state import AgentState


def build_graph():
    builder = StateGraph(AgentState)

    builder.add_node("intake", intake)
    builder.add_node("check_clarity", check_clarity)
    builder.add_node("ask_user", ask_user)
    builder.add_node("plan_search", plan_search)

    builder.add_edge(START, "intake")
    builder.add_edge("intake", "check_clarity")
    builder.add_conditional_edges(
        "check_clarity",
        route_after_clarity,
        {"ask_user": "ask_user", "plan_search": "plan_search"},
    )
    builder.add_edge("ask_user", "plan_search")
    builder.add_edge("plan_search", END)

    return builder.compile(checkpointer=MemorySaver())