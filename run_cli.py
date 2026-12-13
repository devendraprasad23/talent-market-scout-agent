import re
import uuid
from pathlib import Path

from langgraph.types import Command

from agent.brief import render_markdown, save_brief
from agent.graph import build_graph
from agent.schemas import MarketBrief


def ask(prompt: str) -> str:
    """Keep asking until the user types something (empty input is an input error)."""
    value = ""
    while not value:
        value = input(prompt).strip()
    return value


def run(role: str, location: str) -> dict:
    graph = build_graph()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}

    result = graph.invoke({"role": role, "location": location}, config)

    # While the graph is paused, collect answers and resume the same run.
    while "__interrupt__" in result:
        questions = result["__interrupt__"][0].value["questions"]
        print("\nThe agent needs more information:")
        answers = [ask(f"  {q}\n  > ") for q in questions]
        result = graph.invoke(Command(resume=answers), config)

    return result


if __name__ == "__main__":
    role = ask("Role: ")
    location = ask("Location: ")
    final_state = run(role, location)

    if final_state.get("brief"):
        brief = MarketBrief.model_validate(final_state["brief"])
        slug = re.sub(r"[^a-z0-9]+", "-", f"{role}-{location}".lower()).strip("-")
        folder = save_brief(brief, Path("output") / slug)
        print("\n" + render_markdown(brief))
        print(f"Saved to {folder / 'brief.json'} and {folder / 'brief.md'}")

    if final_state.get("errors"):
        print("--- Errors ---")
        for err in final_state["errors"]:
            print(" -", err)