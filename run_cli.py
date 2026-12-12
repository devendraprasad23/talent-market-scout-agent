import uuid

from langgraph.types import Command

from agent.graph import build_graph


def run(role: str, location: str) -> dict:
    graph = build_graph()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}

    result = graph.invoke({"role": role, "location": location}, config)

    # While the graph is paused, collect answers and resume the same run.
    while "__interrupt__" in result:
        questions = result["__interrupt__"][0].value["questions"]
        print("\nThe agent needs more information:")
        answers = [input(f"  {q}\n  > ") for q in questions]
        result = graph.invoke(Command(resume=answers), config)

    return result


if __name__ == "__main__":
    role = input("Role: ").strip()
    location = input("Location: ").strip()
    final_state = run(role, location)

    print("\n--- Run notes ---")
    for note in final_state.get("run_notes", []):
        print(" -", note)
    if final_state.get("errors"):
        print("--- Errors ---")
        for err in final_state["errors"]:
            print(" -", err)