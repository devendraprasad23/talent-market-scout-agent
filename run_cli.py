import uuid

from langgraph.types import Command

from agent.graph import build_graph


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


def print_analysis(a: dict) -> None:
    print("\n--- Analysis ---")
    c = a["counts"]
    print(
        f"Fetched {c['fetched']} | analysed {c['analysed']} | "
        f"relevant {c['relevant']} | not analysed {c['unanalysed']}"
    )
    if a["status"] != "ok":
        print("Insufficient data: no relevant postings were found.")
        return

    d = a["demand"]
    print(
        f"Recency: median age {d['median_age_days']} days, "
        f"{d['posted_last_7_days']} in last 7 days, {d['posted_last_30_days']} in last 30 days"
    )
    print("Top employers:", ", ".join(f"{e['name']} ({e['postings']})" for e in d["top_employers"]))

    comp = a["compensation"]
    print(
        f"Pay disclosed: {comp['postings_with_pay']} postings "
        f"({comp['disclosure_rate']:.0%} of relevant)"
    )
    if comp["median"] is None:
        print("No usable salary data.")
    else:
        print(
            f"Salary per year ({comp['currency']}): median {comp['median']:,}"
            + (f", middle 50% {comp['p25']:,} to {comp['p75']:,}" if comp["p25"] else "")
        )

    print(
        f"Top skills (named in {a['postings_with_skills']} of "
        f"{a['counts']['relevant']} relevant postings):"
    )
    for s in a["skills"][:10]:
        print(f"  {s['skill']}: {s['postings']} postings ({s['share']:.0%})")


if __name__ == "__main__":
    role = ask("Role: ")
    location = ask("Location: ")
    final_state = run(role, location)

    print("\n--- Search plan ---")
    print(final_state.get("search_plan"))

    postings = final_state.get("postings", [])
    print(f"\n--- Postings: {len(postings)} unique ---")
    for p in postings[:5]:
        print(f" - {p['title']} | {p['company']} | {p['location']}")

    if final_state.get("merged_analysis"):
        print_analysis(final_state["merged_analysis"])

    print("\n--- Run notes ---")
    for note in final_state.get("run_notes", []):
        print(" -", note)
    if final_state.get("errors"):
        print("--- Errors ---")
        for err in final_state["errors"]:
            print(" -", err)