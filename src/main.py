from agent.agent import Agent
from agent.ollama_llm import OllamaLLM
from tools.registry import ToolRegistry


def ask_choice(count):
    """Ask for a number from 0 to count (0 = none of these)."""
    while True:
        choice = input("\nEnter number: ").strip()

        if choice.isdigit() and 0 <= int(choice) <= count:
            return int(choice)

        print("Invalid choice, try again.")


def confirm_concepts(result, registry):
    """Let the user confirm the candidates returned by resolver tools.

    A resolver is any tool with a confirm_key. Each of its calls yields a list
    of candidates ({"name", "similarity", ...}); the user picks one (or none).
    """
    confirmed = {}

    for item in result["tool_results"]:
        tool = registry.get(item["tool"])

        if not tool.confirm_key:
            continue

        picked = confirmed.setdefault(tool.confirm_key, [])
        candidates = item["result"]

        if not candidates:
            continue

        label = item["arguments"].get("query", item["tool"])
        print(f"\nSelect the match for '{label}':")

        for i, candidate in enumerate(candidates, 1):
            print(
                f"{i}. {candidate['name']}, "
                f"similarity={candidate['similarity']:.4f}"
            )

        print("0. None of these (skip)")

        choice = ask_choice(len(candidates))

        if choice and candidates[choice - 1] not in picked:
            picked.append(candidates[choice - 1])

    return confirmed


def print_result(result, registry):
    print("\nEntities:")
    print(result["entities"])

    print("\nPlan:")
    print(result["plan"])

    print("\nConfirmed:")

    for key, items in result["confirmed"].items():
        names = ", ".join(item["name"] for item in items) or "(none)"
        print(f"{key}: {names}")

    print("\nResults:")

    for item in result["tool_results"]:
        tool = registry.get(item["tool"])

        print(f"\nTool: {item['tool']}")
        print(f"Arguments: {item['arguments']}")

        lines = tool.format_result(item["result"])

        for line in lines or [tool.empty_message]:
            print(line)

    if result["skipped"]:
        print(
            "\nSkipped (prerequisites not available): "
            + ", ".join(result["skipped"])
        )


def main():
    registry = ToolRegistry()
    registry.discover()

    agent = Agent(OllamaLLM(), registry)

    query = input("Enter your query: ")

    # One LLM planning step; everything after is deterministic.
    plan = agent.plan(query)

    if plan.get("rejected"):
        print(f"\n{plan['rejected']}")
        return

    # Pass 1: resolver tools return candidate concepts for the user to confirm.
    result = agent.execute(plan)

    confirmed = confirm_concepts(result, registry)

    # Pass 2: run the remaining tools with the confirmed concepts.
    result = agent.execute(plan, confirmed)

    print_result(result, registry)


if __name__ == "__main__":
    main()
