from agent.planner import AgentPlanner
from agent.llm import LLM
from tools.registry import ToolRegistry
from tools.tool import Context

# A real question is never close to this long; input past this is truncated
# before it reaches the LLM (a prompt this size measurably slowed responses
# and could still produce unreliable output).
MAX_QUERY_CHARS = 2000

# No count field needs to go above this; it exists only to stop something
# like "top 1,000,000 proteins" from reaching a tool.
MAX_COUNT = 1000


class Agent:
    """LLM decides WHICH tools; Python decides ORDER, ARGUMENTS and CONFIRMATIONS.

    The agent knows nothing about individual tools. Everything tool-specific
    (dependencies, argument building, confirmation) comes from the Tool objects
    in the registry.
    """

    def __init__(self, llm: LLM, tool_registry: ToolRegistry):
        self.planner = AgentPlanner(llm)
        self.tool_registry = tool_registry

    def plan(self, user_query: str):
        """Call the LLM once: extract entities and choose tools.

        Degenerate input (empty, or no readable content) is rejected before
        any LLM call. Very long input is truncated, not rejected, so a real
        question followed by irrelevant filler still gets answered - a
        question buried deep inside the filler can still be lost; that is a
        known, accepted tradeoff, not a bug.
        """
        tools = self.tool_registry.list_tools()

        degenerate_reason = self._degenerate_reason(user_query)

        if degenerate_reason:
            return {
                "query": user_query,
                "entities": self._empty_entities(tools),
                "tools": [],
                "rejected": degenerate_reason,
            }

        truncated_query = user_query[:MAX_QUERY_CHARS]

        entities = self.planner.extract_query_entities(truncated_query, tools)
        chosen = self.planner.choose_tools(truncated_query, entities, tools)

        rejected = None

        if self.planner.last_input_issue:
            rejected = self.planner.last_input_issue
        elif not self.planner.last_entities_ok or not self.planner.last_tools_ok:
            rejected = "Could not understand the model's response for this query - try rephrasing it."

        return {
            "query": user_query,
            "entities": entities,
            "tools": self._expand_dependencies(chosen),
            "rejected": rejected,
        }

    def _degenerate_reason(self, user_query):
        """None if the query has real content; otherwise why it was rejected."""
        stripped = user_query.strip()

        if not stripped:
            return "Empty query - nothing to analyze."

        if not any(ch.isalnum() for ch in stripped):
            return "Query has no readable content - nothing to analyze."

        return None

    def _empty_entities(self, tools):
        """The same shape extract_query_entities would return for an
        all-empty response, without calling the LLM."""
        entities = {"disease": None, "symptoms": []}

        for name, field in self.planner._count_fields(tools).items():
            entities[name] = field.get("default", 10)

        return entities

    def _expand_dependencies(self, names):
        """Add prerequisite tools (Tool.requires) and order them first."""
        ordered = []

        def add(name):
            tool = self.tool_registry.get(name)

            if tool is None or name in ordered:
                return

            for dependency in tool.requires:
                add(dependency)

            ordered.append(name)

        for name in names:
            add(name)

        return ordered

    def execute(self, plan: dict, confirmed: dict | None = None):
        """Run the planned tools in order.

        `confirmed` maps a resolver's confirm_key to the candidates the user
        confirmed. Resolvers whose key is already present are not re-run, and
        tools whose build_calls returns nothing (missing prerequisites) are
        reported as skipped.

        Counts are clamped here, for execution only - plan["entities"] (what
        was actually extracted, shown to the user) is left untouched.
        """
        ctx = Context(self._clamp_counts(plan["entities"]), dict(confirmed or {}))

        tool_results = []
        skipped = []

        for name in plan["tools"]:
            tool = self.tool_registry.get(name)

            if tool is None:
                continue

            if tool.confirm_key and tool.confirm_key in ctx.confirmed:
                continue

            calls = tool.build_calls(ctx)

            if not calls:
                skipped.append(name)
                continue

            for arguments in calls:
                result = tool.run(**arguments)

                ctx.results.setdefault(name, []).append(result)

                tool_results.append({
                    "tool": name,
                    "arguments": arguments,
                    "result": result
                })

        return {
            "query": plan["query"],
            "entities": plan["entities"],
            "plan": plan["tools"],
            "confirmed": ctx.confirmed,
            "tool_results": tool_results,
            "skipped": skipped
        }

    def _clamp_counts(self, entities):
        """Cap absurd counts (e.g. a query asking for 1,000,000 results)
        before they reach a tool."""
        count_names = {
            tool.count_field["name"]
            for tool in self.tool_registry.list_tools()
            if tool.count_field
        }
        clamped = dict(entities)

        for name in count_names:
            value = clamped.get(name)

            if isinstance(value, int):
                clamped[name] = min(value, MAX_COUNT)

        return clamped
