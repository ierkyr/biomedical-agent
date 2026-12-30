class Context:
    """State shared with a tool's hooks while a plan executes."""

    def __init__(self, entities, confirmed=None):
        self.entities = entities
        # confirm_key -> list of user-confirmed candidate dicts
        self.confirmed = confirmed if confirmed is not None else {}
        # tool name -> list of results (one per call)
        self.results = {}

    def first_result(self, tool_name):
        results = self.results.get(tool_name)
        return results[0] if results else None


def _single_call(ctx):
    return [{}]


class Tool:
    """A capability the agent can call.

    Required: name, description, function.

    Optional hooks (everything the agent needs to know about a tool lives here,
    so adding a tool never requires editing agent.py, planner.py or main.py):
      requires       names of tools that must run before this one.
      build_calls    fn(ctx) -> list of argument dicts, one per call. Return []
                     to skip the tool (e.g. a prerequisite is missing).
      confirm_key    marks a "resolver" tool whose results are candidates
                     ({"name", "similarity", ...}) the user must confirm. The
                     confirmed candidates are stored in ctx.confirmed[confirm_key].
      format_result  fn(result) -> list of display lines; [] means "empty".
      empty_message  text shown when format_result returns no lines.
      title          human-readable name for UIs (defaults to the tool name).
      to_rows        fn(result) -> list of row dicts, for UIs that render tables.
      relevant_entities  names of entity fields (from Context.entities) this tool
                     actually reads, e.g. ["moa_top_k"]. UIs use this to hide
                     defaulted fields the user never asked about.
      icon           single emoji for UIs (defaults to a generic gear).
      count_field    declares a "how many results" number this tool reads from
                     Context.entities, as {"name", "description", "default"}.
                     The planner's entity-extraction prompt/schema is built from
                     every registered tool's count_field, so a new tool that
                     needs its own count never requires editing planner.py.
    """

    def __init__(
        self,
        name,
        description,
        function,
        parameters=None,
        requires=None,
        build_calls=None,
        confirm_key=None,
        format_result=None,
        empty_message="No results.",
        title=None,
        to_rows=None,
        relevant_entities=None,
        icon="⚙️",
        count_field=None,
    ):
        self.name = name
        self.description = description
        self.function = function
        self.parameters = parameters or {}
        self.requires = requires or []
        self.build_calls = build_calls or _single_call
        self.confirm_key = confirm_key
        self.format_result = format_result or (lambda result: [str(result)])
        self.empty_message = empty_message
        self.title = title or name.replace("_", " ").title()
        self.to_rows = to_rows
        self.relevant_entities = relevant_entities or []
        self.icon = icon
        self.count_field = count_field

    def run(self, **kwargs):
        return self.function(**kwargs)
