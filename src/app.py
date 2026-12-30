"""Streamlit front end. Run from the project root: streamlit run src/app.py

Generic by design: it names no tools. Everything it shows (titles, icons,
tables, confirmation prompts, empty messages) comes from the Tool objects
that ToolRegistry.discover() finds in src/tools/.
"""
import json

import pandas as pd
import streamlit as st

from agent.agent import Agent
from agent.ollama_llm import OllamaLLM
from tools.registry import ToolRegistry

st.set_page_config(
    page_title="Biomedical Agent",
    page_icon="🧬",
    layout="wide",
)

STAGES = ["input", "confirm", "results"]
STAGE_TITLES = {
    "input": "Ask",
    "confirm": "Confirm concepts",
    "results": "Results",
}

STYLE = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

:root {
    --ink: #0F172A;
    --muted: #64748B;
    --accent: #0F766E;
    --accent-soft: #E6F4F2;
    --border: #E2E8F0;
    --surface: #FFFFFF;
}

/* Streamlit's own fixed header bar sits above this; enough top padding is
   needed or content renders clipped underneath it. */
.block-container { padding-top: 3.5rem; padding-bottom: 3rem; max-width: 1180px; }

/* ---- hero ---- */
.hero { display: flex; align-items: center; gap: .9rem; margin-bottom: .2rem; }
.hero-icon {
    font-size: 1.8rem; width: 3rem; height: 3rem; display: flex;
    align-items: center; justify-content: center; border-radius: 12px;
    background: var(--accent-soft);
}
.hero-title { font-size: 1.9rem; font-weight: 700; color: var(--ink); line-height: 1.15; }
.hero-sub { color: var(--muted); font-size: .97rem; margin: .15rem 0 1.4rem 0; }

/* ---- stepper ---- */
.stepper { display: flex; align-items: center; margin: .4rem 0 1.6rem 0; }
.step { display: flex; align-items: center; gap: .55rem; }
.step-circle {
    width: 1.7rem; height: 1.7rem; border-radius: 50%; display: flex;
    align-items: center; justify-content: center; font-size: .85rem;
    font-weight: 600; flex-shrink: 0;
}
.step-done .step-circle { background: var(--accent); color: white; }
.step-active .step-circle { background: var(--accent-soft); color: var(--accent); border: 2px solid var(--accent); }
.step-pending .step-circle { background: #F1F5F9; color: var(--muted); }
.step-label { font-size: .9rem; font-weight: 600; }
.step-done .step-label { color: var(--ink); }
.step-active .step-label { color: var(--accent); }
.step-pending .step-label { color: var(--muted); }
.step-line { flex: 1; height: 2px; background: var(--border); margin: 0 .8rem; min-width: 1.5rem; }
.step-line-done { background: var(--accent); }

/* ---- misc ---- */
.section-title { font-size: 1.05rem; font-weight: 700; color: var(--ink); margin-bottom: .1rem; }
.section-caption { color: var(--muted); font-size: .88rem; margin-bottom: 1rem; }
.plan-row { display: flex; flex-wrap: wrap; align-items: center; gap: .4rem; margin-top: .3rem; }
.chip {
    display: inline-flex; align-items: center; gap: .35rem; padding: .28rem .65rem;
    border-radius: 999px; font-size: .82rem; font-weight: 600; border: 1px solid transparent;
    white-space: nowrap;
}
.chip-lookup { background: #F1F5F9; color: var(--muted); border-color: var(--border); }
.chip-run { background: var(--accent-soft); color: var(--accent); }
.chip-confirmed { background: #ECFDF5; color: #047857; border-color: #A7F3D0; }
.arrow { color: var(--border); font-size: .95rem; }
.result-title { font-size: 1.02rem; font-weight: 700; color: var(--ink); }
.footer-note {
    color: var(--muted); font-size: .82rem; text-align: center; margin-top: 2.2rem;
    padding-top: 1rem; border-top: 1px solid var(--border);
}
div[data-testid="stMetric"] {
    background: var(--surface); border: 1px solid var(--border); border-radius: 10px;
    padding: .7rem .9rem;
}
div[data-testid="stMetricLabel"] { color: var(--muted); }

/* Same look as a metric tile, but for values too long/variable to fit one
   line without truncating (e.g. several symptoms) - text wraps instead. */
.info-box {
    background: var(--surface); border: 1px solid var(--border); border-radius: 10px;
    padding: .7rem .9rem; margin-top: .6rem;
}
.info-box-label { color: var(--muted); font-size: .875rem; }
.info-box-value {
    font-size: 1.5rem; font-weight: 600; color: var(--ink);
    line-height: 1.3; white-space: normal; word-wrap: break-word;
}
section[data-testid="stSidebar"] { border-right: 1px solid var(--border); }
</style>
"""


# ---------------------------------------------------------------- state ----

def init_state():
    for key, default in {
        "stage": "input",      # input -> confirm -> results
        "query_run": None,
        "plan": None,
        "pass1": None,
        "result": None,
    }.items():
        st.session_state.setdefault(key, default)


def reset():
    for key in ("stage", "query_run", "plan", "pass1", "result"):
        st.session_state.pop(key, None)
    init_state()


@st.cache_resource(show_spinner="Loading tools...")
def get_agent():
    registry = ToolRegistry()
    registry.discover()
    return Agent(OllamaLLM(), registry)


# -------------------------------------------------------------- helpers ----

def resolver_items(pass1, registry):
    """Pass-1 results that need the user's confirmation."""
    return [
        item for item in pass1["tool_results"]
        if registry.get(item["tool"]).confirm_key
    ]


def is_empty(value):
    return value in (None, "", [], {})


def pretty_label(key):
    """moa_top_k -> 'MOA top-k' (short words are treated as acronyms)."""
    words = key.replace("top_k", "top-k").split("_")
    label = " ".join(w.upper() if len(w) <= 3 and w != "top-k" else w for w in words)
    return label[0].upper() + label[1:]


def show_rows(tool, result, key):
    rows = tool.to_rows(result) if tool.to_rows else None

    if rows:
        df = pd.DataFrame(rows)

        config = {
            col: st.column_config.NumberColumn(format="%.3g")
            for col in df.columns
            if pd.api.types.is_float_dtype(df[col])
        }

        st.dataframe(
            df,
            hide_index=True,
            width="stretch",
            column_config=config,
        )

        st.download_button(
            "⬇ Download CSV",
            df.to_csv(index=False).encode("utf-8"),
            file_name=f"{tool.name}.csv",
            mime="text/csv",
            key=f"csv_{key}",
        )
        return True

    return False


# ------------------------------------------------------------- sections ----

def stepper(current_stage):
    current_index = STAGES.index(current_stage)
    parts = ['<div class="stepper">']

    for i, stage in enumerate(STAGES):
        if i < current_index:
            state, mark = "done", "✓"
        elif i == current_index:
            state, mark = "active", str(i + 1)
        else:
            state, mark = "pending", str(i + 1)

        parts.append(
            f'<div class="step step-{state}">'
            f'<div class="step-circle">{mark}</div>'
            f'<div class="step-label">{STAGE_TITLES[stage]}</div>'
            f'</div>'
        )

        if i < len(STAGES) - 1:
            line_state = " step-line-done" if i < current_index else ""
            parts.append(f'<div class="step-line{line_state}"></div>')

    parts.append("</div>")
    st.markdown("".join(parts), unsafe_allow_html=True)


def sidebar(registry):
    with st.sidebar:
        st.markdown("### 🧬 Biomedical Agent")
        st.caption("Skolnick Lab · Georgia Tech")
        st.divider()

        with st.expander(f"🧩 Registered tools ({len(registry.list_tools())})"):
            for tool in registry.list_tools():
                st.markdown(f"{tool.icon} **{tool.title}**")
                st.caption(tool.description)

                if tool.requires:
                    st.caption("Requires: " + ", ".join(tool.requires))

        st.divider()
        st.caption(
            "⚠️ Research tool. Outputs are computational predictions for "
            "hypothesis generation, not medical advice."
        )


def hero():
    st.markdown(STYLE, unsafe_allow_html=True)
    st.markdown(
        '<div class="hero">'
        '<div class="hero-icon">🧬</div>'
        '<div class="hero-title">Biomedical Analysis Agent</div>'
        "</div>"
        '<div class="hero-sub">Describe a disease or its symptoms. The agent '
        "selects which tools to run and confirms the matched concepts with you, "
        "then runs the Skolnick Lab's published PHENOCAUZ and LeMeDISCO "
        "methods.</div>",
        unsafe_allow_html=True,
    )


def understanding(plan, registry):
    st.markdown('<div class="section-title">What the agent understood</div>', unsafe_allow_html=True)

    # "disease"/"symptoms" are shown whenever the user gave them; the *_top_k
    # fields default to a number even when unasked, so only show one if some
    # planned tool actually reads it (Tool.relevant_entities).
    relevant = {"disease", "symptoms"} | {
        key
        for name in plan["tools"]
        for key in registry.get(name).relevant_entities
    }

    entities = {
        key: value for key, value in plan["entities"].items()
        if key in relevant and not is_empty(value)
    }

    # Fixed display order: disease, then symptoms, then the *_top_k counts.
    # Any future entity field not in this list is appended after, so nothing
    # is ever silently dropped.
    order = ["disease", "symptoms", "top_k", "moa_top_k", "symptom_protein_top_k"]
    ordered_keys = [k for k in order if k in entities]
    ordered_keys += [k for k in entities if k not in ordered_keys]

    if "disease" in entities:
        st.metric(pretty_label("disease"), str(entities["disease"]))

    if "symptoms" in entities:
        st.markdown(
            f'<div class="info-box"><div class="info-box-label">{pretty_label("symptoms")}</div>'
            f'<div class="info-box-value">{", ".join(entities["symptoms"])}</div></div>',
            unsafe_allow_html=True,
        )

    remaining = [k for k in ordered_keys if k not in ("disease", "symptoms")]

    if remaining:
        cols = st.columns(len(remaining))

        for col, key in zip(cols, remaining):
            col.metric(pretty_label(key), str(entities[key]))

    chips = []

    for name in plan["tools"]:
        tool = registry.get(name)
        css = "chip-lookup" if tool.confirm_key else "chip-run"
        chips.append(f'<span class="chip {css}">{tool.icon} {tool.title}</span>')

    if chips:
        st.markdown(
            '<div class="plan-row">'
            + f'<span class="arrow">→</span>'.join(chips)
            + "</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="section-caption" style="margin-top:.5rem;">'
            "Grey steps look up concepts for you to confirm; teal steps run the analyses."
            "</div>",
            unsafe_allow_html=True,
        )
    else:
        st.info("The agent found no relevant tools for this query.")


def confirm_form(registry):
    agent = get_agent()
    plan = st.session_state["plan"]
    items = resolver_items(st.session_state["pass1"], registry)

    st.markdown('<div class="section-title">Confirm the matched concepts</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-caption">The best match is preselected. Change it if it is not '
        "what you meant, or choose <em>None of these</em> to skip.</div>",
        unsafe_allow_html=True,
    )

    with st.form("confirm_form"):
        picks = []

        for i, item in enumerate(items):
            tool = registry.get(item["tool"])
            candidates = item["result"]
            label = item["arguments"].get("query", tool.title)

            with st.container(border=True):
                st.markdown(f"**{tool.icon} {tool.title}** · *{label}*")

                if not candidates:
                    st.warning(tool.empty_message)
                    picks.append(None)
                    continue

                options = list(range(len(candidates))) + [None]

                def fmt(index, candidates=candidates):
                    if index is None:
                        return "None of these (skip)"

                    candidate = candidates[index]
                    return f"{candidate['name']}  ·  similarity {candidate['similarity']:.2f}"

                choice = st.radio(
                    label,
                    options,
                    format_func=fmt,
                    key=f"pick_{i}",
                    label_visibility="collapsed",
                )

                picks.append(None if choice is None else candidates[choice])

        st.write("")
        submitted = st.form_submit_button("Confirm and run analysis →", type="primary", width="stretch")

    if submitted:
        confirmed = {}

        for item, pick in zip(items, picks):
            key = registry.get(item["tool"]).confirm_key
            chosen = confirmed.setdefault(key, [])

            if pick is not None and pick not in chosen:
                chosen.append(pick)

        with st.spinner("Running analyses..."):
            st.session_state["result"] = agent.execute(plan, confirmed)

        st.session_state["stage"] = "results"
        st.rerun()


def results(registry):
    result = st.session_state["result"]

    st.markdown('<div class="section-title">Results</div>', unsafe_allow_html=True)

    confirmed = [
        f'<span class="chip chip-confirmed">✓ {item["name"]}</span>'
        for items in result["confirmed"].values()
        for item in items
    ]

    if confirmed:
        st.markdown(
            '<div class="plan-row">' + "".join(confirmed) + "</div>",
            unsafe_allow_html=True,
        )
        st.write("")

    for n, item in enumerate(result["tool_results"]):
        tool = registry.get(item["tool"])
        lines = tool.format_result(item["result"])

        with st.container(border=True):
            st.markdown(
                f'<div class="result-title">{tool.icon}&nbsp; {tool.title}</div>',
                unsafe_allow_html=True,
            )
            st.write("")

            if not lines:
                st.info(tool.empty_message)
                continue

            if not show_rows(tool, item["result"], n):
                st.code("\n".join(lines), language=None, wrap_lines=True)

            with st.expander("Details"):
                st.code("\n".join(lines), language=None, wrap_lines=True)
                st.caption(f"Call arguments: {json.dumps(item['arguments'], default=str)[:500]}")

    if result["skipped"]:
        titles = ", ".join(registry.get(name).title for name in result["skipped"])
        st.warning(
            f"Skipped because a prerequisite was missing or unconfirmed: {titles}"
        )

    st.write("")
    st.download_button(
        "⬇ Download full results (JSON)",
        json.dumps(result, indent=2, default=str),
        file_name="biomedical_agent_results.json",
        mime="application/json",
    )


# ----------------------------------------------------------------- main ----

def analyze(query):
    agent = get_agent()

    try:
        with st.status("Reading your question...", expanded=False) as status:
            plan = agent.plan(query)

            if plan.get("rejected"):
                status.update(label="Done", state="complete")
            else:
                status.update(label="Looking up concepts...")
                pass1 = agent.execute(plan)
                status.update(label="Done", state="complete")
    except Exception as error:
        st.error(
            "Could not complete the analysis. Is Ollama running with the "
            f"model available?\n\n`{error}`"
        )
        return

    if plan.get("rejected"):
        st.warning(plan["rejected"])
        return

    reset()
    st.session_state["query_run"] = query
    st.session_state["plan"] = plan
    st.session_state["pass1"] = pass1

    if resolver_items(pass1, agent.tool_registry):
        st.session_state["stage"] = "confirm"
    else:
        # Nothing to confirm: run everything straight away.
        st.session_state["result"] = agent.execute(plan, {})
        st.session_state["stage"] = "results"

    st.rerun()


def main():
    init_state()

    agent = get_agent()
    registry = agent.tool_registry

    sidebar(registry)
    hero()
    stepper(st.session_state["stage"])

    query = st.text_area(
        "Your question",
        key="query_input",
        height=100,
        placeholder="e.g. For bacterial sepsis, show 3 MOA proteins and drugs targeting them.",
        label_visibility="collapsed",
    )
    left, right = st.columns([1, 1])

    if left.button("Analyze →", type="primary", disabled=not query.strip(), width="stretch"):
        analyze(query.strip())

    if right.button("Start over", width="stretch"):
        reset()
        st.session_state.pop("query_input", None)
        st.rerun()

    stage = st.session_state["stage"]

    if stage == "input":
        st.markdown(
            '<div class="section-caption">Type a question above, or pick an example '
            "from the sidebar, to get started.</div>",
            unsafe_allow_html=True,
        )
    else:
        st.divider()
        understanding(st.session_state["plan"], registry)

        if stage == "confirm":
            st.write("")
            confirm_form(registry)
        elif stage == "results":
            st.write("")
            results(registry)

    st.markdown(
        '<div class="footer-note">Biomedical Agent · PHENOCAUZ + LeMeDISCO integration '
        "· Skolnick Lab, Georgia Tech</div>",
        unsafe_allow_html=True,
    )


main()
