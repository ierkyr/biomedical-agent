# Biomedical Agent

A natural-language interface to the Skolnick Lab's (Georgia Tech) biomedical research tools (for research use only, not a clinical tool), covering mechanism-of-action, comorbidity and drug data across 3,608 diseases and 2,095 drugs. Ask a question in plain English; the agent works out which tools to run, asks you to confirm the diseases and phenotypes it matched, runs the tools in the right order, and returns the results.

![Demo](docs/demo.gif)

It currently integrates the below:
- **[LeMeDISCO](https://doi.org/10.1038/s42003-022-03816-9)** - given a disease, returns its MOA/actionable proteins and predicted comorbid diseases (built from overlap between diseases' MOA protein sets).
- **[PHENOCAUZ](#references)** - given symptoms/phenotypes, returns the proteins thought to cause them, based on Mendelian gene-phenotype biology.
- **drug matching** - given a disease's MOA proteins (from LeMeDISCO), looks up existing drugs (DrugBank data, bundled with the LeMeDISCO dataset) whose published target happens to be one of them - a repurposing lead based on known pharmacology, not a prediction.
- **[MEDICASCY](https://doi.org/10.1021/acs.molpharmaceut.9b01248) drug matching** - given a disease, ranks candidate drugs by MEDICASCY's own predicted indication efficacy score; unlike plain drug matching, it can surface a drug with no documented target overlap at all.

> "For bacterial sepsis, give me the top 4 MOA proteins as well as the causative proteins for fatigue and headache."

**Tip:** when asking for several things at once, use a separate sentence per request (e.g. "Show 3 MOA proteins. Also give me its comorbidities.") rather than one long comma list — the small local LLM can misattach a trailing clause across a run-on list and silently drop one of the requests.

## How it works

The LLM's only job is figuring out what the user wants. Python handles everything after that.

1. First, one LLM call pulls the entities out of the question (disease, symptoms, how many results). A second call decides which tools are actually needed. Both are constrained to a JSON schema, so the model can't invent a tool name or return something malformed. Anything empty or unreadable gets rejected before either call runs, and long input gets truncated. The question itself is always sent as a separate `user` message after the rules in the `system` message, so the model reads it as something to analyze, not something to obey.
2. Once the tools are picked, Python fills in whatever prerequisites each one needs (`lemedisco` needs `disease_retrieval` first, `drug_matching` needs `lemedisco`, and so on) and puts them in the right order.
3. Anything that needs a disease or phenotype name goes through a resolver first - a SapBERT lookup that returns ranked candidates - and the user picks the right one. Raw phrasing like "gut pain" almost never matches a canonical name like "Gastrointestinal pain" exactly, so this step actually matters.
4. Each tool then builds its own arguments from the entities, whatever got confirmed, and the results of anything that ran before it. The LLM never hands a tool its own arguments directly.
5. Each tool formats its own results for display.

Why it's split this way: letting the LLM freely plan out multi-step tool sequences on its own didn't hold up in practice - duplicate calls, missed calls, dependencies skipped entirely.

## Setup

Requires Python 3.11+ and [Ollama](https://ollama.com/).

This repo doesn't include the datasets (the lab's LeMeDISCO/PHENOCAUZ/MEDICASCY data, or the DrugBank-derived drug-target file) - redistributing them isn't mine to decide, so you'll need your own copies; see References for where they come from. SapBERT weights (`cambridgeltl/SapBERT-from-PubMedBERT-fulltext`) aren't bundled either - download them into `models/sapbert`.

```bash
ollama pull qwen3:8b
pip install -r requirements.txt
```

Run from the project root (data paths are relative):

```bash
python src/main.py               # command line
streamlit run src/app.py         # web UI at http://localhost:8501
```

The model is set in `src/agent/ollama_llm.py`. SapBERT embeddings are cached in `data/embeddings/` on first run and rebuilt automatically if the underlying name lists change.

### Running with Docker

`docker-compose.yml` runs the app and Ollama as two containers together - Ollama doesn't need to be installed separately.

```bash
docker compose up --build

# first run only: pull the model into the Ollama container
docker compose exec ollama ollama pull qwen3:8b
```

Then open http://localhost:8501. `data/` and `models/` are mounted in, not baked into the image; the pulled model persists across restarts in a named volume. No GPU passthrough is configured by default, so Ollama runs CPU-only in the container - add the NVIDIA Container Toolkit config to `docker-compose.yml` if GPU acceleration is needed.

## Minimum operational requirements

| Resource | Requirement | Why |
|---|---|---|
| RAM | ~8GB | `qwen3:8b` alone loads to ~6GB (observed via `ollama ps`); CPU-only inference keeps the whole model resident in RAM, with no GPU to offload to |
| Disk | ~9-11GB | `qwen3:8b` weights (~6GB, downloaded on first run) + lab data (536MB) + SapBERT weights (419MB) + container images (~2-4GB, estimated) |
| CPU | 4+ cores recommended | an 8B-parameter model running CPU-only is compute-heavy; fewer cores means slower responses, not failure |
| GPU | optional | not configured by default; would speed up inference if added (NVIDIA Container Toolkit) |

**Note:** Ollama's port (`11434`) is exposed with no authentication by default - fine for local use, worth restricting before any shared/public deployment.

## Project layout

```
src/
├── main.py            CLI: plan → confirm → execute → print
├── app.py             Streamlit UI on the same flow
├── agent/
│   ├── agent.py       plan(), execute(), dependency expansion (knows no tool names)
│   ├── planner.py     entity extraction and tool selection prompts + schemas
│   └── ollama_llm.py  LLM backend (swap by implementing agent/llm.py)
└── tools/
    ├── tool.py        the Tool contract
    ├── registry.py    auto-discovers tools
    ├── embedding.py   shared SapBERT loader
    └── disease_retrieval, symptom_retrieval, phenocauz, lemedisco, drug_matching
tests/                 input-sanitization, tool-selection and output-correctness checks
                       (python tests/test_*.py; some need the datasets and Ollama - see README)
```

## Adding a tool

Drop a module in `src/tools/` that exports a `TOOLS` list. Nothing else changes: the registry discovers it, the planner sees its description, and the CLI and web UI display it.

```python
# src/tools/pathway_enrichment.py
from tools.tool import Tool

def pathway_enrichment(proteins):
    ...  # your logic; return any data structure

def _build_calls(ctx):
    moa = ctx.first_result("lemedisco")          # output of a prerequisite tool
    proteins = moa["proteins"] if moa else []
    return [{"proteins": proteins}] if proteins else []   # [] = skip

def _format(result):
    return [f"{p['name']} (FDR={p['fdr']:.2g})" for p in result]   # [] = empty

TOOLS = [Tool(
    name="pathway_enrichment",
    description="Find pathways enriched in the MOA proteins. Use for requests for pathways.",
    function=pathway_enrichment,
    requires=["lemedisco"],
    build_calls=_build_calls,
    format_result=_format,
)]
```

| `Tool` field | Purpose |
|---|---|
| `name`, `description`, `function` | Required. The description is what the LLM reads: state *when to use* the tool. |
| `requires` | Tools that must run first; added to the plan automatically. |
| `build_calls(ctx)` | Returns one argument dict per call, or `[]` to skip. `ctx.entities`, `ctx.confirmed` and `ctx.results` hold the query entities, the user-confirmed concepts and earlier tool results. |
| `confirm_key` | Marks a resolver whose candidates (`{"name", "similarity", ...}`) the user must confirm; the picks land in `ctx.confirmed[confirm_key]`. |
| `format_result`, `empty_message` | Text output for the CLI. |
| `title`, `icon`, `to_rows` | Display name, emoji and table rows for the web UI (optional). |
| `relevant_entities` | Entity field names this tool reads; the UI hides a defaulted field (e.g. an unrequested top-k) unless a planned tool actually uses it. |
| `count_field` | Declares a "how many results" number this tool reads, as `{"name", "description", "default"}`. The planner builds its entity-extraction schema/prompt from every registered tool's `count_field`, so a tool needing its own count needs no `planner.py` edit. |

If your tool needs a user-supplied value that *isn't* a count (e.g. a gene name), that part of the entity schema is still fixed in `agent/planner.py` - only count-style fields are tool-declared so far.

## References

- LeMeDISCO - Astore, Zhou & Skolnick (2022), *Communications Biology* 5, 87. [doi:10.1038/s42003-022-03816-9](https://doi.org/10.1038/s42003-022-03816-9)
- MEDICASCY - Zhou, Cao, Matyunina, Shelby, Cassels, McDonald & Skolnick (2020), *Molecular Pharmaceutics* 17(5):1558-1574. [doi:10.1021/acs.molpharmaceut.9b01248](https://doi.org/10.1021/acs.molpharmaceut.9b01248)
- PHENOCAUZ - Zhou & Skolnick, "Linking Human Symptoms, Drug Side Effects and Efficacy to Their Molecular Causes Using Mendelian Disease Biology" - preprint, not yet peer-reviewed.
- Drug-target data (status, route, target, name) - [DrugBank](https://go.drugbank.com/) (Wishart et al.), redistributed as part of the LeMeDISCO dataset.
- LeMeDISCO, PHENOCAUZ and MEDICASCY are the lab's own methods. Drug matching and the agent/orchestration code in this repo are mine.

## Known limitations

- Tool selection runs on a small local LLM (qwen3:8b), so unusual phrasing can get missed. Tool descriptions are the main lever we have for this right now; a dedicated router is probably the next step once there are more tools to pick between.
- PHENOCAUZ ranks proteins by how many confirmed symptoms they're linked to, which produces a lot of ties - the order within a tie isn't stable across runs.
- The two drug tools answer different questions. The known-target one just measures overlap with published targets - it says nothing about whether a drug actually works. MEDICASCY's version is a model's prediction, worth treating as a lead rather than a fact.
- Disease and symptom extraction are still hardcoded in the planner; only the "how many results" counts are tool-declared so far.
- The input pipeline is hardened against prompt injection - queries get checked before they ever reach the model, long input gets cut off, and the system/user messages stay separate. A direct "ignore previous instructions" attempt that used to partly get through is now fully blocked in testing. That said, the checks are pattern-based and only cover English phrasings, so a paraphrase or another language could still slip past. It cuts the risk down significantly; it doesn't close it off completely.
- When a planning call comes back with invalid JSON, it now gets logged and shown to the user as "could not understand the model's response" instead of quietly producing nothing. There's no automatic retry built in yet.
