import pandas as pd
from collections import Counter

from pathlib import Path

from tools.tool import Tool

# q-value < 0.05 (stricter than the old p-value < 0.05 cut) - the lab's new
# standard as of 2026-10-06. Drops ~56 rare phenotypes the old file had.
FILE = Path("data/phenocauz/all_side_qlt0.05new_hasgn_inclnovel_genelst.tsv")

def load_phenocauz_data():
    """Load the PHENOCAUZ phenotype-to-protein dataset."""
    return pd.read_csv(
        FILE,
        sep="\t",
        header=None,
        names=["phenotype_id", "phenotype", "protein_count", "proteins"]
    )


def get_proteins(df, phenotype_name):
    """Find the proteins associated with a phenotype."""
    matches = df[
        df["phenotype"].str.lower() == phenotype_name.lower()
    ]

    if matches.empty:
        return None

    row = matches.iloc[0]

    proteins = row["proteins"].split("|")

    return {
        "phenotype_id": row["phenotype_id"],
        "phenotype": row["phenotype"],
        "protein_count": len(proteins),
        "proteins": proteins
    }


def phenocauz_tool(symptoms, protein_top_k=10):
    df = load_phenocauz_data()

    results = []

    for symptom in symptoms:
        result = get_proteins(df, symptom)

        results.append({
            "symptom": symptom,
            "result": result
        })

    ranked_proteins = rank_proteins_by_symptom_frequency(results)
    ranked_proteins = ranked_proteins[:protein_top_k]

    return {
        "symptoms": results,
        "ranked_proteins": ranked_proteins
    }


def rank_proteins_by_symptom_frequency(results):
    protein_counts = Counter()

    for item in results:
        data = item["result"]

        if data is None:
            continue

        # Count each protein only once per symptom
        proteins = set(data["proteins"])
        protein_counts.update(proteins)

    return [
        {
            "protein": protein,
            "symptom_frequency": frequency
        }
        for protein, frequency in protein_counts.most_common()
    ]


def _build_calls(ctx):
    symptoms = [item["name"] for item in ctx.confirmed.get("symptoms", [])]

    if not symptoms:
        return []

    return [{
        "symptoms": symptoms,
        "protein_top_k": ctx.entities["symptom_protein_top_k"]
    }]


def _format(result):
    if not result["ranked_proteins"]:
        return []

    lines = []

    for item in result["symptoms"]:
        if item["result"] is None:
            lines.append(f"{item['symptom']}: no match")
        else:
            lines.append(
                f"{item['symptom']}: "
                f"{item['result']['protein_count']} associated proteins"
            )

    lines.append("")
    lines.append("Top proteins by symptom frequency:")

    for protein in result["ranked_proteins"][:10]:
        lines.append(
            f"{protein['protein']}: {protein['symptom_frequency']} symptoms"
        )

    return lines


def _rows(result):
    return [
        {"Protein": item["protein"], "Symptoms matched": item["symptom_frequency"]}
        for item in result["ranked_proteins"]
    ]


TOOLS = [
    Tool(
        name="phenocauz",
        title="PHENOCAUZ: symptom-associated proteins",
        icon="🩺",
        description=(
            "Find proteins associated with or causative of symptoms/phenotypes. Use for "
            "requests for symptom-related, symptom-associated or causative proteins."
        ),
        function=phenocauz_tool,
        requires=["symptom_retrieval"],
        parameters={
            "symptoms": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Confirmed phenotype names."
            },
            "protein_top_k": {"type": "integer", "minimum": 1}
        },
        build_calls=_build_calls,
        format_result=_format,
        to_rows=_rows,
        relevant_entities=["symptom_protein_top_k"],
        count_field={
            "name": "symptom_protein_top_k",
            "description": "number of symptom-related/symptom-associated/causative proteins requested",
            "default": 10
        },
        empty_message="No associated proteins found."
    )
]
