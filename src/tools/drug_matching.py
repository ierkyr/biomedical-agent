import csv
import gzip
from functools import lru_cache
from pathlib import Path

from tools.tool import Tool

DRUG_FILE = "data/lemedisco/drug_status_route_target_name.tsv"

# MEDICASCY's drug-indication z-score matrix (Zhou et al. 2020, Mol. Pharmaceutics,
# PMC7319183). Each row: a z-score for every one of the 3608 diseases (same
# indexing as drug_indication_comb_cls_indication.ind), then "# <DrugBankID>".
# Higher z-score = stronger predicted drug-indication association (the paper
# treats z>=2 as a significant-association threshold).
MEDICASCY_ZSCORE_FILE = Path(
    "data/lemedisco/lemedisco-main/data/all_zscore.out.gz"
)


@lru_cache(maxsize=1)
def load_drugs():
    """
    Load drugs and their target proteins.
    """
    drugs = []

    with open(DRUG_FILE, "r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")

        for row in reader:
            if not row or len(row) < 5:
                continue

            drug_id = row[0].strip()
            status = row[1].strip()
            route = row[2].strip()
            target_field = row[3].strip()
            drug_name = row[4].strip()

            targets = []

            for target in target_field.split():
                parts = target.split("|")

                if parts:
                    protein = parts[0].strip()

                    if protein:
                        targets.append(protein.upper())

            drugs.append({
                "drug_id": drug_id,
                "drug_name": drug_name,
                "status": status,
                "route": route,
                "targets": targets,
            })

    return drugs


def match_drugs(proteins, drugs, top_k=100):
    """
    Match drugs to ranked LeMeDISCO proteins.

    Drugs are matched by overlap between their known target proteins
    and the supplied ranked protein list.

    Ranking:
    1. Number of matched targets, descending.
    2. Best matched protein rank, ascending.
    3. Drug name, ascending.

    This is a target-overlap retrieval method, not a measure of
    therapeutic efficacy or clinical suitability.
    """

    if not proteins:
        return []

    candidate_proteins = proteins[:top_k]

    protein_rank = {}

    for rank, item in enumerate(candidate_proteins, start=1):
        protein = item["protein"].upper()

        if protein not in protein_rank:
            protein_rank[protein] = rank

    matches = []

    for drug in drugs:

        matched_targets = [
            target
            for target in drug["targets"]
            if target in protein_rank
        ]

        if not matched_targets:
            continue

        matched_targets = list(set(matched_targets))

        matched_targets.sort(
            key=lambda protein: protein_rank[protein]
        )

        matches.append({
            "drug_id": drug["drug_id"],
            "drug_name": drug["drug_name"],
            "status": drug["status"],
            "route": drug["route"],
            "matched_target_count": len(matched_targets),
            "best_target_rank": min(
                protein_rank[target]
                for target in matched_targets
            ),
            "matched_targets": matched_targets[:10],
        })

    matches.sort(
        key=lambda x: (
            -x["matched_target_count"],
            x["best_target_rank"],
            x["drug_name"].lower(),
        )
    )

    return matches


def drug_matching_tool(proteins, top_k=100):
    return match_drugs(proteins, load_drugs(), top_k=top_k)


@lru_cache(maxsize=1)
def load_medicascy_scores():
    """Parse the MEDICASCY z-score file into [(drug_id, [3608 scores]), ...]."""
    rows = []

    with gzip.open(MEDICASCY_ZSCORE_FILE, "rt", encoding="utf-8") as f:
        for line in f:
            parts = line.split()

            if len(parts) < 3609:
                continue

            drug_id = parts[-1].strip()
            scores = [float(x) for x in parts[:3608]]

            rows.append((drug_id, scores))

    return rows


def medicascy_drug_matching_tool(disease_index, top_k=10):
    """Rank drugs for a disease by MEDICASCY's predicted indication z-score.

    Unlike drug_matching (known/published targets only), this can surface
    drugs with no documented target for the disease at all - it is a
    prediction, not a verified fact.
    """
    column = int(disease_index) - 1

    drug_lookup = {drug["drug_id"]: drug for drug in load_drugs()}

    ranked = []

    for drug_id, scores in load_medicascy_scores():

        if not (0 <= column < len(scores)):
            continue

        info = drug_lookup.get(drug_id)

        ranked.append({
            "drug_id": drug_id,
            "drug_name": info["drug_name"] if info else drug_id,
            "status": info["status"] if info else None,
            "medicascy_zscore": scores[column]
        })

    ranked.sort(key=lambda d: -d["medicascy_zscore"])

    return ranked[:top_k]


def _medicascy_build_calls(ctx):
    diseases = ctx.confirmed.get("disease")

    if not diseases:
        return []

    return [{"disease_index": diseases[0]["index"], "top_k": 10}]


def _medicascy_format(result):
    if not result:
        return []

    return ["Top candidate drugs by MEDICASCY-predicted efficacy:"] + [
        f"{i}. {drug['drug_name']} (z-score={drug['medicascy_zscore']:.3g})"
        for i, drug in enumerate(result, 1)
    ]


def _medicascy_rows(result):
    return [
        {
            "Drug": drug["drug_name"],
            "MEDICASCY z-score": drug["medicascy_zscore"],
            "Status": drug["status"]
        }
        for drug in result
    ]


def _build_calls(ctx):
    moa = ctx.first_result("lemedisco")
    proteins = moa["proteins"] if moa else []

    if not proteins:
        return []

    return [{"proteins": proteins, "top_k": len(proteins)}]


def _format(result):
    if not result:
        return []

    return ["Top candidate drugs:"] + [
        f"{i}. {drug['drug_name']} "
        f"(matched_targets={drug['matched_target_count']}, "
        f"best_target_rank={drug['best_target_rank']}, "
        f"targets={', '.join(drug['matched_targets'])})"
        for i, drug in enumerate(result[:10], 1)
    ]


def _rows(result):
    return [
        {
            "Drug": drug["drug_name"],
            "Matched targets": ", ".join(drug["matched_targets"]),
            "Target count": drug["matched_target_count"],
            "Best target rank": drug["best_target_rank"],
            "Status": drug["status"]
        }
        for drug in result
    ]


TOOLS = [
    Tool(
        name="drug_matching",
        title="Candidate drugs (target overlap)",
        icon="💊",
        description=(
            "Find candidate drugs with a KNOWN, published target that overlaps the "
            "MOA proteins from lemedisco. Use for requests for drugs with documented "
            "targets, or drugs known to target those proteins."
        ),
        function=drug_matching_tool,
        requires=["lemedisco"],
        parameters={
            "proteins": {"type": "array", "description": "Ranked LeMeDISCO proteins."},
            "top_k": {"type": "integer", "minimum": 1}
        },
        build_calls=_build_calls,
        format_result=_format,
        to_rows=_rows,
        empty_message=(
            "No drugs in the current drug-target dataset match the selected "
            "LeMeDISCO proteins."
        )
    ),
    Tool(
        name="medicascy_drug_matching",
        title="MEDICASCY: predicted drug efficacy",
        icon="🧪",
        description=(
            "Rank candidate drugs for a disease by MEDICASCY's AI-PREDICTED efficacy "
            "score - not limited to drugs with a known/published target. Use for "
            "requests for MEDICASCY efficacy, predicted drug efficacy, or AI-predicted "
            "drug candidates."
        ),
        function=medicascy_drug_matching_tool,
        requires=["disease_retrieval"],
        parameters={
            "disease_index": {"type": "string", "description": "Confirmed disease index."},
            "top_k": {"type": "integer", "minimum": 1}
        },
        build_calls=_medicascy_build_calls,
        format_result=_medicascy_format,
        to_rows=_medicascy_rows,
        empty_message="No MEDICASCY efficacy predictions available for this disease."
    )
]
