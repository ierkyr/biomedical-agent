from functools import lru_cache
from pathlib import Path
import re
import zipfile

from tools.tool import Tool

DISEASE_FILE = Path("data/lemedisco/drug_indication_comb_cls_indication.ind")
RANKED_DIR = Path("data/lemedisco/gnlst-ranked")


# Lines look like: "<index> <DOID> [<code> ...] <name>", where the optional
# codes are ICD/CUI-style tokens (C0033860, 277.9, L23.0, L00-L99, 030-041)
# and names may be one or many words (or underscore-joined).
_CODE_TOKEN = re.compile(
    r"^(?:C\d{7}"
    r"|[A-Z]\d{2}(?:\.\w+)?\+?"
    r"|\d{3}(?:\.\d+)?"
    r"|[A-Z]?\d{2,3}(?:\.\d+)?-[A-Z]?\d{2,3}(?:\.\d+)?)$"
)


def parse_disease_line(line):
    """Parse one mapping line; return None if it is malformed."""
    parts = line.split()

    if len(parts) < 3:
        return None

    index, doid, rest = parts[0], parts[1], parts[2:]

    # Drop leading code tokens, but always keep at least one token as the name.
    while len(rest) > 1 and _CODE_TOKEN.match(rest[0]):
        rest.pop(0)

    return {
        "index": index,
        "doid": doid,
        "name": " ".join(rest).replace("_", " "),
        "raw": line
    }


@lru_cache(maxsize=1)
def load_disease_mapping():
    diseases = {}
    skipped = 0

    with open(DISEASE_FILE, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if not line:
                continue

            disease = parse_disease_line(line)

            if disease is None:
                skipped += 1
                continue

            diseases[disease["index"]] = disease

    if skipped:
        print(f"Warning: skipped {skipped} malformed lines in {DISEASE_FILE}")

    return diseases


def find_disease(diseases, disease_name):
    """
    Find a disease by name, case-insensitively.
    """

    disease_name = disease_name.lower().strip()

    for disease in diseases.values():
        if disease["name"].lower() == disease_name:
            return disease

    return None


def find_disease_by_doid(diseases, doid):
    for disease in diseases.values():
        if disease["doid"] == doid:
            return disease
    return None

def get_comorbid_diseases(disease_index, top_k=10):
    diseases = load_disease_mapping()

    disease = diseases.get(str(disease_index))

    if disease is None:
        return []

    zip_dir = Path(
        "data/lemedisco/lemedisco-main/thiswork/thisworksresult"
    )

    zip_files = list(zip_dir.glob("allov-*.zip"))

    for zip_path in zip_files:
        with zipfile.ZipFile(zip_path, "r") as z:

            matching_files = [
                name
                for name in z.namelist()
                if name.endswith(f"/{disease_index}_ov.txt")
            ]

            if not matching_files:
                continue

            filename = matching_files[0]

            lines = z.read(filename).decode("utf-8").splitlines()

            results = []

            for line in lines:
                parts = line.split()

                if len(parts) < 9:
                    continue

                paired_doid = parts[1]

                if paired_doid == disease["doid"]:
                    continue  # skip the disease compared against itself

                paired_disease = find_disease_by_doid(
                    diseases,
                    paired_doid
                )

                results.append({
                    "doid": paired_doid,
                    "name": (
                        paired_disease["name"]
                        if paired_disease
                        else paired_doid
                    ),
                    "p_value": float(parts[6]),
                    "q_value": float(parts[8]),
                    "overlap": int(parts[4]),
                    "z_score": float(parts[5])
                })

            # The file is ranked by p-value (see readme.txt), but p-value
            # underflows to exactly 0.0 for many pairs of a well-studied
            # disease, leaving a large unordered tie. Break ties by z-score
            # (higher = more significant), the next stat in the same file.
            results.sort(key=lambda r: (r["p_value"], -r["z_score"]))

            return results[:top_k]

    return []

def get_ranked_proteins(disease_index):
    """
    Load the ranked protein/gene list for a disease.
    """

    filename = Path(RANKED_DIR) / f"{disease_index}.txt"

    if not filename.exists():
        return None

    proteins = []

    with open(filename, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if not line:
                continue

            parts = line.split()

            if len(parts) < 2:
                continue

            protein = parts[0]
            q_value = float(parts[1])

            proteins.append({
                "protein": protein,
                "q_value": q_value
            })

    return proteins


def lemedisco_tool(disease, top_k=10, disease_index=None):
    diseases = load_disease_mapping()

    if disease_index is not None:
        disease_data = diseases.get(str(disease_index))
    else:
        disease_data = find_disease(diseases, disease)

    if disease_data is None:
        return {
            "disease": disease,
            "proteins": []
        }

    proteins = get_ranked_proteins(disease_data["index"])

    if proteins is None:
        return {
            "disease": disease_data["name"],
            "disease_index": disease_data["index"],
            "proteins": []
        }

    return {
        "disease": disease_data["name"],
        "disease_index": disease_data["index"],
        "proteins": proteins[:top_k]
    }


def _confirmed_disease(ctx):
    diseases = ctx.confirmed.get("disease")
    return diseases[0] if diseases else None


def _moa_calls(ctx):
    disease = _confirmed_disease(ctx)

    if disease is None:
        return []

    return [{
        "disease": disease["name"],
        "disease_index": disease["index"],
        "top_k": ctx.entities["moa_top_k"]
    }]


def _moa_format(result):
    if not result["proteins"]:
        return []

    return ["Top MOA/actionable proteins:"] + [
        f"{protein['protein']}: q-value={protein['q_value']:.4g}"
        for protein in result["proteins"]
    ]


def _comorbidity_calls(ctx):
    disease = _confirmed_disease(ctx)

    if disease is None:
        return []

    return [{
        "disease_index": disease["index"],
        "top_k": ctx.entities["top_k"]
    }]


def _comorbidity_format(result):
    # An overlap of 0 everywhere means LeMeDISCO has no signal for this disease.
    if not result or all(item["overlap"] == 0 for item in result):
        return []

    return ["Top related diseases:"] + [
        f"{i}. {item['name']} "
        f"(p-value={item['p_value']:.4g}, overlap={item['overlap']})"
        for i, item in enumerate(result, 1)
    ]


def _moa_rows(result):
    return [
        {"Protein": item["protein"], "q-value": item["q_value"]}
        for item in result["proteins"]
    ]


def _comorbidity_rows(result):
    if not result or all(item["overlap"] == 0 for item in result):
        return []

    return [
        {
            "Disease": item["name"],
            "p-value": item["p_value"],
            "Overlap": item["overlap"]
        }
        for item in result
    ]


TOOLS = [
    Tool(
        name="lemedisco",
        title="LeMeDISCO: MOA / actionable proteins",
        icon="🧬",
        description=(
            "Find ranked MOA/actionable/targetable proteins for a disease. Use for "
            "requests for MOA, actionable, targetable or disease-level proteins."
        ),
        function=lemedisco_tool,
        requires=["disease_retrieval"],
        parameters={
            "disease": {"type": "string", "description": "Confirmed disease name."},
            "disease_index": {"type": "string"},
            "top_k": {"type": "integer", "minimum": 1}
        },
        build_calls=_moa_calls,
        format_result=_moa_format,
        to_rows=_moa_rows,
        relevant_entities=["moa_top_k"],
        count_field={
            "name": "moa_top_k",
            "description": "number of MOA/actionable/targetable proteins requested",
            "default": 10
        },
        empty_message="No MOA proteins found in the LeMeDISCO data for this disease."
    ),
    Tool(
        name="lemedisco_comorbidity",
        title="LeMeDISCO: related diseases (comorbidity)",
        icon="🔗",
        description=(
            "Find diseases related to a disease using LeMeDISCO comorbidity predictions. "
            "Use for related diseases, associated diseases, comorbidities or "
            "co-occurring conditions."
        ),
        function=get_comorbid_diseases,
        requires=["disease_retrieval"],
        parameters={
            "disease_index": {"type": "string"},
            "top_k": {"type": "integer", "minimum": 1}
        },
        build_calls=_comorbidity_calls,
        format_result=_comorbidity_format,
        to_rows=_comorbidity_rows,
        relevant_entities=["top_k"],
        count_field={
            "name": "top_k",
            "description": "number of related diseases/comorbidities requested",
            "default": 5
        },
        empty_message="No informative comorbidity signal found for this disease."
    ),
]
