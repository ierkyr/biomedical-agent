"""Checks tool OUTPUTS (not just tool selection) against ground truth computed
directly from the raw data files, independently of the production parsing
code, across different diseases and symptoms. Run:
python tests/test_tool_correctness.py"""
import gzip
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from tools.lemedisco import lemedisco_tool, get_comorbid_diseases
from tools.drug_matching import drug_matching_tool, medicascy_drug_matching_tool, DRUG_FILE
from tools.phenocauz import phenocauz_tool

ROOT = Path(__file__).resolve().parent.parent
RANKED_DIR = ROOT / "data/lemedisco/gnlst-ranked"
IND_FILE = ROOT / "data/lemedisco/drug_indication_comb_cls_indication.ind"
ZIP_DIR = ROOT / "data/lemedisco/lemedisco-main/thiswork/thisworksresult"
MEDICASCY_FILE = ROOT / "data/lemedisco/lemedisco-main/data/all_zscore.out.gz"
PHENOCAUZ_FILE = ROOT / "data/phenocauz/all_side_qlt0.05new_hasgn_inclnovel_genelst.tsv"


def _doid_for_index(index):
    with open(IND_FILE, encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 2 and parts[0] == str(index):
                return parts[1]
    raise AssertionError(f"index {index} not found in {IND_FILE}")


def check_lemedisco_moa(disease_name, index):
    """Top protein must be the lowest q-value row in the raw ranked file."""
    expected_protein, expected_q = None, None

    with open(RANKED_DIR / f"{index}.txt", encoding="utf-8") as f:
        for line in f:
            parts = line.split()

            if len(parts) < 2:
                continue

            protein, q = parts[0], float(parts[1])

            if expected_q is None or q < expected_q:
                expected_protein, expected_q = protein, q

    result = lemedisco_tool(disease_name, top_k=1, disease_index=str(index))
    top = result["proteins"][0]
    assert top["protein"] == expected_protein, (disease_name, top, expected_protein)
    assert abs(top["q_value"] - expected_q) < 1e-9


def check_comorbidity(disease_name, index):
    """Top comorbid disease must be the (lowest p-value, then highest z-score) row."""
    doid = _doid_for_index(index)
    best = None

    for zip_path in ZIP_DIR.glob("allov-*.zip"):
        with zipfile.ZipFile(zip_path) as z:
            matches = [n for n in z.namelist() if n.endswith(f"/{index}_ov.txt")]

            if not matches:
                continue

            for line in z.read(matches[0]).decode("utf-8").splitlines():
                parts = line.split()

                if len(parts) < 9 or parts[1] == doid:
                    continue

                row = (float(parts[6]), -float(parts[5]), parts[1])

                if best is None or row < best:
                    best = row
            break

    assert best is not None, f"no comorbidity data for index {index}"
    expected_p, _, expected_doid = best

    result = get_comorbid_diseases(index, top_k=1)
    top = result[0]
    assert top["doid"] == expected_doid, (disease_name, top, expected_doid)
    assert abs(top["p_value"] - expected_p) < 1e-12


def check_drug_matching(disease_name, index):
    """Top drug's matched-target count must equal the max achievable by any
    drug against this disease's MOA proteins."""
    moa = lemedisco_tool(disease_name, top_k=100, disease_index=str(index))
    proteins = moa["proteins"]
    protein_set = {p["protein"].upper() for p in proteins}

    best_count = 0
    best_drugs = set()

    with open(DRUG_FILE, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")

            if len(parts) < 5:
                continue

            targets = {t.split("|")[0].strip().upper() for t in parts[3].split() if t}
            count = len(targets & protein_set)

            if count > best_count:
                best_count, best_drugs = count, {parts[0]}
            elif count == best_count and count > 0:
                best_drugs.add(parts[0])

    result = drug_matching_tool(proteins, top_k=len(proteins))
    top = result[0]
    assert top["matched_target_count"] == best_count, (disease_name, top, best_count)
    assert top["drug_id"] in best_drugs, (disease_name, top, best_drugs)


def check_medicascy(disease_name, index):
    """Top predicted drug must have the highest z-score in that disease's column."""
    column = index - 1
    best_score, best_drugs = None, set()

    with gzip.open(MEDICASCY_FILE, "rt", encoding="utf-8") as f:
        for line in f:
            parts = line.split()

            if len(parts) < 3609:
                continue

            score = float(parts[column])
            drug_id = parts[-1]

            if best_score is None or score > best_score:
                best_score, best_drugs = score, {drug_id}
            elif score == best_score:
                best_drugs.add(drug_id)

    result = medicascy_drug_matching_tool(index, top_k=1)
    top = result[0]
    assert abs(top["medicascy_zscore"] - best_score) < 1e-9, (disease_name, top, best_score)
    assert top["drug_id"] in best_drugs, (disease_name, top, best_drugs)


def _phenocauz_raw_proteins(symptom):
    with open(PHENOCAUZ_FILE, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")

            if len(parts) >= 4 and parts[1].strip().lower() == symptom.lower():
                return set(parts[3].split("|"))

    raise AssertionError(f"{symptom!r} not found in PHENOCAUZ data")


def check_phenocauz_single(symptom):
    expected = _phenocauz_raw_proteins(symptom)
    result = phenocauz_tool([symptom], protein_top_k=len(expected) + 10)
    actual = {p["protein"] for p in result["ranked_proteins"]}
    assert actual == expected, (symptom, len(actual), len(expected))
    assert all(p["symptom_frequency"] == 1 for p in result["ranked_proteins"])


def check_phenocauz_overlap(symptom_a, symptom_b):
    expected_overlap = _phenocauz_raw_proteins(symptom_a) & _phenocauz_raw_proteins(symptom_b)
    result = phenocauz_tool([symptom_a, symptom_b], protein_top_k=len(expected_overlap) + 10)
    actual_overlap = {
        p["protein"] for p in result["ranked_proteins"] if p["symptom_frequency"] == 2
    }
    assert actual_overlap == expected_overlap, (
        symptom_a, symptom_b, len(actual_overlap), len(expected_overlap)
    )


CASES = [
    ("lemedisco MOA: Type 2 diabetes mellitus", check_lemedisco_moa, ("Type 2 diabetes mellitus", 3411)),
    ("lemedisco MOA: Breast cancer", check_lemedisco_moa, ("Breast cancer", 1612)),
    ("comorbidity: Migraine with aura", check_comorbidity, ("Migraine with aura", 804)),
    ("comorbidity: Pulmonary hypertension", check_comorbidity, ("Pulmonary hypertension", 3006)),
    ("drug matching: Type 2 diabetes mellitus", check_drug_matching, ("Type 2 diabetes mellitus", 3411)),
    ("drug matching: Breast cancer", check_drug_matching, ("Breast cancer", 1612)),
    ("medicascy: Renal hypertension", check_medicascy, ("Renal hypertension", 971)),
    ("medicascy: Malignant hypertension", check_medicascy, ("Malignant hypertension", 999)),
]


def main():
    for label, fn, args in CASES:
        fn(*args)
        print(f"ok: {label}")

    check_phenocauz_single("headache")
    print("ok: phenocauz single symptom: headache")

    check_phenocauz_overlap("headache", "fever")
    print("ok: phenocauz overlap: headache + fever")

    print(f"{len(CASES) + 2} checks passed")


if __name__ == "__main__":
    main()
