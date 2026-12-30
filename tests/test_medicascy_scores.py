"""Checks for the MEDICASCY z-score file parser. Run: python tests/test_medicascy_scores.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from tools.drug_matching import load_medicascy_scores, medicascy_drug_matching_tool


def main():
    rows = load_medicascy_scores()

    assert len(rows) == 2095, f"expected 2095 drugs, got {len(rows)}"

    for drug_id, scores in rows[:5]:
        assert drug_id.startswith("DB"), f"unexpected drug id format: {drug_id!r}"
        assert len(scores) == 3608, f"expected 3608 scores, got {len(scores)}"

    drug_ids = {drug_id for drug_id, _ in rows}
    assert "DB00006" in drug_ids, "expected drug DB00006 to be present"
    assert len(drug_ids) == len(rows), "duplicate drug ids found"

    # Diabetes mellitus is disease index 3410 in drug_indication_comb_cls_indication.ind.
    ranked = medicascy_drug_matching_tool("3410", top_k=5)
    assert len(ranked) == 5
    scores = [d["medicascy_zscore"] for d in ranked]
    assert scores == sorted(scores, reverse=True), "results must be sorted descending"
    assert all(d["drug_name"] for d in ranked), "every result must have a resolved name"

    print(f"{len(rows)} drugs loaded; top drug for diabetes: "
          f"{ranked[0]['drug_name']} (z={ranked[0]['medicascy_zscore']:.3g})")
    print("All checks passed")


if __name__ == "__main__":
    main()
