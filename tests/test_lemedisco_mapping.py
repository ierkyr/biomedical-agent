"""Checks for the LeMeDISCO disease-mapping parser. Run: python tests/test_lemedisco_mapping.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from tools.lemedisco import parse_disease_line

CASES = {
    "1 DOID:0001816 angiosarcoma": "angiosarcoma",
    "92 DOID:0060119 pharynx cancer": "pharynx cancer",
    "90 DOID:0050908 myelodysplastic syndrome": "myelodysplastic syndrome",
    "3292 DOID:8893 C0033860 Psoriasis": "Psoriasis",
    "1863 DOID:14115 040.82 030-041 toxic_shock_syndrome": "toxic shock syndrome",
    "25 DOID:0050214 G70.80 G00-G99 Lambert-Eaton_myasthenic_syndrome":
        "Lambert-Eaton myasthenic syndrome",
    "1181 DOID:11394 C0035222 Acute respiratory distress syndrome":
        "Acute respiratory distress syndrome",
    "3 DOID:0014667 277.9 270-279 disease_of_metabolism": "disease of metabolism",
}


def main():
    for line, expected in CASES.items():
        got = parse_disease_line(line)["name"]
        assert got == expected, f"{line!r}: expected {expected!r}, got {got!r}"

    assert parse_disease_line("bad line") is None
    assert parse_disease_line("92 DOID:0060119 pharynx cancer")["doid"] == "DOID:0060119"
    print(f"{len(CASES) + 2} checks passed")


if __name__ == "__main__":
    main()
