import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import analysis as A

DATA = Path(__file__).resolve().parents[1] / "data" / "original_14_trials.csv"


def test_documented_results():
    d = A.derive(A.validate(pd.read_csv(DATA)))
    r1, wins = A.rock1(d)
    assert wins == 13
    rel, fits, null = A.relative_models(d)
    assert abs(null["tau2"] - 0.0181) < 1e-4
    expected = {
        ("apoB", "Δ alone", "Δ"): (0.937, 0.034, 45), ("apoB", "Residual alone", "Residual"): (0.973, 0.31, 2),
        ("apoB", "Δ + Residual", "Δ"): (0.935, 0.022, 59), ("apoB", "Δ + Residual", "Residual"): (0.971, 0.17, 59),
        ("LDL-C", "Δ alone", "Δ"): (0.954, 0.009, 64), ("LDL-C", "Residual alone", "Residual"): (0.973, 0.13, 20),
        ("LDL-C", "Δ + Residual", "Δ"): (0.959, 0.009, 84), ("LDL-C", "Δ + Residual", "Residual"): (0.980, 0.12, 84),
        ("non-HDL-C", "Δ alone", "Δ"): (0.957, 0.011, 61), ("non-HDL-C", "Residual alone", "Residual"): (0.974, 0.12, 22),
        ("non-HDL-C", "Δ + Residual", "Δ"): (0.962, 0.011, 83), ("non-HDL-C", "Δ + Residual", "Residual"): (0.981, 0.10, 83),
    }
    for (m, model, term), (hr, p, r2) in expected.items():
        row = rel[(rel.Marker == m) & (rel.Model == model) & (rel.Term == term)].iloc[0]
        assert round(row["HR per 10 mg/dL"], 3) == hr
        assert abs(row["p"] - p) < 0.006
        assert round(row["R² (%)"]) == r2
    ab = A.absolute_models(d)
    joint = ab[ab.Model == "Δ + Residual"]
    for m, pd_, pr in (("apoB", 0.059, 0.65), ("LDL-C", 0.011, 0.36), ("non-HDL-C", 0.006, 0.28)):
        assert abs(joint[(joint.Marker == m) & (joint.Term == "Δ")]["p"].iloc[0] - pd_) < 0.0015
        assert abs(joint[(joint.Marker == m) & (joint.Term == "Residual")]["p"].iloc[0] - pr) < 0.006
    rr = A.residual_risk(d)
    a = rr[(rr.Marker == "apoB") & (rr.Model == "Residual alone")].iloc[0]
    assert round(a["Residual slope (%/yr per 10 mg/dL)"], 2) == -0.29 and round(a["p (Residual)"], 2) == 0.23
    s = rr[(rr.Marker == "apoB") & (rr.Model != "Residual alone")].iloc[0]
    assert round(s["Secondary prevention (%/yr)"], 2) == 1.41 and round(s["p (secondary)"], 3) == 0.048
    psd = A.percent_per_sd(d, fits).set_index("Marker")
    assert [round(x, 1) for x in psd["Pooled % lower risk per 1 SD"]] == [20.1, 17.4, 16.9]
    assert [round(x, 1) for x in psd["Meta-regression % per 1 SD"]] == [16.2, 13.9, 14.7]


if __name__ == "__main__":
    test_documented_results()
    print("All documented results reproduced.")
