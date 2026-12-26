"""Acuerdo entre CERES/modelo y Global Solar Atlas por tercios. No ordena lugares."""
import json
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
PAIRS = {"ghi": ("ghi_total", "GHI"), "pv": ("pv", "PVOUT")}


def classify(a, b, q=1 / 3):
    """both_high / both_low: las dos fuentes en la fracción extrema q; opposite: extremos contrarios; mixed: el resto."""
    k = round(q * len(a)); ra, rb = a.rank(method="first"), b.rank(method="first"); n = len(a)
    ha, hb, la, lb = ra > n - k, rb > n - k, ra <= k, rb <= k
    z = pd.Series("mixed", index=a.index); z[ha & hb] = "both_high"; z[la & lb] = "both_low"; z[(ha & lb) | (la & hb)] = "opposite"
    return z


def main():
    d = pd.read_csv(HERE / "results/atlas_contrast.csv"); out = d[["cell", "lat", "lon"]].copy(); r = {"cells": len(d)}
    for n, (a, b) in PAIRS.items():
        out[n] = classify(d[a], d[b]); r[n] = {}
        r[n]["spread"] = {s: float(d[c].max() / d[c].min() - 1) for s, c in (("model", a), ("atlas", b))}
        for nm, q in (("quarter", .25), ("third", 1 / 3), ("half", .5)):
            k = round(q * len(d)); r[n][nm] = {**classify(d[a], d[b], q).value_counts().to_dict(), "k": k, "chance": k * k / len(d)}
        r[n]["high_cells"] = d[out[n] == "both_high"][["lat", "lon"]].values.tolist(); r[n]["low_cells"] = d[out[n] == "both_low"][["lat", "lon"]].values.tolist(); r[n]["opposite_cells"] = d[out[n] == "opposite"][["lat", "lon"]].values.tolist()
    out.to_csv(HERE / "results/zones.csv", index=False); (HERE / "results/zones.json").write_text(json.dumps(r, indent=1)); return r


if __name__ == "__main__":
    print(json.dumps(main()))
