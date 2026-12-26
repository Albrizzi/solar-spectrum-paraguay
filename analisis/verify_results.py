"""Controles que no reutilizan las tablas: relectura de los datos y cálculo con pvlib hora a hora."""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd, pvlib
import model as M, run_analysis as R
from sensitivity import sample, poa

HERE = Path(__file__).resolve().parent; C = M.CFG


def main(res):
    m = json.loads((res / "metrics.json").read_text()); g = pd.read_csv(HERE / "data/grid.csv"); o = {}
    # irradiación nacional directamente de los archivos
    t = sum(w * sum(pd.read_parquet(HERE.parent / f"datos/power/{c:02d}_rad_{y}.parquet", columns=["ALLSKY_SFC_SW_DWN"]).ALLSKY_SFC_SW_DWN.astype(float).sum() for y in range(2001, 2025, 6)) for c, w in zip(g.cell, g.weight)) / 24e3
    o["ghi_total"] = [t, m["ghi_total"]]
    # balances: bandas = total; calor y electricidad espectrales = horarios
    b = pd.read_csv(res / "bands.csv"); o["bands_horizontal"] = [b.horizontal.sum(), m["ghi"]["mean"]]; o["bands_pv"] = [b.pv.sum(), m["pv"]["mean"]]; o["bands_heat"] = [b.heat.sum(), m["heat"]["mean"]]; o["bands_poa"] = [b.poa.sum(), m["poa"]["mean"]]
    # muestra nueva, otra semilla; eliminar de verdad la luz de lambda > lambda* y recalcular
    d = sample(8000, 99); h = R.inputs(d); E = poa(h, d.ALLSKY_SFC_PAR_TOT.to_numpy(float), M.Spectra()); s = R.S["cSi"]; ls = m["lambda_star"]
    def power(w): return ((w * s) @ E * M.pv_state(w @ E, h["ta"], h["ws"])[1]).sum()
    p0, p1 = power(M.W), power(M.band_weights(300, ls)); o["filter_gain_exact_vs_linear"] = [p1 / p0 - 1, m["loss_beyond"]]
    o["spectral_factor_new_sample"] = [((M.W * s) @ E).sum() / (M.W @ E).sum(), pd.read_csv(res / "technology.csv").annual[0]]
    # módulo de pvlib para la temperatura de Faiman y la transposición isótropa de banda ancha
    G = M.W @ E; tc = pvlib.temperature.faiman(G, h["ta"], h["ws"], 25., 6.84); o["faiman_max_abs_diff"] = [float(abs(tc - M.pv_state(G, h["ta"], h["ws"])[2]).max()), 0.]
    beam = h["ghi"] - h["dif"]; b2 = beam * np.maximum(np.cos(np.radians(h["aoi"])), 0) / np.cos(np.radians(h["zen"])) + pvlib.irradiance.isotropic(C["tilt_deg"], h["dif"])
    o["poa_without_ground_ratio"] = [float(b2.sum() / G.sum()), 1.]
    tol = {"filter_gain_exact_vs_linear": .001, "spectral_factor_new_sample": .002, "faiman_max_abs_diff": 1e-6, "poa_without_ground_ratio": .02}
    rep = {k: dict(independent=float(a), reported=float(r), ok=bool(abs(a - r) <= tol.get(k, 1e-4 * abs(r)))) for k, (a, r) in o.items()}
    (res / "verification.json").write_text(json.dumps(rep, indent=1)); print(json.dumps(rep, indent=1)); assert all(v["ok"] for v in rep.values())


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--results", type=Path, default=HERE / "results"); main(a.parse_args().results)
