"""Genera ../articulo/resultados.tex desde los resultados y compila el PDF."""
import argparse, json, subprocess
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent


def main(r, compile_):
    ver = json.loads((r / "verification.json").read_text()); assert all(v["ok"] for v in ver.values())
    m = json.loads((r / "metrics.json").read_text()); rd = lambda n, **k: pd.read_csv(r / f"{n}.csv", **k)
    b, t, p, s, a, e, y, c, au = rd("bands"), rd("technology", index_col=0), rd("par_classes"), rd("sensitivity", index_col=0), rd("allocation"), rd("era5_sites"), rd("month_bands", index_col=0), rd("cells"), rd("audit")
    o = {}; mac = lambda n, v: o.__setitem__(n, v); v = m["validation"]; d = m["decomposition"]; pc = lambda x, k=1: f"{100*x:.{k}f}"; n0 = lambda x: f"{x:.0f}"
    ci = lambda k, f=".0f": f"{m[k]['mean']:{f}} (95\\% interval {m[k]['lo']:{f}}--{m[k]['hi']:{f}})"
    mac("NSpec", f"{au.used.sum()/1e6:.2f}"); mac("EnergyUsed", pc(m["energy_used"])); mac("GHI", n0(m["ghi_total"])); mac("POA", n0(m["poa"]["mean"])); mac("POACI", ci("poa")); mac("PVCI", ci("pv")); mac("HeatCI", ci("heat"))
    mac("PV", n0(m["pv"]["mean"])); mac("Heat", n0(m["heat"]["mean"])); mac("PVEff", pc(m["pv_eff"])); mac("HeatEff", pc(m["heat_eff"])); mac("CVPV", pc(m["pv"]["cv"])); mac("CVHeat", pc(m["heat"]["cv"])); mac("CloudLoss", pc(1 - m["ghi"]["mean"] / m["ghi_c"]["mean"]))
    B = b.set_index("band"); H, V, Q = B.horizontal_share, B.pv_share, B.heat_share; nir = ["700-900", "900-1100"]; sw = ["1100-1400", "1400-2500", "2500-4000"]
    for n, k in (("UV", ["300-400"]), ("Vis", ["400-700"]), ("NIR", nir), ("SW", sw)): mac("H" + n, pc(H[k].sum())); mac("P" + n, pc(V[k].sum())); mac("Q" + n, pc(Q[k].sum())); mac("T" + n, pc(B.poa_share[k].sum()))
    mac("PMain", pc(V[["400-700"] + nir].sum(), 0)); mac("QMain", pc(Q[["400-700"] + nir].sum(), 0)); mac("GMain", pc(B.poa_share[["400-700"] + nir].sum(), 0))
    mac("VisGain", pc(B.pv["400-700"] / B.poa["400-700"])); mac("NIRGain", pc(B.pv["700-900"] / B.poa["700-900"]))
    mac("LS", n0(m["lambda_star"])); mac("LSMon", f"{min(m['lambda_star_months']):.0f}--{max(m['lambda_star_months']):.0f}"); mac("LSCell", f"{m['lambda_star_cells'][0]:.0f}--{m['lambda_star_cells'][1]:.0f}"); mac("Beyond", pc(m["share_beyond"])); mac("LossBeyond", pc(m["loss_beyond"])); mac("HeatBeyond", pc(m["heat_beyond_share"], 0))
    mac("ExactGain", pc(ver["filter_gain_exact_vs_linear"]["independent"])); mac("Penalty", pc(m["heating_penalty_total"])); mac("MargMax", pc(m["marg_max"], 0)); mac("MargMaxL", n0(m["marg_max_lambda"])); mac("MargBeyond", f"{100*m['marg_beyond_mean']:.1f}".replace("-", "$-$"))
    for k, n in (("radiation", "R"), ("pv", "P"), ("heat", "Q")): z = m["quantiles"][k]; mac(f"Med{n}", n0(z[2])); mac(f"Rng{n}", f"{z[0]:.0f}--{z[4]:.0f}")
    i = m["si_ideal"]; mac("GapBelow", pc(i["below"])); mac("GapTherm", pc(i["thermal"])); mac("GapUse", pc(i["remaining"])); mac("GapNm", n0(i["gap_nm"]))
    mac("MSi", f"{t.annual['cSi']:.3f}"); mac("MWide", f"{t.annual['g175']:.3f}"); mac("MSiMon", f"{t.month_min['cSi']:.3f}--{t.month_max['cSi']:.3f}"); mac("MSiCell", f"{t.cell_min['cSi']:.3f}--{t.cell_max['cSi']:.3f}"); mac("MSiOver", f"{t.kc0['cSi']:.2f}"); mac("MWideOver", f"{t.kc0['g175']:.2f}"); mac("MWideMon", f"{t.month_min['g175']:.3f}--{t.month_max['g175']:.3f}")
    mac("MSiFree", f"{s.M_cSi['no PAR constraint']:.3f}"); mac("MWideFree", f"{s.M_g175['no PAR constraint']:.3f}"); mac("MSiClear", f"{s.M_cSi['clear-sky shape, no constraint']:.3f}")
    mac("OffSi", pc(max(abs(1 - x) for x in m["offset"]["cSi"].values()))); mac("OffWide", pc(max(abs(1 - x) for x in m["offset"]["g175"].values())))
    for k, n in (("spatial", "Sp"), ("monthly", "Mo")):
        for q in ("pv", "heat"):
            for u, w in d[k][q].items(): mac(f"D{n}{q[0].upper()}{u[:3].capitalize()}", f"{100*w:.0f}".replace("-0", "0").replace("-", "$-$"))
    mac("RngPV", f"{d['spatial']['range_pv'][0]:.0f}--{d['spatial']['range_pv'][1]:.0f}"); mac("RngHeat", f"{d['spatial']['range_heat'][0]:.0f}--{d['spatial']['range_heat'][1]:.0f}"); mac("SeasPV", f"{d['monthly']['range_pv'][1]/d['monthly']['range_pv'][0]:.2f}"); mac("SeasHeat", f"{d['monthly']['range_heat'][1]/d['monthly']['range_heat'][0]:.2f}"); mac("ZeroHeat", pc(d["zero_heat_energy"]))
    mac("VisLow", pc((y["400-700"] / y.sum(axis=1)).min())); mac("VisHigh", pc((y["400-700"] / y.sum(axis=1)).max())); mac("MonMax", n0(y.sum(axis=1).max())); mac("MonMin", n0(y.sum(axis=1).min()))
    mac("RngGHI", f"{c[c.fraction>=.2].ghi_total.min():.0f}--{c[c.fraction>=.2].ghi_total.max():.0f}")
    x = v["par_free"]; z = v["par_clear_shape"]; mac("ParBias", f"$-${abs(100*x['bias']):.1f}"); mac("ParRmse", pc(x["rmse"])); mac("ClrBias", f"$-${abs(100*z['bias']):.1f}"); mac("ClrRmse", pc(z["rmse"])); mac("ParClearSky", f"$-${abs(100*v['par_clear_sky']['bias']):.1f}"); mac("UvaBias", pc(abs(v["uva"]["bias"]), 0)); mac("RawClear", pc(v["raw_clear_ratio"] - 1)); mac("Clipped", pc(v["clipped_energy"])); mac("CodR", f"{v['tau_vs_cod_spearman']:.2f}")
    ux = json.loads((r / "ultraviolet_variant.json").read_text()); assert ux["electricity_change"] < 0 and ux["unsolved_energy"] == 0; w3 = ux["allocation_w03"]
    mac("UvaPV", pc(-ux["electricity_change"])); mac("UvaMed", f"{ux['factors']['ultraviolet'][1]:.2f}"); mac("UvaShA", pc(ux["shares_reference"][0])); mac("UvaShB", pc(ux["shares_three_bands"][0]))
    mac("UvaRatio", f"{ux['heat_to_electricity'][1]:.1f}"); mac("UvaEmpty", f"{ux['collector_alone_from_w'][1]:.2f}"); mac("UvaVal", pc(w3["value"] - 1, 0)); mac("UvaLS", f"{s.lambda_star['ultraviolet of CERES as third band']:.0f}")
    mac("FacU", f"{v['factors']['u'][0]:.2f}--{v['factors']['u'][2]:.2f}"); mac("FacV", f"{v['factors']['v'][0]:.2f}--{v['factors']['v'][2]:.2f}")
    q = v["aeronet"]; mac("AeDays", str(q["days"])); mac("AePW", f"{q['pw_obs']:.2f}"); mac("AePWB", f"{q['pw_bias']:.2f}"); mac("AePWR", f"{q['pw_r']:.2f}"); mac("AeAOD", f"{q['aod_obs']:.2f}"); mac("AeAODB", f"{q['aod_bias']:.2f}"); mac("AeAODR", f"{q['aod_r']:.2f}")
    q = v["gsa"]; mac("GsaDiffC", pc(q["atlas"] / q["power_2001_2018"] - 1)); mac("GsaRC", f"{q['r_2001_2018']:.2f}"); mac("GsaPow", n0(q["power"])); mac("GsaAtl", n0(q["atlas"])); mac("GsaDiff", pc(q["atlas"] / q["power"] - 1)); mac("GsaR", f"{q['r']:.2f}"); mac("GsaY", n0(q["yield_model"])); mac("GsaYA", n0(q["yield_atlas"])); mac("GsaYR", f"{q['r_yield']:.2f}"); mac("GsaTop", str(q["top_overlap"])); mac("GsaCells", str(q["cells"])); mac("GsaChance", f"{100/q['cells']:.1f}"); mac("GsaLoss", pc(1 - q["yield_atlas"] / q["yield_model"], 0))
    Z = json.loads((r / "zones.json").read_text())
    for k, n in (("ghi", "G"), ("pv", "P")):
        for q, u in (("quarter", "Q"), ("third", "T"), ("half", "H")):
            for w, l in (("both_high", "Hi"), ("both_low", "Lo"), ("opposite", "Op")): mac(f"Zon{n}{u}{l}", str(Z[k][q].get(w, 0)))
        mac(f"Zon{n}SprM", pc(Z[k]["spread"]["model"], 0)); mac(f"Zon{n}SprA", pc(Z[k]["spread"]["atlas"], 0))
    mac("ZonK", str(Z["pv"]["third"]["k"])); mac("ZonCh", f"{Z['pv']['third']['chance']:.1f}")
    mac("EraD", f"{e.r_daily.min():.2f}--{e.r_daily.max():.2f}"); mac("EraA", f"{e.r_annual.min():.2f}--{e.r_annual.max():.2f}"); k = 100 * (e.era5 / e.power - 1); mac("EraB", f"$-${abs(k.min()):.1f} to {k.max():.1f}")
    A = a.set_index("w"); mac("AlloHi", n0(A.hi[.0805])); mac("AlloHeat", pc(A.heat[.0805], 1)); mac("AlloPV", pc(A.pv[.0805] - 1, 1)); mac("AlloLoT", n0(A.lo[.3])); mac("AlloHiT", n0(A.hi[.3])); mac("AlloPVT", pc(A.pv[.3], 0)); mac("AlloHeatT", pc(A.heat[.3], 0)); mac("AlloVal", pc(A.value[.3] - 1, 0)); mac("AlloEmpty", f"{a[a['empty']].w.min():.2f}")
    W_ = json.loads((r / "wind_contrast.json").read_text()); mac("WindU", f"{json.loads((HERE / 'config.json').read_text())['wind_uniform_ms']:.1f}"); mac("WindRCell", f"{W_['ws_cell']['r']:.2f}"); mac("WindRTwo", f"{W_['ws2']['r']:.2f}")
    mac("WindTopCell", W_["ws_cell"]["top10"]); mac("WindOpCell", W_["ws_cell"]["opposite"]); mac("WindCorr", f"{W_['r_ratio_wind']:.2f}"); mac("WindCalm", W_["cells_calm_over_90"]); mac("WindLow", W_["cells_wind2_below_half"])
    rng = lambda col: f"{s[col].min():.0f}--{s[col].max():.0f}"; mac("SensLS", rng("lambda_star")); mac("SensMain", f"{100*s.pv_400_1100.min():.1f}--{100*s.pv_400_1100.max():.1f}"); mac("SensLoss", f"{100*s.loss_beyond.min():.1f}--{100*s.loss_beyond.max():.1f}"); mac("SensHeat", f"{100*s.heat_eff.min():.0f}--{100*s.heat_eff.max():.0f}"); mac("SensN", str(len(s) - 1))
    x = json.loads((r / "review_checks.json").read_text()); z = rd("threshold_cases", index_col=0); hb = z[z.index.str.startswith("heat balance")]; mo = rd("months"); mo["pv"] = .2 * mo.jf / 1e3
    mac("HeatLost", pc(x["heat_lost_without_beyond"], 0)); mac("HeatAlone", pc(x["heat_from_beyond_alone"], 0)); mac("ClipMax", f"{100*max(abs(p-q) for p, q in zip(x['shares_all'], x['shares_without_clipped'])):.2f}")
    mac("ThrEdge", n0(z.lambda_star.iloc[0])); mac("ThrHB", f"{hb.lambda_star.min():.0f} and {hb.lambda_star.max():.0f}"); mac("ThrLoss", f"{100*hb.loss_beyond.min():.1f} and {100*hb.loss_beyond.max():.1f}")
    worst = mo.loc[mo.heat.idxmin()]; mac("RatioHP", f"{m['heat']['mean']/m['pv']['mean']:.1f}"); sho = 92780 * 11630 / (0.621 * 1792889); hot = 0.878 * sho  # BEU 2023, tables 5.3 and 6.3: toe of showers, share and number of households, efficiency
    mac("ShowerE", f"{sho:.0f}"); mac("ShowerH", f"{hot:.0f}"); mac("ShowerC", f"{hot/m['heat']['mean']:.1f}"); mac("ShowerP", f"{sho/m['pv']['mean']:.1f}"); mac("ShowerW", f"{hot/12/worst.heat:.1f}"); q = s.heat_eff / s.pv_eff; mac("RatioRng", f"{q.min():.1f} and {q.max():.1f}"); mac("RatioEff", f"{m['heat']['mean']/m['pv']['mean']*20/23:.1f}"); mac("WorstHeat", n0(worst.heat)); mac("WorstHeatPct", pc(worst.heat / mo.heat.max(), 0)); mac("WorstPV", n0(worst.pv)); mac("WorstRatio", f"{worst.heat/worst.pv:.1f}"); assert worst.m == 6
    out = ["% Generado por build_article.py. No editar."] + [f"\\newcommand{{\\{k}}}{{{w}}}" for k, w in o.items()]
    rows = lambda n, L: out.append("\\newcommand{\\" + n + "}{" + "\n".join(x + r" \\" for x in L) + "}")
    lab = lambda x: x.replace("-", "--"); neg = lambda x, k=1: f"{x:.{k}f}".replace("-", "$-$")
    rows("BandRows", [f"{lab(z.band)} & {z.horizontal:.0f} & {pc(z.horizontal_share)} & {pc(z.poa_share)} & {pc(z.pv_share)} & {pc(z.heat_share)} & {neg(100*z.pv_marginal)} & {pc(z.heat_eff)}" for z in b.itertuples()])
    nm = {"cSi": "Crystalline silicon (measured response)", "g115": "Idealised absorber, 1.15 eV", "g145": "Idealised absorber, 1.45 eV", "g160": "Idealised absorber, 1.60 eV", "g175": "Idealised absorber, 1.75 eV"}
    rows("TechRows", [f"{nm[k]} & {z.annual:.3f} & {z.month_min:.3f}--{z.month_max:.3f} & {z.cell_min:.3f}--{z.cell_max:.3f} & {z.kc0:.3f} & {z.kc3:.3f}" for k, z in t.iterrows()])
    fix = lambda k: (k[0].upper() + k[1:]).replace("%", "\\%").replace(" um", "~\\textmu m").replace("5 C", "5~\\textdegree C").replace("0 C", "0~\\textdegree C").replace("-0.", "$-$0.")
    rows("SensRows", [f"{fix(k)} & {z.M_cSi:.3f} & {z.M_g175:.3f} & {pc(z.pv_eff)} & {pc(z.heat_eff)} & {z.lambda_star:.0f} & {pc(z.loss_beyond,2)} & {pc(z.pv_400_1100)}" for k, z in s.iterrows()])
    tx = {"Asunción": "Asunci\\'on", "Encarnación": "Encarnaci\\'on", "Concepción": "Concepci\\'on", "Bahía Negra": "Bah\\'{\\i}a Negra"}
    rows("SiteRows", [f"{tx.get(z.site, z.site)} & {z.power:.0f} & {z.era5:.0f} & {z.atlas:.0f} & {z.r_daily:.2f} & {z.rmse_daily:.2f} & {z.r_annual:.2f}" for z in e.itertuples()])
    art = HERE.parent / "articulo"; (art / "resultados.tex").write_text("\n".join(out) + "\n")
    if compile_: subprocess.run(["latexmk", "-pdf", "-halt-on-error", "-interaction=nonstopmode", "articulo.tex"], cwd=art, check=True, stdout=subprocess.DEVNULL)


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--results", type=Path, default=HERE / "results"); a.add_argument("--no-compile", action="store_true"); a = a.parse_args(); main(a.results, not a.no_compile)
