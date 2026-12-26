"""SE-6: corrección a CERES con error dependiente de la longitud de onda. Pesos de Golden, prueba en Florianópolis.

Protocolo escrito antes de calcular: articulo/PROTOCOLO_SE6.md. Salida: results/wavelength_weighted.json.
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
import model as M
import validate_ground as V
import validate_second_site as W2

HERE = Path(__file__).resolve().parent
W, PAR, LAM = M.W, M.PAR, M.LAM
FOLDS = [(1, 5, 9), (2, 6, 10), (3, 7, 11), (4, 8, 12)]


def weighted(E, par, w, iters=60):
    """Variante A: Z = E exp(w(a + b p)), con p la fracción visible del nodo. Newton amortiguado sobre el dual cóncavo."""
    p = PAR / W; G = W @ E; y = np.stack([G, par]); a = np.zeros((2, E.shape[1])); B = np.stack([np.ones_like(p), p])
    w = w / w.max()
    z = lambda a: E * np.exp(np.clip(w[:, None] * (B.T @ a), -50, 50))
    dual = lambda a, Z: (a * y).sum(0) - ((W / w)[:, None] * (Z - E)).sum(0)
    Z = z(a)
    for _ in range(iters):
        r = y - np.stack([W @ Z, PAR @ Z])
        if (np.abs(r) / G).max() < 1e-11:
            break
        H = np.einsum("ik,jk,kh->hij", B, B, (W * w)[:, None] * Z); s = np.linalg.solve(H, r.T[:, :, None])[:, :, 0].T
        t = np.ones(E.shape[1]); f0 = dual(a, Z); g = (r * s).sum(0)
        for _ in range(40):
            Zn = z(a + t * s); bad = ~(dual(a + t * s, Zn) >= f0 + 1e-4 * t * g - 1e-9 * G)
            if not bad.any():
                break
            t = np.where(bad, t / 2, t)
        a = a + t * s; Z = z(a)
    return Z, (np.abs(y - np.stack([W @ Z, PAR @ Z])) / G).max(0)


def covariance(E, par, K, steps=8, iters=40):
    """Variante B: desviación logarítmica de norma mínima en K que cumple total y PAR.

    Gauss-Newton con continuación: el objetivo de PAR pasa del valor del modelo al de CERES en `steps` pasos, y se acorta el paso
    que no reduce el residuo. En el punto fijo d = K H'nu, que es la condición de primer orden.
    """
    G = W @ E; d = np.zeros_like(E); p0 = PAR @ E; C = np.stack([W, PAR]); res = lambda d, y: y - (C @ (E * np.exp(d))).T
    for q in np.arange(1, steps + 1) / steps:
        y = np.stack([G, p0 + q * (par - p0)], 1)
        for _ in range(iters):
            H = C[:, :, None] * (E * np.exp(d)); KH = np.einsum("kl,ilh->ikh", K, H); A = np.einsum("ikh,jkh->hij", H, KH)
            r = res(d, y); s = np.einsum("ikh,hi->kh", KH, np.linalg.solve(A, (r + np.einsum("ikh,kh->hi", H, d))[:, :, None])[:, :, 0]) - d
            if (np.abs(r) / G[:, None]).max() < 1e-11 and np.abs(s).max() < 1e-8:
                break
            t = np.ones(E.shape[1]); f0 = (np.abs(r) / G[:, None]).max(1)
            for _ in range(20):
                f = (np.abs(res(d + t * s, y)) / G[:, None]).max(1); bad = ~(f <= np.maximum(2 * f0, 1e-3))
                if not bad.any():
                    break
                t = np.where(bad, t / 2, t)
            d = d + t * s
    return E * np.exp(d), (np.abs(res(d, y)) / G[:, None]).max(1)


def moments(d, w):
    """d: (nodo, hora). Devuelve w(λ) y K de las horas dadas."""
    return (d ** 2 @ w) / w.sum(), (d * w) @ d.T / w.sum() + 1.


def metrics(E, X, energy_min=40.):
    """Factor de ventana por hora, error y peso (E medido en 1 nm; X: variantes en la malla del modelo)."""
    WL = W2.WL; T = V._band(E, WL, 300, 1100); w = np.where(T > energy_min, T, 0.); out = {}
    x, y = M.am15g(); m = (x >= 300) & (x <= 1100); I = {k: V._interp_1nm(v, WL) for k, v in X.items()}; Tk = {k: V._band(v, WL, 300, 1100) for k, v in I.items()}
    for t in V.TECH:
        s = np.interp(WL, LAM, V.S[t]); ref = np.trapezoid(y[m] * np.interp(x[m], LAM, V.S[t]), x[m]) / np.trapezoid(y[m], x[m]); j = np.trapezoid(E * s, WL, axis=1) / ref
        out[t] = dict(measured=(j, T), **{k: (np.trapezoid(I[k] * s, WL, axis=1) / ref, Tk[k]) for k in X})
    return out, w


def summary(mt, w, week, n=4000):
    u = np.unique(week); rng = np.random.default_rng(20261226); c = np.array([np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u)) for _ in range(n)])
    add = lambda x: c @ np.array([x[week == k].sum() for k in u]); ci = lambda x: [float(q) for q in np.percentile(x, [2.5, 97.5])]; R = {}
    for t, d in mt.items():
        j, T = d["measured"]; f = j / np.maximum(T, 1e-9); R[t] = dict(measured=float(j.sum() / T.sum())); se = {k: w * (v[0] / v[1] - f) ** 2 for k, v in d.items() if k != "measured"}
        for k in se:
            q = d[k]; R[t][k] = dict(mean=float(q[0].sum() / q[1].sum()), diff=float(q[0].sum() / q[1].sum() - j.sum() / T.sum()), rmse=float(np.sqrt(se[k].sum() / w.sum())))
            for b in ("free", "proj"):
                if k != b:
                    R[t][k][f"change_vs_{b}"] = float(np.sqrt(se[k].sum() / se[b].sum()) - 1); R[t][k][f"change_vs_{b}_ci"] = ci(np.sqrt(add(se[k]) / add(se[b])) - 1)
    return R


def site_inputs(p, zen, doy):
    h = V._power_inputs(p.assign(zen=zen, doy=doy)); b, d, _ = M.Spectra()(h); par = p.ALLSKY_SFC_PAR_TOT.to_numpy(float); bp, dp, _, _ = M.project(b, d, par)
    return b + d, bp + dp, par


def run(data, out):
    raw = pd.read_parquet(data / "srrl_hourly_2023.parquet"); w16 = np.arange(300, 1651.); col = [f"MS-7XX Spectra ({int(l)} nm) [W/m^2/nm]" for l in w16]
    g = raw[(raw["Global CMP22 (vent/cor) [W/m^2]"] > 10) & (raw[col] >= -.01).all(axis=1)].rename(columns={**{c: str(int(l)) for c, l in zip(col, W2.WL)}, "n_wiser": "n"})[[*[str(int(l)) for l in W2.WL], "n"]]
    E, p, zen, doy = W2.site(g, pd.read_parquet(data / "golden_power_2023.parquet"), V.LAT, V.LON)
    full = np.maximum(raw.loc[p.index, col].to_numpy(float), 0); ghi = raw.loc[p.index, "Global CMP22 (vent/cor) [W/m^2]"].to_numpy(float); tot = np.trapezoid(full, w16, axis=1); q = tot / ghi
    ok = (q > V.CHECK[0]) & (q < V.CHECK[1]); F, P, par = site_inputs(p, zen, doy); month = p.index.month.to_numpy()
    # error logarítmico de forma en los nodos del modelo
    n = LAM <= 1650; F1 = V._interp_1nm(F, w16); fm = np.array([np.interp(LAM[n], w16, e) for e in full]).T / np.maximum(tot, 1e-9); fs = F[n] / np.trapezoid(F1, w16, axis=1)
    d = np.zeros_like(F); d[n] = np.clip(np.log(np.maximum(fm, 1e-12) / np.maximum(fs, 1e-12)), -1, 1); d[~n] = d[n & (LAM >= 1500)] .mean(0)
    kc = p.ALLSKY_SFC_SW_DWN.to_numpy(float) / p.CLRSKY_SFC_SW_DWN.to_numpy(float); o = ok & (kc < .6); X = dict(measured=full, free=F1, proj=V._interp_1nm(P, w16))
    overcast = {f"{a}-{b}": {k: float(V._band(v[o], w16, a, b).sum() / V._band(v[o], w16, 300, 1650).sum()) for k, v in X.items()} for a, b in ((300, 400), (400, 700), (700, 1100), (1100, 1650))}
    use = ok & (ghi > 50); A = np.zeros_like(F); B = np.zeros_like(F)
    for m in FOLDS:
        te = np.isin(month, m); wv, K = moments(d[:, use & ~te], tot[use & ~te]); A[:, te], ra = weighted(F[:, te], par[te], wv); B[:, te], rb = covariance(F[:, te], par[te], K); print("cierre", ra.max(), rb.max())
    wk = lambda i: ((i - i.min().normalize()).days // 7).to_numpy()
    mt, w = metrics(E, dict(free=F, proj=P, weighted=A, covariance=B)); w = np.where(ok, w, 0.); mt = {t: {k: (np.where(ok, a, 0.), np.where(ok, b, 1e-12)) for k, (a, b) in v.items()} for t, v in mt.items()}
    r = dict(golden_overcast=dict(hours=int(o.sum()), shares=overcast), golden_cv=summary(mt, w, wk(p.index)))
    r["score"] = {k: float(np.mean([1 + r["golden_cv"][t][k]["change_vs_free"] for t in V.TECH])) for k in ("proj", "weighted", "covariance")}; r["selected"] = min(("weighted", "covariance"), key=r["score"].get)
    # factor sobre la irradiancia total en Golden (tabla 2), también en validación cruzada
    r["golden_broadband"] = {}
    for t in V.TECH:
        jm = np.trapezoid(full * np.interp(w16, LAM, V.S[t]), w16, axis=1); r["golden_broadband"][t] = dict(measured=float(jm[ok].sum() / ghi[ok].sum()))
        for k, X in dict(free=F, proj=P, weighted=A, covariance=B).items():
            a, b = (W * V.S[t]) @ X, W @ X; r["golden_broadband"][t][k] = dict(mean=float(a[ok].sum() / b[ok].sum()), rmse=float(np.sqrt(np.average((a / b - jm / ghi)[use] ** 2, weights=tot[use]))))
    wv, K = moments(d[:, use], tot[use]); r["weights"] = dict(wavelength=LAM.tolist(), w=(wv / wv.max()).tolist())
    print(json.dumps(r["score"]), r["selected"])
    E, p, zen, doy = W2.site(pd.read_parquet(data / "florianopolis_hourly.parquet"), pd.read_parquet(data / "florianopolis_power.parquet"), W2.LAT, W2.LON); F, P, par = site_inputs(p, zen, doy)
    A, ra = weighted(F, par, wv); B, rb = covariance(F, par, K); mt, w = metrics(E, dict(free=F, proj=P, weighted=A, covariance=B)); r["florianopolis"] = summary(mt, w, wk(p.index)); r["closure"] = [float(ra.max()), float(rb.max())]; r["unresolved_hours"] = int((rb > 1e-6).sum())
    s = r["florianopolis"]; k = r["selected"]; r["success"] = bool(all(s[t][k]["change_vs_free_ci"][1] < 0 for t in ("g145", "g160", "g175")) and s["cSi"][k]["change_vs_free"] <= 0)
    (out / "wavelength_weighted.json").write_text(json.dumps(r, indent=1)); return r


if __name__ == "__main__":
    r = run(HERE / "data", HERE / "results"); print("cierre", r["closure"])
    for s in ("golden_cv", "florianopolis"):
        print("\n" + s)
        for t, d in r[s].items():
            print(t, "%.4f" % d["measured"], *[f"| {k} {v['diff']:+.4f} rmse {v['rmse']:.4f} " + (f"({100*v['change_vs_free']:+.0f}% [{100*v['change_vs_free_ci'][0]:.0f},{100*v['change_vs_free_ci'][1]:.0f}])" if k != "free" else "") for k, v in d.items() if k != "measured"])
    print("\nGolden, irradiancia total"); [print(t, "%.4f" % d["measured"], {k: (round(v["mean"], 4), round(v["rmse"], 4)) for k, v in d.items() if k != "measured"}) for t, d in r["golden_broadband"].items()]
    print("ÉXITO" if r["success"] else "NO CUMPLE")
