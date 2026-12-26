"""Contraste con Global Solar Atlas según el viento usado. La referencia usa un viento uniforme."""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
import model as M
from zones import classify

HERE = Path(__file__).resolve().parent


def main(cache, out):
    g = pd.read_csv(HERE / "data/grid.csv"); a = pd.read_csv(out / "atlas_contrast.csv").set_index("cell"); rows = []
    for c in g.cell:
        h = pd.read_parquet(cache / f"hourly_{c:02d}.parquet", columns=["poa", "ta", "ws", "ws_cell", "ws2", "J_cSi"])
        G, ta, J = (h[k].to_numpy(float) for k in ("poa", "ta", "J_cSi"))
        F = {k: (J * M.pv_state(G, ta, h[k].to_numpy(float))[1]).sum() / J.sum() for k in ("ws", "ws_cell", "ws2")}
        rows.append(dict(cell=c, calm2=float((h.ws2 < .05).mean()), w2=h.ws2.mean(), w_cell=h.ws_cell.mean(), **{f"F_{k}": v for k, v in F.items()}))
    d = pd.DataFrame(rows).set_index("cell"); x = a.join(d); top = lambda s: set(s.sort_values(ascending=False).index[:10]); r = {}
    for k in ("ws", "ws_cell", "ws2"):
        p = x.pv * x[f"F_{k}"] / x.F_ws; z = classify(p, x.PVOUT).value_counts()
        r[k] = dict(r=float(np.corrcoef(p, x.PVOUT)[0, 1]), top10=len(top(p) & top(x.PVOUT)), opposite=int(z.get("opposite", 0)), both_high=int(z.get("both_high", 0)),
                    both_low=int(z.get("both_low", 0)), national_F=float((d[f"F_{k}"] * g.set_index("cell").weight).sum()))
    r["r_ratio_wind"] = float(np.corrcoef(x.pv * x.F_ws_cell / x.F_ws / x.PVOUT, x.w_cell)[0, 1])
    r["cells_calm_over_90"] = int((d.calm2 > .9).sum()); r["cells_wind2_below_half"] = int((d.w2 < .5).sum())
    (out / "wind_contrast.json").write_text(json.dumps(r, indent=1)); return r


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--cache", type=Path, required=True); p.add_argument("--results", type=Path, default=HERE / "results"); p = p.parse_args()
    print(json.dumps(main(p.cache, p.results)))
