"""Factor espectral anual de cada absorbente en Paraguay, sin y con la corrección a CERES, sobre la muestra de `sensitivity.py`."""
import argparse
import pandas as pd
import model as M
import run_analysis as R
from sensitivity import HERE, poa, sample

if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--n", type=int, default=30000); a.add_argument("--seed", type=int, default=M.CFG["seed"]); a = a.parse_args()
    d = sample(a.n, a.seed); h = R.inputs(d); par = d.ALLSKY_SFC_PAR_TOT.to_numpy(float); sp = M.Spectra(); r = {}
    for k, on in (("uncorrected", False), ("corrected", True)):
        E = poa(h, par, sp, project=on); r[k] = {t: float(((M.W * R.S[t]) @ E).sum() / (M.W @ E).sum()) for t in R.S}
    r = pd.DataFrame(r); r.index.name = "tech"; r.to_csv(HERE / "results/technology_range.csv"); print(r.round(4))
