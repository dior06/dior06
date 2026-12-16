"""Paired circular-block bootstrap for the saved out-of-sample portfolio paths."""
import csv
from pathlib import Path
import numpy as np
from walkforward import OUT, save_csv

B = 10000
SEED = 20261213
PAIRS = {
    "base": [("MinVariance","EqualWeight"), ("MaxSharpe","EqualWeight"),
             ("Shrinkage","EqualWeight"), ("StabilityBlend","EqualWeight"),
             ("Shrinkage","MaxSharpe"), ("StabilityBlend","MaxSharpe")],
    "wf": [("TunedShrink","Shrinkage"), ("TunedBlend","StabilityBlend"),
           ("VIXSwitch","TunedShrink"), ("VIXSwitch","EqualWeight"),
           ("TunedShrink","EqualWeight"), ("TunedBlend","EqualWeight"),
           ("VIXSwitch","MinVariance")]}
MEASURES = ("Sharpe","Mean_ann","Volatility")


def holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    out = np.empty_like(p)
    out[order] = np.minimum(1.,np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)))
    return out


def measures(totals, n):
    # totals: (..., 4, strategies), paired samples including risk-free rate.
    mu, square, excess, square_excess = np.moveaxis(totals,-2,0)
    sd = np.sqrt(np.maximum(0., (square-mu**2/n)/(n-1)))
    se = np.sqrt(np.maximum(0., (square_excess-excess**2/n)/(n-1)))
    if np.any(se == 0):
        raise ValueError("Sharpe undefined for constant excess returns")
    return np.stack([np.sqrt(252)*excess/n/se, 252*mu/n, np.sqrt(252)*sd],axis=-2)


def bootstrap(r, rf, block, reps=B, seed=SEED):
    """Resample the same dates for every strategy. Prefix sums avoid expanding
    whole blocks. Truncate the last block to preserve the original sample size.
    """
    n,k = r.shape
    if not 1 <= block <= n:
        raise ValueError("invalid block length")
    x = r - rf[:,None]
    z = np.stack([r,r*r,x,x*x],axis=1)
    c = np.concatenate([np.zeros((1,4,k)),z,z[:block]],axis=0).cumsum(axis=0)
    full, rem = divmod(n,block)
    sums = c[block:block+n]-c[:n]
    rng = np.random.default_rng(seed)
    draws = np.empty((reps,3,k))
    for j in range(0,reps,128):
        size = min(128,reps-j)
        idx = rng.integers(n,size=(size,full+int(rem>0)))
        total = sums[idx[:,:full]].sum(axis=1)
        if rem:
            total += c[idx[:,-1]+rem]-c[idx[:,-1]]
        draws[j:j+size] = measures(total,n)
    return measures(z.sum(axis=0),n), draws


def compare(panel, block):
    filename, rate = ("daily_results.csv","risk_free_daily") if panel=="base" else ("wf_daily.csv","rf")
    with (OUT/filename).open(encoding="utf-8") as src:
        data = list(csv.DictReader(src))
    names = sorted(set(sum(PAIRS[panel],())))
    r = np.array([[float(row[k]) for k in names] for row in data])
    rf = np.array([float(row[rate]) for row in data])
    sample, draws = bootstrap(r,rf,block)
    rows = []
    for a,b in PAIRS[panel]:
        ia,ib = names.index(a),names.index(b)
        for j,metric in enumerate(MEASURES):
            delta = sample[j,ia]-sample[j,ib]
            errors = draws[:,j,ia]-draws[:,j,ib]-delta
            radius = np.quantile(np.abs(errors),.95)
            p = (1+np.count_nonzero(np.abs(errors)>=abs(delta)))/(B+1)
            rows.append(dict(panel=panel, start=data[0]["Date"], end=data[-1]["Date"], n=len(data),
                a=a,b=b,metric=metric,estimate=delta,lower95=delta-radius,upper95=delta+radius,
                p_raw=p,block=block,reps=B,seed=SEED))
    return rows


def main():
    all_rows = []
    for length in (21,5,63):
        family = compare("base",length)+compare("wf",length)
        for row,corrected in zip(family,holm([q["p_raw"] for q in family])):
            row.update(p_holm=corrected, reject_05=int(corrected<=.05))
        all_rows.extend(family)
    save_csv("inference.csv",all_rows)
    for row in all_rows:
        if row["block"]==21 and (row["metric"]=="Sharpe" or row["reject_05"]):
            print(row["a"],row["b"],row["metric"],*(round(row[k],5) for k in
                ("estimate","lower95","upper95","p_raw","p_holm")))


if __name__ == "__main__":
    main()
