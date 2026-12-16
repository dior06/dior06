"""Run after the calculations. Reconcile exported trades independently."""
from dataclasses import replace
import csv
import json
import numpy as np
from inference import holm, bootstrap
from walkforward import ASSETS, OUT, load_market, signals, target, tune, Month, SHRINK, BLEND, FEE


def read(name):
    with (OUT/name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_lag_and_threshold():
    m = load_market()
    e = m.dates.searchsorted("2022-02-01")
    r, v, f = m.returns.copy(), m.vix.copy(), m.rf.copy()
    r[e:], v[e:], f[e:] = .2, 80., .004
    original = signals(m,e)
    changed = signals(replace(m,returns=r,vix=v,rf=f),e)
    assert original.signal == changed.signal == m.vix[e-1]
    for name in ("shrink","minimum","blend"):
        for k,w in getattr(original,name).items():
            np.testing.assert_array_equal(w,getattr(changed,name)[k])
    spec = ("Switch",(SHRINK[0],25))
    assert target(replace(original,signal=25),spec)[2] == "Shrink"
    assert target(replace(original,signal=25.01),spec)[2] == "MinVariance"


def test_selection_excludes_future():
    m = load_market()
    idx = [m.dates.searchsorted(d) for d in ("2020-11-01","2020-12-01","2021-01-01")]
    history = [Month(e,24.,{k:np.full(4,.25) for k in SHRINK},
        {n:np.array([.1,.1,.6,.2]) for n in (252,504,755)},
        {d:np.full(4,.25) for d,b in BLEND}) for e in idx[:2]]
    cutoff = idx[-1]
    r, f = m.returns.copy(),m.rf.copy()
    r[cutoff:],f[cutoff:] = np.nan,np.nan
    assert tune(m,history,cutoff,2021)==tune(replace(m,returns=r,rf=f),history,cutoff,2021)


def test_grid_and_switch_log():
    grid, choices, log = map(read,("validation_grid.csv","selected.csv","switches.csv"))
    assert (len(grid),len(choices),len(log))==(195,5,60)
    for x in choices:
        for name,n in (("Shrink",27),("Blend",9),("Switch",3)):
            rows = [r for r in grid if r["year"]==x["year"] and r["family"]==name]
            assert len(rows)==n and all(r["validation_end"][:4]<x["year"] for r in rows)
            best, = [r for r in rows if r["selected"]=="True"]
            assert float(best["Sharpe"])==max(float(r["Sharpe"]) for r in rows)
            par = json.loads(best["parameters"])
            if name=="Switch":
                assert par[1]==int(x["threshold"])
            if name=="Blend":
                assert par==[float(x["distance"]),float(x["band"])]
            if name=="Shrink":
                assert par==[int(x["window"]),float(x["mean_alpha"]),float(x["cov_alpha"])]
    market = load_market()
    for j,row in enumerate(log):
        i = market.dates.searchsorted(row["trade_close"])
        assert row["signal_date"]==market.dates[i-1] and row["first_return"]==market.dates[i+1]
        assert float(row["VIX"])==market.vix[i-1]
        assert (row["model"]=="MinVariance")==(float(row["VIX"])>float(row["threshold"]))
        assert int(row["switch"])==int(j>0 and row["model"]!=log[j-1]["model"])


def test_reconcile_every_weight_cost_and_return():
    m = load_market()
    daily, positions = read("wf_daily.csv"),read("wf_weights.csv")
    for name in list(daily[0])[2:]:
        x = [row for row in positions if row["strategy"]==name]
        assert [d["Date"] for d in x]==[d["Date"] for d in daily]
        w = np.array([[float(d[a]) for a in ASSETS] for d in x])
        r = m.returns[-len(w):]
        gross = (w*r).sum(axis=1)
        post = w*(1+r)/(1+gross[:,None])
        delta = np.abs(w-np.vstack([np.zeros(4),post[:-1]])).sum(axis=1)
        assert np.min(w)>-1e-9 and np.max(w[delta>1e-9])<=.6+1e-9
        np.testing.assert_allclose(w.sum(axis=1),1.,atol=1e-11)
        np.testing.assert_allclose(delta,[float(d["turnover"]) for d in x],atol=1e-12)
        np.testing.assert_allclose((1-FEE*delta)*(1+gross)-1,[float(d[name]) for d in daily],atol=1e-12)


def test_bootstrap_and_holm():
    np.testing.assert_allclose(holm([.04,.01,.03,.50]),[.09,.04,.09,.50])
    rng = np.random.default_rng(32)
    a = rng.normal(0,.01,97)
    rf = rng.normal(.0001,.00001,97)
    sample, draws = bootstrap(np.column_stack([a,a]),rf,21,reps=40,seed=107)
    np.testing.assert_allclose(draws[:,:,0],draws[:,:,1])
    ix = ((np.random.default_rng(107).integers(97,size=5)[:,None]+np.arange(21))%97).flatten()[:97]
    for inds, values in [(ix,draws[0]),(np.arange(97),sample)]:
        x = (a-rf)[inds]
        np.testing.assert_allclose(values[:,0],[np.sqrt(252)*x.mean()/x.std(ddof=1),
            252*a[inds].mean(), np.sqrt(252)*a[inds].std(ddof=1)])
    rows = read("inference.csv")
    for length in ("5","21","63"):
        group = [x for x in rows if x["block"]==length]
        assert len(group)==39
        np.testing.assert_allclose(holm([float(x["p_raw"]) for x in group]),
                                   [float(x["p_holm"]) for x in group])


def test_optional_rule():
    choices = read("optional_gate.csv")
    assert len(choices)==5
    for row in choices:
        assert float(row["no_vix"])>float(row["best_vix"]) and row["use_vix"]=="0"
    opt = read("optional_daily.csv")
    control = read("wf_daily.csv")
    assert [x["Date"] for x in opt]==[x["Date"] for x in control]
    np.testing.assert_allclose([float(x["net"]) for x in opt],
        [float(x["TunedShrink"]) for x in control],atol=1e-12)
