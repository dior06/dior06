"""Annual parameter selection with a one-session execution lag."""
from itertools import product
import csv
import json
from pathlib import Path
from dataclasses import dataclass
import numpy as np
from research import ASSETS, CAP, load_market, metrics, max_sharpe, min_variance

OUT = Path("results_daily")
FEE = .001
SHRINK = list(product((252, 504, 755), (.25, .50, .75), (.25, .50, .75)))
BLEND = list(product((.25, .50, .75), (0., .05, .10)))
THRESHOLDS = (20, 25, 30)
YEARS = range(2021, 2026)


def save_csv(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


@dataclass
class Month:
    execution: int
    signal: float
    shrink: dict
    minimum: dict
    blend: dict


def signals(m, e):
    """Last included return and VIX are for e-1, an entire session before execution."""
    shrink, minimum, blend = {}, {}, {}
    for window in (252, 504, 755):
        r, rf = m.returns[e-window:e], m.rf[e-window:e]
        assert len(r) == window
        mean, cov = r.mean(axis=0), np.cov(r, rowvar=False)
        minimum[window] = min_variance(cov)
        for a, b in product((.25, .50, .75), repeat=2):
            shrink[window, a, b] = max_sharpe((1-a)*mean + a*mean.mean(),
                (1-b)*cov + b*np.diag(np.diag(cov)), rf.mean())
    # StabilityBlend uses the 755-day window, as in the original study.
    def fit(x, f):
        return max_sharpe(x.mean(axis=0), np.cov(x, rowvar=False), f.mean())
    r, rf = m.returns[e-755:e], m.rf[e-755:e]
    mid = len(r)//2
    d = np.abs(fit(r[:mid], rf[:mid]) - fit(r[mid:], rf[mid:])).sum()/2
    full = fit(r, rf)
    for scale, _ in BLEND:
        c = max(0., 1-d/scale)
        blend[scale] = c*full + (1-c)*.25
    return Month(e, float(m.vix[e-1]), shrink, minimum, blend)


def target(month, spec):
    family, par = spec
    if family == "EqualWeight":
        return np.full(4, .25), 0., family
    if family == "MinVariance":
        return month.minimum[par], 0., family
    if family == "Blend":
        return month.blend[par[0]], par[1], family
    if family == "Switch":
        par, h = par
        if month.signal > h:
            return month.minimum[par[0]], 0., "MinVariance"
    elif family != "Shrink":
        raise ValueError(family)
    return month.shrink[par], 0., "Shrink"


def simulate(m, months, rules, stop, fee=FEE):
    """Hold one portfolio across all trades, including annual changes of rule.
    stop is exclusive. First post-trade return ends one session after execution.
    """
    assert len(months) == len(rules) and months[-1].execution < stop-1
    start = months[0].execution+1
    returns = np.empty(stop-start)
    traded = np.zeros_like(returns)
    weights = np.empty((len(returns), 4))
    prior = np.zeros(4)
    actions = []
    for j, (month, rule) in enumerate(zip(months, rules)):
        e = month.execution
        right = months[j+1].execution+1 if j+1 < len(months) else stop
        span = slice(e+1-start, right-start)
        chosen, band, label = target(month, rule)
        delta = np.abs(chosen-prior).sum()
        if j and delta < band and prior.max() <= CAP:
            chosen, delta = prior, 0.
        # Cumulative values of the four fixed positions until the next trade.
        positions = np.vstack([chosen, chosen*np.cumprod(1+m.returns[e+1:right], axis=0)])
        value = positions.sum(axis=1)
        weights[span] = positions[:-1]/value[:-1,None]
        gross = value[1:]/value[:-1]
        gross[0] *= 1-fee*delta
        returns[span] = gross-1
        traded[span.start] = delta
        prior = positions[-1]/value[-1]
        actions.append((label, float(delta)))
    return returns, traded, weights, actions


def tune(m, history, cutoff, year):
    """Only past months and returns through cutoff-1 enter the score."""
    assert history[-1].execution < cutoff-1
    rows = []
    rf = m.rf[history[0].execution+1:cutoff]
    def choose(family, grid):
        trials = []
        for par in grid:
            r, t, _, _ = simulate(m, history, [(family, par)]*len(history), cutoff)
            score = metrics(r, rf, t)
            rec = dict(year=year, validation_start=m.dates[history[0].execution+1],
                       validation_end=m.dates[cutoff-1], n=len(r), family=family,
                       parameters=json.dumps(par), Sharpe=score["Sharpe"],
                       turnover=score["AnnualTurnover"], selected=False)
            rows.append(rec)
            trials.append((rec, par))
        rec, par = max(trials, key=lambda z: (z[0]["Sharpe"], -z[0]["turnover"]))
        rec["selected"] = True
        return par
    shrink = choose("Shrink", SHRINK)
    blend = choose("Blend", BLEND)
    _, h = choose("Switch", [(shrink, h) for h in THRESHOLDS])
    return dict(year=year, through=m.dates[cutoff-1], n=len(rf),
                window=shrink[0], mean_alpha=shrink[1], cov_alpha=shrink[2],
                distance=blend[0], band=blend[1], threshold=h), rows


def rules(choice):
    x = choice
    par = (x["window"], x["mean_alpha"], x["cov_alpha"])
    return {"EqualWeight": ("EqualWeight", None), "MinVariance": ("MinVariance", 755),
            "Shrinkage": ("Shrink", (755,.5,.5)), "TunedShrink": ("Shrink", par),
            "StabilityBlend": ("Blend", (.5,.05)), "TunedBlend": ("Blend", (x["distance"],x["band"])),
            "VIXSwitch": ("Switch", (par,x["threshold"]))}


def main():
    OUT.mkdir(exist_ok=True)
    m = load_market()
    history, choices, scores, test, plan = [], [], [], [], []
    for e in range(int(m.dates.searchsorted("2018-01-01")), len(m.dates)-1):
        if m.dates[e][:7] == m.dates[e-1][:7]:
            continue
        year = int(m.dates[e][:4])
        if year in YEARS and m.dates[e][5:7] == "01":
            choice, trials = tune(m, history, e, year)
            print(choice, flush=True)
            choices.append(choice)
            scores.extend(trials)
        month = signals(m,e)
        history.append(month)
        if year in YEARS:
            test.append(month)
            plan.append(rules(choice))
    save_csv("validation_grid.csv", scores)
    save_csv("selected.csv", choices)
    start = test[0].execution+1
    dates = m.dates[start:]
    rf = m.rf[start:]
    daily = [dict(Date=d, rf=f) for d,f in zip(dates,rf)]
    stats, weights, annual, switches = {}, [], [], []
    for name in plan[0]:
        r,t,w,actions = simulate(m,test,[p[name] for p in plan],len(m.dates))
        stats[name] = metrics(r,rf,t)
        for year in YEARS:
            mask = np.array([d.startswith(str(year)) for d in dates])
            annual.append(dict(year=year,strategy=name,days=int(mask.sum()),
                change=np.prod(1+r[mask])-1,**metrics(r[mask],rf[mask],t[mask])))
        for i,d in enumerate(dates):
            daily[i][name] = r[i]
            weights.append(dict(Date=d,strategy=name,**dict(zip(ASSETS,w[i])),turnover=t[i]))
        if name == "VIXSwitch":
            for j,(month,(model,delta)) in enumerate(zip(test,actions)):
                e = month.execution
                par,h = plan[j][name][1]
                switches.append(dict(signal_date=m.dates[e-1],trade_close=m.dates[e],
                    first_return=m.dates[e+1],VIX=month.signal,threshold=h,model=model,
                    switch=int(j>0 and actions[j-1][0]!=model),window=par[0],
                    turnover=delta,fee_fraction=delta*FEE,**dict(zip(ASSETS,w[e+1-start]))))
    save_csv("wf_daily.csv",daily)
    save_csv("wf_weights.csv",weights)
    save_csv("wf_annual.csv",annual)
    save_csv("switches.csv",switches)
    info = dict(start=dates[0], end=dates[-1], days=len(dates), fee=FEE,
        source_sha256=m.source_sha256, months=len(test),
        switches=sum(x["switch"] for x in switches),
        defensive=sum(x["model"]=="MinVariance" for x in switches), metrics=stats)
    (OUT/"wf_summary.json").write_text(json.dumps(info,indent=2),encoding="utf-8")
    print(json.dumps(info,indent=2))


if __name__ == "__main__":
    main()
