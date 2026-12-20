"""Compare the best VIX rule with its baseline and measure portfolio concentration."""
import csv
import json
import numpy as np
from walkforward import OUT, save_csv, FEE
from research import metrics


def read(name):
    with (OUT/name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    grid = read("validation_grid.csv")
    decisions = []
    for year in sorted({x["year"] for x in grid}):
        best = {x["family"]:x for x in grid if x["year"]==year and x["selected"]=="True"}
        plain, switch = best["Shrink"],best["Switch"]
        assert json.loads(plain["parameters"]) == json.loads(switch["parameters"])[0]
        score = lambda x: (float(x["Sharpe"]), -float(x["turnover"]))
        decisions.append(dict(year=year,validation_end=plain["validation_end"],
            no_vix=float(plain["Sharpe"]), threshold=json.loads(switch["parameters"])[1],
            best_vix=float(switch["Sharpe"]), gap=float(switch["Sharpe"])-float(plain["Sharpe"]),
            use_vix=int(score(switch)>score(plain))))
    save_csv("optional_gate.csv", decisions)
    use = {x["year"]:x["use_vix"] for x in decisions}
    daily = read("wf_daily.csv")
    log = {x["first_return"]:x for x in read("switches.csv")}
    positions = read("wf_weights.csv")
    portfolio = {s:{x["Date"]:x for x in positions if x["strategy"]==s}
                 for s in ("VIXSwitch","TunedShrink")}
    # Both portfolios trade on exactly the same dates. Recompute turnover
    # from the optional portfolio, even if it changes policy in January.
    from research import ASSETS, load_market
    m = load_market()
    prior = np.zeros(4)
    perf = []
    for row in daily:
        d = row["Date"]
        if d in log:
            year = log[d]["trade_close"][:4]
            name = "VIXSwitch" if use[year] else "TunedShrink"
            goal = np.array([float(portfolio[name][d][k]) for k in ASSETS])
            turnover = np.abs(goal-prior).sum()
        else:
            goal, turnover = prior, 0.
        ret = m.returns[m.dates.searchsorted(d)]
        gross = 1+goal@ret
        perf.append(dict(Date=d,policy=name,turnover=turnover,net=(1-FEE*turnover)*gross-1))
        prior = goal*(1+ret)/gross
    save_csv("optional_daily.csv",perf)
    stats = metrics(np.array([x["net"] for x in perf]),np.array([float(x["rf"]) for x in daily]),
                    np.array([x["turnover"] for x in perf]))
    base = read("weights.csv")
    concentration = {}
    for name in ("Shrinkage","MaxSharpe"):
        w = np.array([[float(x[a]) for a in ASSETS] for x in base if x["Strategy"]==name])
        concentration[name] = dict(mean_daily_hhi=float((w*w).sum(axis=1).mean()),
                                   mean_max_weight=float(w.max(axis=1).mean()))
    (OUT/"diagnostics.json").write_text(json.dumps(dict(optional=stats,concentration=concentration),
                                                 indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
