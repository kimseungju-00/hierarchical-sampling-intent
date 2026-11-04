import os, warnings
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import f1_score

warnings.filterwarnings("ignore")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200)
OUT = "results/reeval/analysis"
DATA = {"unified": "KO+Banking", "unified_kc": "KO+CLINC"}
FOREIGN = ["banking", "clinc"]
SMALL_N = 50
SHORT = {"xlm-roberta-base": "XLM-R", "microsoft/infoxlm-base": "InfoXLM", "microsoft/mdeberta-v3-base": "mDeBERTa"}

def macro(y, p, rest=False):
    return f1_score(y, p, labels=np.unique(y) if rest else None, average="macro", zero_division=0)

def run_metrics(y, p, dom):
    f = np.isin(dom, FOREIGN)
    res = {"korean_orig": macro(y[~f], p[~f]), "korean_rest": macro(y[~f], p[~f], True),
           "foreign_orig": macro(y[f], p[f]), "foreign_rest": macro(y[f], p[f], True)}
    groups = [(d, (dom == d).sum()) for d in sorted(set(dom)) if (dom == d).sum() >= 5]
    orig = {d: macro(y[dom == d], p[dom == d]) for d, _ in groups}
    rest = {d: macro(y[dom == d], p[dom == d], True) for d, _ in groups}
    large = [d for d, n in groups if n >= SMALL_N]
    res["worst_orig"] = min(orig.values())
    res["worst_rest"] = min(rest.values())
    res["worst_rest_large"] = min(rest[d] for d in large)
    return res

runs = pd.read_csv("results/summary_sampling.csv")
runs = runs[(runs["loss"] == "ce") & runs["data"].isin(DATA)].copy()
runs["method"] = runs.apply(lambda r: r["sampling"] + (f"-{r['alpha']}" if r["sampling"] == "hier" else ""), axis=1)
runs = runs[runs["method"].isin(["none", "lang", "hier-0.5", "hier-0.7"])]
tests = {d: pd.read_csv(f"{d}_test.csv") for d in DATA}

rows = []
for _, r in runs.iterrows():
    te = tests[r["data"]]
    p = np.load(f"results/reeval/{r['tag']}.npz")["test"]
    rows.append({"data": r["data"], "model": r["model"], "seed": r["seed"], "method": r["method"],
                 **run_metrics(te["label_id"].to_numpy(), p, te["domain"].to_numpy())})
M = pd.DataFrame(rows)

def ci(mean, se, df):
    h = stats.t.ppf(0.975, df) * se
    return mean - h, mean + h

def compare(data, metric, a, b):
    x = M[(M.data == data) & (M.method == a)].sort_values(["model", "seed"])
    y = M[(M.data == data) & (M.method == b)].sort_values(["model", "seed"])
    assert len(x) == 9 and list(zip(x.model, x.seed)) == list(zip(y.model, y.seed)), (data, a, b)
    d = (x[metric].to_numpy() - y[metric].to_numpy()) * 100
    mean = d.mean()
    by_model = pd.Series(d, index=x.model.values).groupby(level=0).mean()

    se_p = d.std(ddof=1) / 3
    p_t = stats.ttest_1samp(d, 0).pvalue
    p_w = stats.wilcoxon(d).pvalue
    resid = d - pd.Series(d, index=x.model.values).groupby(level=0).transform("mean").to_numpy()
    se_b = np.sqrt((resid ** 2).sum() / 6 / 9)
    p_b = 2 * stats.t.sf(abs(mean / se_b), 6) if se_b > 0 else 0.0
    se_m = by_model.std(ddof=1) / np.sqrt(3)
    p_m = 2 * stats.t.sf(abs(mean / se_m), 2) if se_m > 0 else 0.0

    return {"data": DATA[data], "metric": metric, "cmp": f"{a} vs {b}", "delta": mean,
            "ci_low": ci(mean, se_p, 8)[0], "ci_high": ci(mean, se_p, 8)[1], "dz": mean / d.std(ddof=1),
            "p_t": p_t, "p_wilcoxon": p_w,
            "block_ci_low": ci(mean, se_b, 6)[0], "block_ci_high": ci(mean, se_b, 6)[1], "p_block": p_b,
            "model_ci_low": ci(mean, se_m, 2)[0], "model_ci_high": ci(mean, se_m, 2)[1], "p_model": p_m,
            "wins_of_9": int((d > 0).sum()), "losses_of_9": int((d < 0).sum()),
            **{SHORT[k]: v for k, v in by_model.items()}}

def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj, running = np.empty(len(p)), 0.0
    for i, idx in enumerate(order):
        running = max(running, (len(p) - i) * p[idx])
        adj[idx] = min(running, 1.0)
    return adj

def family(name, specs):
    res = [compare(*s) for s in specs]
    df = pd.DataFrame(res)
    df.insert(0, "family", name)
    for col in ["p_t", "p_wilcoxon", "p_block"]:
        df[col + "_holm"] = holm(df[col])
    return df

def specs_for(metric_suffix, alpha):
    h = f"hier-{alpha}"
    return [(d, f"foreign_{metric_suffix}", h, "none") for d in DATA] + \
           [(d, f"korean_{metric_suffix}", h, "lang") for d in DATA]

def costs_for(metric_suffix):
    return [(d, f"korean_{metric_suffix}", "hier-0.7", "none") for d in DATA] + \
           [(d, f"foreign_{metric_suffix}", "hier-0.7", "lang") for d in DATA]

frames = []
for suffix in ["orig", "rest"]:
    frames.append(family(f"primary_{suffix}", specs_for(suffix, 0.7)))
    frames.append(family(f"cost_{suffix}", costs_for(suffix)))
    frames.append(family(f"sensitivity_a0.5_{suffix}", specs_for(suffix, 0.5)))
frames.append(family("worst_group", [(d, m, "hier-0.7", b) for d in DATA
                                     for m in ["worst_orig", "worst_rest", "worst_rest_large"]
                                     for b in ["none", "lang"]]))
S = pd.concat(frames, ignore_index=True)
S.to_csv(f"{OUT}/stats_v2.csv", index=False, encoding="utf-8-sig")
M.to_csv(f"{OUT}/stats_v2_runs.csv", index=False, encoding="utf-8-sig")

print("방법별 평균 %")
order = ["none", "lang", "hier-0.5", "hier-0.7"]
print((M.groupby(["data", "method"]).mean(numeric_only=True).drop(columns="seed") * 100).round(1).reindex(order, level=1).to_string())

show = ["family", "data", "metric", "cmp", "delta", "ci_low", "ci_high", "dz", "p_t_holm", "p_wilcoxon_holm", "p_block_holm",
        "p_model", "model_ci_low", "model_ci_high", "wins_of_9", "losses_of_9", "InfoXLM", "XLM-R", "mDeBERTa"]
fmt = S[show].copy()
for c in ["delta", "ci_low", "ci_high", "dz", "model_ci_low", "model_ci_high", "InfoXLM", "XLM-R", "mDeBERTa"]:
    fmt[c] = fmt[c].round(2)
for c in ["p_t_holm", "p_wilcoxon_holm", "p_block_holm", "p_model"]:
    fmt[c] = fmt[c].round(4)
print("\n비교 결과 (delta %p / ci = pooled 95% CI / Holm은 family 내부 보정 / p_model은 미보정)")
print(fmt.to_string(index=False))

with open(f"{OUT}/stats_v2.md", "w", encoding="utf-8") as fp:
    fp.write(fmt.to_markdown(index=False))
print(f"\n저장: {OUT}/stats_v2.csv, stats_v2_runs.csv, stats_v2.md")
