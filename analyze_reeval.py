import os, warnings
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import f1_score

warnings.filterwarnings("ignore")
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200)
OUT = "results/reeval/analysis"
os.makedirs(OUT, exist_ok=True)
FOREIGN = ["banking", "clinc"]
METHODS = ["none", "lang", "hier-0.5", "hier-0.7"]
DATA = {"unified": "KO+Banking", "unified_kc": "KO+CLINC"}
MODELS = {"xlm-roberta-base": "XLM-R", "microsoft/infoxlm-base": "InfoXLM", "microsoft/mdeberta-v3-base": "mDeBERTa"}

runs = pd.read_csv("results/summary_sampling.csv")
runs = runs[runs["loss"] == "ce"].copy()
runs["method"] = runs.apply(lambda r: r["sampling"] + (f"-{r['alpha']}" if r["sampling"] == "hier" else ""), axis=1)
sets = {d: {s: pd.read_csv(f"{d}_{s}.csv") for s in ["train", "valid", "test"]} for d in DATA}

def macro(y, p, labels=None):
    return f1_score(y, p, labels=labels, average="macro", zero_division=0)

def group_scores(y, p, dom):

    o, r = {}, {}
    for d in sorted(set(dom)):
        m = dom == d
        if m.sum() >= 5:
            o[d] = macro(y[m], p[m])
            r[d] = macro(y[m], p[m], labels=np.unique(y[m]))
    return o, r

def evaluate(y, p, dom):
    o, r = group_scores(y, p, dom)
    f = np.isin(dom, FOREIGN)
    worst_o, worst_r = min(o, key=o.get), min(r, key=r.get)
    res = {"overall_f1": macro(y, p), "korean_f1": macro(y[~f], p[~f]), "foreign_f1": macro(y[f], p[f]),
           "worst_orig": o[worst_o], "worst_orig_dom": worst_o, "gap_orig": max(o.values()) - o[worst_o],
           "worst_rest": r[worst_r], "worst_rest_dom": worst_r, "gap_rest": max(r.values()) - r[worst_r]}
    out = [~np.isin(p[dom == d], np.unique(y[dom == d])) for d in sorted(set(dom)) if d not in FOREIGN]
    res["ko_out_of_domain_rate"] = np.concatenate(out).mean()
    return res, o, r

records, domain_rows = [], []
for _, row in runs.iterrows():
    z = np.load(f"results/reeval/{row['tag']}.npz")
    base = {"data": row["data"], "model": row["model"], "seed": row["seed"], "method": row["method"]}
    ds = sets[row["data"]]
    y, p, dom = ds["test"]["label_id"].to_numpy(), z["test"], ds["test"]["domain"].to_numpy()
    res, o, r = evaluate(y, p, dom)
    records.append({**base, "split": "test", **res})
    for d in o:
        domain_rows.append({**base, "domain": d, "orig": o[d], "rest": r[d]})
    keep = ~ds["test"]["text"].astype(str).isin(set(ds["train"]["text"].astype(str))).to_numpy()
    res, _, _ = evaluate(y[keep], p[keep], dom[keep])
    records.append({**base, "split": "test_noleak", **res})
    v = ds["valid"]
    res, _, _ = evaluate(v["label_id"].to_numpy(), z["valid"], v["domain"].to_numpy())
    records.append({**base, "split": "valid", **res})

R = pd.DataFrame(records); R.to_csv(f"{OUT}/all_metrics.csv", index=False, encoding="utf-8-sig")
D = pd.DataFrame(domain_rows); D.to_csv(f"{OUT}/per_domain.csv", index=False, encoding="utf-8-sig")
main = R[R.method.isin(METHODS)]
NUM = ["overall_f1", "korean_f1", "foreign_f1", "worst_orig", "worst_rest", "gap_orig", "gap_rest", "ko_out_of_domain_rate"]

def paired(split, data, metric, a, b):
    s = main[(main.split == split) & (main.data == data)]
    x = s[s.method == a].sort_values(["model", "seed"])
    y = s[s.method == b].sort_values(["model", "seed"])
    assert list(zip(x.model, x.seed)) == list(zip(y.model, y.seed)) and len(x) == 9
    d = x[metric].to_numpy() - y[metric].to_numpy()
    per = {MODELS[m]: round(g.mean() * 100, 1) for m, g in pd.Series(d, index=x.model.values).groupby(level=0)}
    return {"delta": round(d.mean() * 100, 2), "p_t": round(stats.ttest_rel(x[metric], y[metric]).pvalue, 4), **per}

print("=" * 90 + "\n[A] 최저 그룹 지표: 기존(orig) vs 제한(rest)  — test, %\n" + "=" * 90)
print((main[main.split == "test"].groupby(["data", "method"])[NUM].mean() * 100).round(1).reindex(METHODS, level=1))
print("\n가장 낮은 도메인 빈도(실험 수)")
t = main[main.split == "test"]
print(pd.crosstab([t.data, t.method], t.worst_orig_dom).add_prefix("orig:").join(
    pd.crosstab([t.data, t.method], t.worst_rest_dom).add_prefix("rest:")))
print("\n방법 간 차이 (%p, 모델별 평균 병기, p는 탐색용·미보정)")
rows = []
for d in DATA:
    for m in ["worst_orig", "worst_rest", "gap_rest", "ko_out_of_domain_rate"]:
        for a in ["hier-0.5", "hier-0.7"]:
            for b in ["none", "lang"]:
                rows.append({"data": DATA[d], "metric": m, "cmp": f"{a} vs {b}", **paired("test", d, m, a, b)})
A = pd.DataFrame(rows); A.to_csv(f"{OUT}/A_method_deltas.csv", index=False, encoding="utf-8-sig"); print(A.to_string(index=False))

print("\n도메인별 평균 F1 (none, hier-0.7, test) + 규모")
for d in DATA:
    te = sets[d]["test"]
    info = te.groupby("domain").agg(n=("text", "size"), n_labels=("label_id", "nunique"))
    x = D[(D.data == d) & (D.method.isin(["none", "hier-0.7"]))].pivot_table(index="domain", columns="method", values=["orig", "rest"]) * 100
    x.columns = [f"{a}_{b}" for a, b in x.columns]
    print(f"\n-- {DATA[d]}"); print(info.join(x.round(1)).sort_values("rest_none").to_string())

print("\n" + "=" * 90 + "\n[B] 누수 제외 test  — %\n" + "=" * 90)
for d in DATA:
    te, tr = sets[d]["test"], sets[d]["train"]
    leak = te["text"].astype(str).isin(set(tr["text"].astype(str)))
    print(f"{DATA[d]}: test {len(te):,}건 중 {leak.sum()}건 제외 ({leak.mean()*100:.2f}%), 한국어 test 내 비율 "
          f"{leak[~te.domain.isin(FOREIGN)].mean()*100:.2f}%")
    m = te[leak].merge(tr.drop_duplicates("text")[["text", "label_id"]], on="text", suffixes=("", "_tr"))
    print(f"   겹치는 문장 중 train과 라벨이 같은 비율(첫 항목 기준): {(m.label_id == m.label_id_tr).mean()*100:.1f}%")
a = main[main.split == "test"].set_index(["data", "model", "seed", "method"])[NUM[:5]]
b = main[main.split == "test_noleak"].set_index(["data", "model", "seed", "method"])[NUM[:5]]
diff = (b - a).groupby(["data", "method"]).mean() * 100
print("\n방법별 변화(누수 제외 - 원본, %p)"); print(diff.round(2).reindex(METHODS, level=1))
print("\n참고: 원본 시드 간 표준편차(같은 데이터·방법·모델 내 평균, %p)")
print((main[main.split == "test"].groupby(["data", "method", "model"])[NUM[:5]].std().groupby(["data", "method"]).mean() * 100).round(2).reindex(METHODS, level=1))
rows = []
for d in DATA:
    for m in ["korean_f1", "worst_orig", "worst_rest"]:
        for cmp_ in [("hier-0.5", "none"), ("hier-0.7", "none"), ("hier-0.5", "lang"), ("hier-0.7", "lang")]:
            o, n = paired("test", d, m, *cmp_), paired("test_noleak", d, m, *cmp_)
            rows.append({"data": DATA[d], "metric": m, "cmp": " vs ".join(cmp_), "delta_orig": o["delta"], "delta_noleak": n["delta"], "p_orig": o["p_t"], "p_noleak": n["p_t"]})
B = pd.DataFrame(rows); B.to_csv(f"{OUT}/B_leak_deltas.csv", index=False, encoding="utf-8-sig")
print("\n방법 간 차이 변화"); print(B.to_string(index=False))

print("\n" + "=" * 90 + "\n[C] alpha 선택 — valid 기준 (test는 확인용)\n" + "=" * 90)
cols = ["overall_f1", "korean_f1", "foreign_f1", "worst_orig", "worst_rest"]
for split in ["valid", "test"]:
    print(f"\n-- {split}: 방법 평균 %")
    print((main[main.split == split].groupby(["data", "method"])[cols].mean() * 100).round(2).reindex(METHODS, level=1))
print("\n-- 모델별 valid (hier-0.5 / hier-0.7 %)")
v = main[(main.split == "valid") & main.method.isin(["hier-0.5", "hier-0.7"])]
print((v.groupby(["data", "model", "method"])[["worst_orig", "worst_rest", "korean_f1", "foreign_f1"]].mean() * 100).round(2))
print("\n-- XLM-R alpha sweep, KO+Banking, seed 42 (0.1~1.0 비교 가능한 유일한 조건)")
s = R[(R.data == "unified") & (R.model == "xlm-roberta-base") & (R.seed == 42) & R.method.str.startswith("hier")]
print((s[s.split.isin(["valid", "test"])].pivot_table(index="method", columns="split", values=["worst_orig", "worst_rest", "korean_f1", "foreign_f1"]) * 100).round(1))
C = R[R.split.isin(["valid", "test"]) & R.method.str.startswith("hier")].groupby(["data", "split", "method"])[cols].mean().reset_index()
C.to_csv(f"{OUT}/C_alpha.csv", index=False, encoding="utf-8-sig")
print(f"\n저장: {OUT}/")
