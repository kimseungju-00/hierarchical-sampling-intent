import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

CSV = "results/summary_sampling.csv"
T_OUT, F_OUT = "tables_v2", "figures_v2"
os.makedirs(T_OUT, exist_ok=True)
os.makedirs(F_OUT, exist_ok=True)

MODELS = ["xlm-roberta-base", "microsoft/infoxlm-base", "microsoft/mdeberta-v3-base"]
MBERT = "bert-base-multilingual-cased"
METHODS = ["none", "lang", "cwl", "hier-0.5", "hier-0.7"]
LABEL = {"none": "None", "lang": "Lang", "cwl": "CWL", "hier-0.5": "Hier (α=0.5)", "hier-0.7": "Hier (α=0.7)"}
DSETS = [("unified", "KO+BANKING77", "banking_macro_f1", "table3_ko_banking", "table5_ko_banking"),
         ("unified_kc", "KO+CLINC150", "clinc_macro_f1", "table4_ko_clinc", "table6_ko_clinc")]

S = pd.read_csv(CSV)
S["method"] = S.apply(lambda r: "cwl" if r["loss"] == "cwl"
                      else r["sampling"] + (f"-{r['alpha']}" if r["sampling"] == "hier" else ""), axis=1)
ALL = S.copy()
S = S[S.model.isin(MODELS) & S.method.isin(METHODS) & S.seed.isin([42, 43, 44])]
counts = S[S.data.isin(["unified", "unified_kc"])].groupby(["data", "method"]).size()
assert (counts == 9).all() and len(counts) == 10, counts

def cell(x, col):
    v = x[col].to_numpy()
    return f"{v.mean() * 100:.1f}±{v.std() * 100:.1f}"

def table_perf(data, fk):
    rows = []
    for m in METHODS:
        x = S[(S.data == data) & (S.method == m)]
        rows.append({"Method": LABEL[m], "KO F1": cell(x, "korean_macro_f1"), "For. F1": cell(x, fk),
                     "All F1": cell(x, "test_macro_f1"), "Worst": cell(x, "worst_group_f1"),
                     "Gap": cell(x, "group_gap")})
    return pd.DataFrame(rows)

def star(p):
    return "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else "n.s."

def pfmt(p):
    return "<.001" if p < .001 else f"{p:.3f}".lstrip("0")

def holm(p):
    p = np.asarray(p, float)
    order, adj, running = np.argsort(p), np.empty(len(p)), 0.0
    for i, idx in enumerate(order):
        running = max(running, (len(p) - i) * p[idx])
        adj[idx] = min(running, 1.0)
    return adj

def paired(data, metric, a, b):
    x = S[(S.data == data) & (S.method == a)].sort_values(["model", "seed"])
    y = S[(S.data == data) & (S.method == b)].sort_values(["model", "seed"])
    assert len(x) == 9 and list(zip(x.model, x.seed)) == list(zip(y.model, y.seed)), (data, a, b)
    d = (x[metric].to_numpy() - y[metric].to_numpy()) * 100
    return d.mean(), stats.ttest_rel(x[metric], y[metric]).pvalue, stats.wilcoxon(d).pvalue, int((d > 0).sum())

def table_test(data):
    rows = []
    for h in ["hier-0.5", "hier-0.7"]:
        for base in ["none", "lang", "cwl"]:
            row = {"Comparison": f"{LABEL[h]} vs {LABEL[base]}"}
            for metric, name in [("korean_macro_f1", "Korean"), ("worst_group_f1", "Worst")]:
                delta, pt, pw, wins = paired(data, metric, h, base)
                row.update({f"{name} delta": delta, f"{name} p_t": pt, f"{name} p_w": pw, f"{name} wins": wins})
            rows.append(row)
    d = pd.DataFrame(rows)
    for name in ["Korean", "Worst"]:
        d[f"{name} p_t_holm"] = holm(d[f"{name} p_t"])
        d[f"{name} p_w_holm"] = holm(d[f"{name} p_w"])
        d[f"{name} 셀"] = [f"{v:+.1f} ({pfmt(p)}){star(p)}" for v, p in zip(d[f"{name} delta"], d[f"{name} p_t"])]
    return d

def cwl_sensitivity():
    rows = []
    for data, dname, fk, _, _ in DSETS:
        for model_set, ms in [("mDeBERTa 세트(본 계산)", MODELS),
                              ("mBERT 세트(기존 논문)", [MODELS[0], MODELS[1], MBERT])]:
            x = ALL[(ALL.data == data) & (ALL.method == "cwl") & ALL.model.isin(ms)]
            assert len(x) == 9, (data, model_set, len(x))
            rows.append({"Data": dname, "CWL model set": model_set, "KO F1": cell(x, "korean_macro_f1"),
                         "For. F1": cell(x, fk), "All F1": cell(x, "test_macro_f1"),
                         "Worst": cell(x, "worst_group_f1"), "Gap": cell(x, "group_gap")})
    return pd.DataFrame(rows)

def fig4():
    color = {"none": "#2a78d6", "lang": "#eb6834", "cwl": "#1baf7a", "hier-0.5": "#eda100", "hier-0.7": "#e87ba4"}
    hatch = {"none": "", "lang": "//", "cwl": "..", "hier-0.5": "\\\\", "hier-0.7": "xx"}
    plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 10,
                         "hatch.linewidth": 0.5, "hatch.color": "#ffffff"})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True, dpi=200)
    w = 0.16
    for ax, (data, dname, fk, _, _) in zip(axes, DSETS):
        sets = [("korean_macro_f1", "Korean"), (fk, "English"), ("worst_group_f1", "Worst-group")]
        for i, m in enumerate(METHODS):
            d = S[(S.data == data) & (S.method == m)]
            vals = [d[c].mean() * 100 for c, _ in sets]
            errs = [d[c].std(ddof=0) * 100 for c, _ in sets]
            xs = np.arange(3) + (i - 2) * w
            ax.bar(xs, vals, w * 0.92, yerr=errs, capsize=2, label=LABEL[m], color=color[m], hatch=hatch[m],
                   error_kw={"elinewidth": 0.8, "ecolor": "#52514e"})
            for x, v, e in zip(xs, vals, errs):
                ax.text(x, v + e + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=6.5, color="#0b0b0b")
        ax.set_xticks(range(3))
        ax.set_xticklabels([n for _, n in sets])
        ax.set_title(dname, fontsize=12)
        ax.set_ylim(0, 105)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("macro-F1 (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    fig.savefig(f"{F_OUT}/fig4_method_bars.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)

md = []
for data, dname, fk, t_perf, t_test in DSETS:
    p = table_perf(data, fk)
    t = table_test(data)
    p.to_csv(f"{T_OUT}/{t_perf}.csv", index=False, encoding="utf-8-sig")
    t.to_csv(f"{T_OUT}/{t_test}.csv", index=False, encoding="utf-8-sig")
    show = t[["Comparison", "Korean 셀", "Worst 셀"]]
    md += [f"## {t_perf} ({dname})\n", p.to_markdown(index=False), "",
           f"## {t_test} ({dname})\n", show.to_markdown(index=False), ""]
    print(f"\n=== {t_perf} ===\n{p.to_string(index=False)}")
    print(f"\n=== {t_test} ===")
    print(t[["Comparison", "Korean delta", "Korean p_t", "Korean p_w", "Korean p_t_holm", "Korean wins",
             "Worst delta", "Worst p_t", "Worst p_w", "Worst p_t_holm", "Worst wins"]].round(4).to_string(index=False))
s = cwl_sensitivity()
s.to_csv(f"{T_OUT}/cwl_model_sensitivity.csv", index=False, encoding="utf-8-sig")
md += ["## CWL 모델 세트 민감도\n", s.to_markdown(index=False), ""]
print(f"\n=== CWL 모델 세트 민감도 ===\n{s.to_string(index=False)}")
with open(f"{T_OUT}/tables_v2.md", "w", encoding="utf-8") as fp:
    fp.write("\n".join(md))
fig4()
print(f"\n저장: {T_OUT}/, {F_OUT}/fig4_method_bars.png")
