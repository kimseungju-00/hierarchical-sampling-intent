import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
import matplotlib.font_manager as fm

CSV = "results/summary_sampling.csv"

def _set_korean_font():
    import os
    candidates = [
        r"C:\Windows\Fonts\malgun.ttf",
        r"C:\Windows\Fonts\malgunbd.ttf",
        "/System/Library/Fonts/AppleSDGothicNeo.ttc",
        "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                fm.fontManager.addfont(path)
                name = fm.FontProperties(fname=path).get_name()
                rcParams["font.family"] = name
                rcParams["axes.unicode_minus"] = False
                return name
            except Exception:
                continue
    for name in ["Malgun Gothic", "AppleGothic", "NanumGothic"]:
        if any(name == f.name for f in fm.fontManager.ttflist):
            rcParams["font.family"] = name
            rcParams["axes.unicode_minus"] = False
            return name
    return None

KFONT = _set_korean_font()

rcParams.update({
    "font.size": 10,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9,
    "figure.dpi": 200,
    "savefig.dpi": 200,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.axisbelow": True,
    "figure.facecolor": "white",
    "axes.spines.top": False,
    "axes.spines.right": False,
})
if KFONT is None:
    rcParams["font.family"] = "DejaVu Sans"
C_METHOD = {"none": "#8d99ae", "lang": "#e9c46a", "hier-0.5": "#2a9d8f", "hier-0.7": "#264653"}
L_METHOD = {"none": "None", "lang": "Lang", "hier-0.5": "Hier-0.5", "hier-0.7": "Hier-0.7"}
C_KO, C_FO, C_WO = "#2c6fbb", "#d1495b", "#66a182"

def load():
    df = pd.read_csv(CSV)
    df = df[df["loss"] == "ce"]
    df["method"] = df.apply(
        lambda r: r["sampling"] + (f"-{r['alpha']}" if r["sampling"] == "hier" else ""), axis=1)
    return df

def fig1_data_imbalance():
    datasets = ["KO (AI-Hub)", "Banking77", "CLINC150"]
    train = [30620, 8993, 15000]
    classes = [36, 77, 150]
    per_class = [t / c for t, c in zip(train, classes)]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    bars = a1.bar(datasets, train, color=[C_KO, C_FO, C_WO])
    a1.set_ylabel("Train samples")
    a1.set_title("Dataset size")
    for b, v in zip(bars, train):
        a1.text(b.get_x() + b.get_width() / 2, v + 400, f"{v:,}", ha="center", fontsize=9)

    bars = a2.bar(datasets, per_class, color=[C_KO, C_FO, C_WO])
    a2.set_ylabel("Samples per class")
    a2.set_title("Samples per class (imbalance)")
    for b, v in zip(bars, per_class):
        a2.text(b.get_x() + b.get_width() / 2, v + 15, f"{v:.0f}", ha="center", fontsize=9)
    fig.suptitle("Data imbalance across languages and datasets", fontsize=13)
    fig.tight_layout()
    fig.savefig("fig1_data_imbalance.png", bbox_inches="tight")
    plt.close(fig)
    print("저장: fig1_data_imbalance.png")

def fig2_negative_transfer():
    ratios = ["3.4:1\n(KO-heavy)", "1:1\n(balanced)"]
    korean = [68.4, 47.1]
    banking = [80.6, 84.3]
    x = np.arange(len(ratios)); w = 0.35
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.bar(x - w/2, korean, w, label="Korean (majority)", color=C_KO)
    ax.bar(x + w/2, banking, w, label="Banking (minority)", color=C_FO)
    ax.set_xticks(x); ax.set_xticklabels(ratios)
    ax.set_ylabel("macro-F1 (%)")
    ax.set_title("Who suffers depends on data ratio (XLM-R)")
    ax.set_ylim(0, 100)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False)
    for i, (k, b) in enumerate(zip(korean, banking)):
        ax.text(i - w/2, k + 1, f"{k:.1f}", ha="center", fontsize=9)
        ax.text(i + w/2, b + 1, f"{b:.1f}", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig("fig2_negative_transfer.png", bbox_inches="tight")
    plt.close(fig)
    print("저장: fig2_negative_transfer.png")

def fig3_alpha_sweep(df):
    sweep = df[(df.data == "unified") & (df.model == "xlm-roberta-base") &
               (df.sampling == "hier")].groupby("alpha").mean(numeric_only=True)
    none_r = df[(df.data == "unified") & (df.model == "xlm-roberta-base") &
                (df.sampling == "none")].mean(numeric_only=True)
    if len(sweep) < 3:
        print("건너뜀: fig3 (alpha 탐색값 부족)")
        return
    fig, ax = plt.subplots(figsize=(6, 4.2))
    xs = sweep.index.values
    ax.plot(xs, sweep["korean_macro_f1"]*100, "o-", label="Korean (majority)", color=C_KO)
    ax.plot(xs, sweep["banking_macro_f1"]*100, "s-", label="Banking (minority)", color=C_FO)
    ax.plot(xs, sweep["worst_group_f1"]*100, "^--", label="Worst-group", color=C_WO)
    ax.axhline(none_r["korean_macro_f1"]*100, ls=":", color=C_KO, alpha=0.6,
               label="Korean baseline (none)")
    ax.axhline(none_r["banking_macro_f1"]*100, ls=":", color=C_FO, alpha=0.6,
               label="Banking baseline (none)")
    ax.set_xlabel(r"Balancing strength $\alpha$")
    ax.set_ylabel("macro-F1 (%)")
    ax.set_title("Effect of balancing strength (XLM-R, KO+Banking)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=5,
              frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig("fig3_alpha_sweep.png", bbox_inches="tight")
    plt.close(fig)
    print("저장: fig3_alpha_sweep.png")

def fig4_method_bars(df):
    methods = ["none", "lang", "hier-0.5", "hier-0.7"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
    for ax, (data, dname, fk) in zip(
            axes, [("unified", "KO + Banking", "banking_macro_f1"),
                   ("unified_kc", "KO + CLINC", "clinc_macro_f1")]):
        sub = df[(df.data == data) & (df.method.isin(methods))]
        sets = [("korean_macro_f1", "Korean"), (fk, "Foreign"), ("worst_group_f1", "Worst-grp")]
        x = np.arange(len(sets)); w = 0.2
        for i, meth in enumerate(methods):
            d = sub[sub.method == meth]
            vals = [d[mc].mean()*100 for mc, _ in sets]
            errs = [d[mc].std()*100 for mc, _ in sets]
            xpos = x + (i-1.5)*w
            ax.bar(xpos, vals, w, yerr=errs, capsize=2,
                   label=L_METHOD[meth], color=C_METHOD[meth])
            for xp, v, e in zip(xpos, vals, errs):
                ax.text(xp, v + e + 1.2, f"{v:.0f}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x); ax.set_xticklabels([n for _, n in sets])
        ax.set_title(dname)
        ax.set_ylim(0, 100)
    axes[0].set_ylabel("macro-F1 (%)")
    handles, lbls = axes[0].get_legend_handles_labels()
    fig.legend(handles, lbls, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Sampling method comparison (3 models × 3 seeds, mean±std)", fontsize=13)
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig("fig4_method_bars.png", bbox_inches="tight")
    plt.close(fig)
    print("저장: fig4_method_bars.png")

def fig5_tradeoff(df):
    methods = ["none", "lang", "hier-0.5", "hier-0.7"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, (data, dname, fk) in zip(
            axes, [("unified", "KO + Banking", "banking_macro_f1"),
                   ("unified_kc", "KO + CLINC", "clinc_macro_f1")]):
        sub = df[(df.data == data) & (df.method.isin(methods))]
        for meth in methods:
            d = sub[sub.method == meth]
            ax.scatter(d[fk].mean()*100, d["korean_macro_f1"].mean()*100,
                       s=160, color=C_METHOD[meth], label=L_METHOD[meth],
                       edgecolor="black", linewidth=0.6, zorder=3)
        ax.set_xlabel("Foreign macro-F1 (%)")
        ax.set_ylabel("Korean macro-F1 (%)")
        ax.set_title(dname)
    handles, lbls = axes[0].get_legend_handles_labels()
    fig.legend(handles, lbls, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Trade-off: majority (Korean) vs minority (Foreign)", fontsize=13)
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig("fig5_tradeoff.png", bbox_inches="tight")
    plt.close(fig)
    print("저장: fig5_tradeoff.png")

def fig6_domain_delta():

    import glob, json, os
    EN = {"음식점": "Restaurant", "의복의류점": "Clothing", "소매": "Retail",
          "생활서비스": "Life-service", "부동산": "Real-estate", "카페": "Cafe",
          "숙박": "Lodging", "학원": "Academy", "관광여가오락": "Tourism",
          "차량등록": "Vehicle-reg", "교통": "Transport", "상수도": "Water",
          "여권": "Passport", "banking": "Banking", "clinc": "CLINC"}
    files = glob.glob("results/unified__*__seed*.json")
    if not files:
        print("건너뜀: fig6 (results/*.json 없음 — train 시 저장된 JSON 필요)")
        return
    agg = {"none": {}, "hier-0.5": {}}
    for f in files:
        d = json.load(open(f, encoding="utf-8"))
        if d.get("data") != "unified" or "_group_f1" not in d:
            continue
        if d.get("loss", "ce") != "ce":
            continue
        key = d["sampling"] + (f"-{d['alpha']}" if d["sampling"] == "hier" else "")
        if key not in agg:
            continue
        for dom, v in d["_group_f1"].items():
            agg[key].setdefault(dom, []).append(v)
    doms = sorted(set(agg["none"]) & set(agg["hier-0.5"]))
    if not doms:
        print("건너뜀: fig6 (none/hier-0.5 도메인 데이터 부족)")
        return
    delta = [(np.mean(agg["hier-0.5"][d]) - np.mean(agg["none"][d])) * 100 for d in doms]
    order = np.argsort(delta)
    doms = [doms[i] for i in order]; delta = [delta[i] for i in order]
    labels = [EN.get(d, d) for d in doms]
    colors = [C_WO if v >= 0 else C_FO for v in delta]
    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.barh(labels, delta, color=colors)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel(r"$\Delta$ macro-F1 (Hier-0.5 - None, %p)")
    ax.set_title("Per-domain improvement (KO+Banking)")
    for b, v in zip(bars, delta):
        ax.text(v + (0.3 if v >= 0 else -0.3), b.get_y() + b.get_height()/2,
                f"{v:+.1f}", va="center", ha="left" if v >= 0 else "right", fontsize=8)
    fig.tight_layout()
    fig.savefig("fig6_domain_delta.png", bbox_inches="tight")
    plt.close(fig)
    print("저장: fig6_domain_delta.png")

if __name__ == "__main__":
    df = load()
    fig1_data_imbalance()
    fig2_negative_transfer()
    fig3_alpha_sweep(df)
    fig4_method_bars(df)
    fig5_tradeoff(df)
    fig6_domain_delta()
    print("\n완료. 논문에 넣을 그림을 골라서 사용하세요.")
