import glob
import os
import warnings
import pandas as pd

warnings.filterwarnings("ignore", category=UserWarning, module="openpyxl")

INPUT_DIR      = "./aihub_korean"
OUTPUT_CSV     = "korean_intent_all13.csv"
DIST_CSV       = "korean_intent_dist_all13.csv"
RARE_THRESHOLD = 10

CUSTOMER_SPEAKERS = {"고객", "민원인"}
DOMAIN_NORMALIZE  = {"부동산업": "부동산"}

def norm_series(s):
    return s.astype("string").str.strip()

def load_dialog(d):

    d = d[d["QA"].pipe(norm_series) == "Q"].copy()
    return pd.DataFrame({
        "text":   norm_series(d["SENTENCE"]),
        "label":  norm_series(d["MAIN"]),
        "domain": norm_series(d["DOMAIN"]),
    })

def load_admin(d):

    cols = list(d.columns)
    label_col = "intent" if "intent" in cols else ("main" if "main" in cols else None)
    assert label_col, f"[오류] intent/main 컬럼 없음: {cols}"
    domain_col = cols[0]

    d = d[norm_series(d["화자"]) == "민원인"].copy()
    return pd.DataFrame({
        "text":   norm_series(d["question"]),
        "label":  norm_series(d[label_col]),
        "domain": norm_series(d[domain_col]),
    })

files = sorted(glob.glob(os.path.join(INPUT_DIR, "*.xlsx")))
assert files, f"[오류] {INPUT_DIR} 에서 .xlsx 없음"
print(f"[1] 엑셀 파일: {len(files)}개")

parts = []
for f in files:
    d = pd.read_excel(f)
    d.columns = [str(c).strip() for c in d.columns]
    name = os.path.basename(f)

    if "SPEAKER" in d.columns and "QA" in d.columns:
        part, kind = load_dialog(d), "대화형"
    elif "화자" in d.columns and "question" in d.columns:
        part, kind = load_admin(d), "공공행정"
    else:
        print(f"    [경고] 스키마 판별 실패, 건너뜀: {name} / {list(d.columns)}")
        continue

    parts.append(part)
    print(f"    - {name[:22]:<24} [{kind}]  질문자 {len(part):,}행")

df = pd.concat(parts, ignore_index=True)

df["domain"] = df["domain"].replace(DOMAIN_NORMALIZE)
df = df[df["text"].notna() & (df["text"] != "")]
df = df[df["label"].notna() & (df["label"] != "")]
dup = df.duplicated(subset=["text", "label"]).sum()
df = df.drop_duplicates(subset=["text", "label"]).reset_index(drop=True)
print(f"\n[2] 통합 정리: 중복 -{dup:,}  →  최종 {len(df):,}행")

n, k = len(df), df["label"].nunique()
vc = df["label"].value_counts()
print(f"\n[3] 분포")
print(f"    질의 수 : {n:,}   고유 라벨 : {k:,}   라벨당 평균 : {n/k:.1f}")
print(f"    [누적 커버리지]")
for topn in [50, 77, 100, 150, 200, 300]:
    print(f"      상위 {topn:>3}개: {vc.head(topn).sum()/n*100:5.1f}%")
print(f"    [희소 라벨]")
for th in [5, 10, 20, 50]:
    c = (vc < th).sum()
    print(f"      {th:>2}개 미만: {c:,}개 ({c/k*100:.1f}%)")
print(f"\n    [도메인별 질의 수] (13개 확인)")
print(df["domain"].value_counts().to_string())

df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
cross = df.groupby("label")["domain"].nunique()
dist = (vc.rename_axis("label").reset_index(name="count")
        .assign(n_domains=lambda x: x["label"].map(cross)))
dist.to_csv(DIST_CSV, index=False, encoding="utf-8-sig")
print(f"\n[4] 저장: {OUTPUT_CSV} ({n:,}행, {k}개 라벨) / {DIST_CSV}")
