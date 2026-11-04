import sys
import pandas as pd

SEED = 42
second = sys.argv[1] if len(sys.argv) > 1 else "clinc"
out    = sys.argv[2] if len(sys.argv) > 2 else "unified_kc"

def read(prefix):
    return {s: pd.read_csv(f"{prefix}_{s}.csv") for s in ["train", "valid", "test"]}

ko = read("korean")
sd = read(second)

ko_labels = sorted(pd.concat([ko[s]["label"] for s in ko]).unique())
sd_labels = sorted(pd.concat([sd[s]["label"] for s in sd]).unique())
labels = list(ko_labels) + list(sd_labels)
label2id = {l: i for i, l in enumerate(labels)}
assert len(labels) == len(set(labels)), "라벨 충돌"
print(f"통합: 한국어 {len(ko_labels)} + {second} {len(sd_labels)} = {len(labels)} 클래스")

for split in ["train", "valid", "test"]:
    df = pd.concat([ko[split], sd[split]], ignore_index=True)
    df["label_id"] = df["label"].map(label2id)
    df = df[["text", "label", "label_id", "domain"]]
    if split == "train":
        df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)
    df.to_csv(f"{out}_{split}.csv", index=False, encoding="utf-8-sig")
    ko_n = df["domain"].isin(ko["train"]["domain"].unique()).sum()
    sd_n = len(df) - ko_n
    print(f"  {out}_{split}.csv : {len(df):,}행 (한국어 {ko_n:,} / {second} {sd_n:,})")

with open(f"{out}_label_names.txt", "w", encoding="utf-8") as fp:
    fp.write("\n".join(labels))
print(f"\n완료: {out}_train/valid/test.csv, {out}_label_names.txt (num_labels={len(labels)})")
