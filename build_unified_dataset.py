import pandas as pd

SEED = 42

def read_splits(prefix):
    return {s: pd.read_csv(f"{prefix}_{s}.csv") for s in ["train", "valid", "test"]}

ko = read_splits("korean")
bk = read_splits("banking")

ko_labels = sorted(pd.concat([ko[s]["label"] for s in ko]).unique())
bk_labels = sorted(pd.concat([bk[s]["label"] for s in bk]).unique())
unified_labels = list(ko_labels) + list(bk_labels)
label2id = {l: i for i, l in enumerate(unified_labels)}
assert len(unified_labels) == len(set(unified_labels)), "라벨 충돌 발생"
print(f"통합 클래스: 한국어 {len(ko_labels)} + 은행 {len(bk_labels)} = {len(unified_labels)}")

for split in ["train", "valid", "test"]:
    df = pd.concat([ko[split], bk[split]], ignore_index=True)
    df["label_id"] = df["label"].map(label2id)
    df = df[["text", "label", "label_id", "domain"]]
    if split == "train":
        df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)
    df.to_csv(f"unified_{split}.csv", index=False, encoding="utf-8-sig")

    ko_n = (~df["domain"].eq("banking")).sum()
    bk_n = df["domain"].eq("banking").sum()
    print(f"  unified_{split}.csv : {len(df):,}행  (한국어 {ko_n:,} / 은행 {bk_n:,})")

with open("unified_label_names.txt", "w", encoding="utf-8") as fp:
    fp.write("\n".join(unified_labels))

print(f"\n완료: unified_train/valid/test.csv, unified_label_names.txt (num_labels={len(unified_labels)})")
