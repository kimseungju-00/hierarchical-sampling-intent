import pandas as pd
from sklearn.model_selection import train_test_split
from datasets import load_dataset

SEED = 42

def to_frame(split_ds):

    df = split_ds.to_pandas()
    text_col = next((c for c in ["text", "sentence", "query"] if c in df.columns), None)
    assert text_col, f"텍스트 컬럼 못 찾음: {list(df.columns)}"

    feats = split_ds.features
    if "label" in df.columns and hasattr(feats.get("label", None), "names"):
        names = feats["label"].names
        label_str = df["label"].map(lambda i: names[int(i)])
    else:
        lab_col = next((c for c in ["label_text", "category", "intent", "label"]
                        if c in df.columns), None)
        assert lab_col, f"라벨 컬럼 못 찾음: {list(df.columns)}"
        label_str = df[lab_col].astype(str)

    return pd.DataFrame({"text": df[text_col].astype(str), "label": label_str})

try:
    ds = load_dataset("PolyAI/banking77")
    print("[로드] PolyAI/banking77")
except Exception as e:
    print(f"[경고] PolyAI 로드 실패({type(e).__name__}) → mteb/banking77 폴백")
    ds = load_dataset("mteb/banking77")
    print("[로드] mteb/banking77")

train_full = to_frame(ds["train"])
test_df    = to_frame(ds["test"])
print(f"    원본 train {len(train_full):,} / test {len(test_df):,}")

labels = sorted(pd.concat([train_full["label"], test_df["label"]]).unique())
label2id = {l: i for i, l in enumerate(labels)}
print(f"    클래스 수: {len(labels)}")

train_df, valid_df = train_test_split(
    train_full, test_size=0.10, stratify=train_full["label"], random_state=SEED)

for name, part in [("train", train_df), ("valid", valid_df), ("test", test_df)]:
    part = part.copy()
    part["label_id"] = part["label"].map(label2id)
    part["domain"] = "banking"
    part = part[["text", "label", "label_id", "domain"]].reset_index(drop=True)
    part.to_csv(f"banking_{name}.csv", index=False, encoding="utf-8-sig")
    print(f"    banking_{name}.csv : {len(part):,}행")

with open("banking_label_names.txt", "w", encoding="utf-8") as fp:
    fp.write("\n".join(labels))

print(f"\n완료: banking_train/valid/test.csv, banking_label_names.txt (num_labels={len(labels)})")
