import pandas as pd
from datasets import load_dataset

OOS_NAMES = {"oos", "ood", "out_of_scope", "no_intent"}

def from_clinc_oos():
    ds = load_dataset("clinc/clinc_oos", "plus")
    names = ds["train"].features["intent"].names
    oos_ids = {i for i, n in enumerate(names) if n.lower() in OOS_NAMES}
    def conv(split):
        df = ds[split].to_pandas()
        df = df[~df["intent"].isin(oos_ids)]
        return pd.DataFrame({"text": df["text"].astype(str),
                             "label": df["intent"].map(lambda i: names[int(i)])})
    return conv("train"), conv("validation"), conv("test")

def from_deeppavlov():
    ds = load_dataset("DeepPavlov/clinc150")
    def conv(split):
        df = ds[split].to_pandas()
        lab = "labels" if "labels" in df.columns else "label"
        txt = "utterance" if "utterance" in df.columns else "text"
        df = df[~df[lab].astype(str).str.lower().isin(OOS_NAMES)]
        return pd.DataFrame({"text": df[txt].astype(str), "label": df[lab].astype(str)})
    val = "validation" if "validation" in ds else "valid"
    return conv("train"), conv(val), conv("test")

try:
    tr, va, te = from_clinc_oos()
    print("[로드] clinc/clinc_oos (plus)")
except Exception as e:
    print(f"[경고] clinc_oos 실패({type(e).__name__}) → DeepPavlov/clinc150 폴백")
    tr, va, te = from_deeppavlov()
    print("[로드] DeepPavlov/clinc150")

labels = sorted(pd.concat([tr["label"], va["label"], te["label"]]).unique())
label2id = {l: i for i, l in enumerate(labels)}
print(f"    클래스 수(OOS 제외): {len(labels)}")
assert len(labels) == 150, f"[주의] 150이 아님({len(labels)}) — OOS 라벨 표기 확인 필요"

for name, part in [("train", tr), ("valid", va), ("test", te)]:
    part = part.copy()
    part["label_id"] = part["label"].map(label2id)
    part["domain"] = "clinc"
    part = part[["text", "label", "label_id", "domain"]].reset_index(drop=True)
    part.to_csv(f"clinc_{name}.csv", index=False, encoding="utf-8-sig")
    print(f"    clinc_{name}.csv : {len(part):,}행")

with open("clinc_label_names.txt", "w", encoding="utf-8") as fp:
    fp.write("\n".join(labels))
print(f"\n완료: clinc_train/valid/test.csv, clinc_label_names.txt (num_labels={len(labels)})")
