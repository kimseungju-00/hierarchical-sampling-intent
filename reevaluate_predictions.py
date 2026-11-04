import argparse, glob, json, os, time
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding)

CSV = "results/summary_sampling.csv"
OUT = "results/reeval"
CHECK = os.path.join(OUT, "check.csv")
MAXLEN = 64
BATCH = 32
TOL = 1e-4
FOREIGN = ["banking", "clinc"]

def find_best_checkpoint(tag):

    cps = glob.glob(os.path.join("results", tag, "checkpoint-*"))
    if not cps:
        raise FileNotFoundError(f"체크포인트 없음: {tag}")
    latest = max(cps, key=lambda p: int(p.rsplit("-", 1)[1]))
    with open(os.path.join(latest, "trainer_state.json"), encoding="utf-8") as fp:
        state = json.load(fp)
    name = os.path.basename(state["best_model_checkpoint"].replace("\\", "/"))
    path = os.path.join("results", tag, name)
    if not os.path.isdir(path):
        raise FileNotFoundError(f"best 체크포인트 없음: {path}")
    return path, state["best_metric"]

@torch.no_grad()
def predict(model, tok, texts, device):

    collator = DataCollatorWithPadding(tok)
    preds = []
    for i in range(0, len(texts), BATCH):
        enc = tok(texts[i:i + BATCH], truncation=True, max_length=MAXLEN)
        batch = collator([{k: v[j] for k, v in enc.items()} for j in range(len(enc["input_ids"]))])
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.autocast("cuda", enabled=device == "cuda"):
            logits = model(**batch).logits
        preds.append(logits.argmax(-1).cpu().numpy())
    return np.concatenate(preds).astype("int32")

def generate(tag, ckpt, splits, device):
    tok = AutoTokenizer.from_pretrained(ckpt)
    model = AutoModelForSequenceClassification.from_pretrained(ckpt, dtype=torch.float32)
    model.to(device).eval()
    result = {s: predict(model, tok, df["text"].tolist(), device) for s, df in splits.items()}
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    path = os.path.join(OUT, f"{tag}.npz")
    tmp = path + ".tmp"
    with open(tmp, "wb") as fp:
        np.savez_compressed(fp, **result)
    os.replace(tmp, path)

def test_metrics(labels, preds, dom):

    out = {"test_accuracy": accuracy_score(labels, preds),
           "test_macro_f1": f1_score(labels, preds, average="macro")}
    foreign = np.isin(dom, FOREIGN)
    if foreign.any() and (~foreign).any():
        fname = "banking" if (dom == "banking").any() else "clinc"
        out["korean_macro_f1"] = f1_score(labels[~foreign], preds[~foreign], average="macro")
        out[f"{fname}_macro_f1"] = f1_score(labels[foreign], preds[foreign], average="macro")
        vals = np.array([f1_score(labels[dom == d], preds[dom == d], average="macro")
                         for d in sorted(set(dom)) if (dom == d).sum() >= 5])
        out["worst_group_f1"] = vals.min()
        out["group_gap"] = vals.max() - vals.min()
        out["group_std"] = vals.std()
    return out

def check(row, best_metric, preds, splits):
    te, va = splits["test"], splits["valid"]
    got = test_metrics(te["label_id"].to_numpy(), preds["test"], te["domain"].to_numpy())
    diffs = {k: abs(v - row[k]) for k, v in got.items()}
    worst = max(diffs, key=diffs.get)
    valid_f1 = f1_score(va["label_id"].to_numpy(), preds["valid"], average="macro")
    return {"tag": row["tag"], "data": row["data"], "model": row["model"],
            "sampling": row["sampling"], "alpha": row["alpha"], "loss": row["loss"], "seed": row["seed"],
            "max_test_diff": round(diffs[worst], 6), "worst_metric": worst,
            "test_ok": diffs[worst] <= TOL,
            "valid_f1_reeval": round(valid_f1, 6), "valid_f1_best_metric": round(best_metric, 6),
            "valid_diff": round(abs(valid_f1 - best_metric), 6),
            "valid_ok": abs(valid_f1 - best_metric) <= TOL}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="앞에서 N개 실험만 처리(시험용)")
    a = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    runs = pd.read_csv(CSV)
    if a.limit:
        runs = runs.head(a.limit)
    print(f"실험 {len(runs)}개 / device={device}", flush=True)

    cache, rows, errors = {}, [], []
    for i, (_, row) in enumerate(runs.iterrows(), 1):
        tag, t0 = row["tag"], time.time()
        try:
            if row["data"] not in cache:
                cache[row["data"]] = {s: pd.read_csv(f"{row['data']}_{s}.csv").assign(
                    text=lambda d: d["text"].astype(str)) for s in ["valid", "test"]}
            splits = cache[row["data"]]
            ckpt, best = find_best_checkpoint(tag)
            path = os.path.join(OUT, f"{tag}.npz")
            reused = os.path.exists(path)
            if not reused:
                generate(tag, ckpt, splits, device)
            with np.load(path) as z:
                preds = {k: z[k] for k in z.files}
            r = check(row, best, preds, splits)
            rows.append(r)
            pd.DataFrame(rows).to_csv(CHECK, index=False, encoding="utf-8-sig")
            print(f"[{i}/{len(runs)}] {'재사용' if reused else f'{time.time()-t0:.0f}s'} "
                  f"test차이={r['max_test_diff']:.5f}({r['worst_metric']}) "
                  f"valid차이={r['valid_diff']:.5f} "
                  f"{'OK' if r['test_ok'] and r['valid_ok'] else '불일치'} {tag}", flush=True)
        except Exception as e:
            errors.append((tag, repr(e)))
            print(f"[{i}/{len(runs)}] 오류 {tag}: {e!r}", flush=True)

    ok = sum(r["test_ok"] and r["valid_ok"] for r in rows)
    print(f"\n완료: 일치 {ok} / 불일치 {len(rows)-ok} / 오류 {len(errors)} (전체 {len(runs)})")
    for t, e in errors:
        print(f"  오류 {t}: {e}")
    print(f"예측: {OUT}/*.npz / 검증표: {CHECK}")

if __name__ == "__main__":
    main()
