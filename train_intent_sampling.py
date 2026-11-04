import argparse, json, os, time
import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          TrainingArguments, Trainer, EarlyStoppingCallback,
                          DataCollatorWithPadding, set_seed)
from sklearn.metrics import accuracy_score, f1_score

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data",  default="unified", help="unified / korean / banking (파일 prefix)")
    p.add_argument("--model", default="microsoft/mdeberta-v3-base")
    p.add_argument("--seed",  type=int, default=42)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--accum", type=int, default=2)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--lr",    type=float, default=2e-5)
    p.add_argument("--maxlen", type=int, default=64)
    p.add_argument("--grad_ckpt", action="store_true", help="메모리 더 부족할 때")
    p.add_argument("--outdir", default="results")
    p.add_argument("--sampling", default="none", choices=["none", "lang", "hier"])
    p.add_argument("--alpha", type=float, default=1.0, help="균형 강도(온도): 1=완전균형, 0.5=제곱근보정")
    p.add_argument("--loss", default="ce", choices=["ce", "cwl"],
                   help="ce=표준 교차엔트로피, cwl=클래스 가중 손실(class-weighted loss)")
    return p.parse_args()

def load_split(prefix, split):
    df = pd.read_csv(f"{prefix}_{split}.csv")
    df["text"] = df["text"].astype(str)
    return df

def metrics(labels, preds):
    return {"accuracy": accuracy_score(labels, preds),
            "macro_f1": f1_score(labels, preds, average="macro")}

def make_lang(domain):

    return "en" if domain in ("banking", "clinc") else "ko"

def sample_weights(df, mode, alpha=1.0):

    import numpy as np
    if mode == "none":
        return None

    lang = df["domain"].map(make_lang)
    if mode == "lang":
        key = lang
    elif mode == "hier":
        key = lang + "|" + df["domain"]
    else:
        return None

    n = key.value_counts()

    if mode == "lang":
        L = key.nunique()
        target = {g: 1.0 / L for g in n.index}
    else:
        langs = sorted({k.split("|")[0] for k in n.index})
        L = len(langs)
        Dl = {l: sum(k.split("|")[0] == l for k in n.index) for l in langs}
        target = {k: (1.0 / L) * (1.0 / Dl[k.split("|")[0]]) for k in n.index}

    total = len(df)
    orig = {g: n[g] / total for g in n.index}
    grp_prob = {g: (target[g] ** alpha) * (orig[g] ** (1 - alpha)) for g in n.index}
    s = sum(grp_prob.values())
    grp_prob = {g: v / s for g, v in grp_prob.items()}

    w = key.map(lambda g: grp_prob[g] / n[g]).to_numpy(dtype="float64")
    return w / w.sum()

class BalancedTrainer(Trainer):

    def __init__(self, *args, sample_w=None, class_w=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._sample_w = sample_w
        self._class_w = class_w

    def _get_train_sampler(self, *args, **kwargs):
        if self._sample_w is None:
            return super()._get_train_sampler(*args, **kwargs)
        import torch as _t
        from torch.utils.data import WeightedRandomSampler
        w = _t.as_tensor(self._sample_w, dtype=_t.double)
        return WeightedRandomSampler(weights=w, num_samples=len(w), replacement=True)

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        if self._class_w is None:
            return super().compute_loss(model, inputs, return_outputs=return_outputs, **kwargs)
        import torch as _t
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        w = self._class_w.to(logits.device)
        loss = _t.nn.functional.cross_entropy(logits, labels, weight=w)
        return (loss, outputs) if return_outputs else loss

def class_weights(df, num_labels):

    import numpy as np, torch as _t
    counts = np.bincount(df["label_id"].to_numpy(), minlength=num_labels).astype("float64")
    counts[counts == 0] = 1.0
    N, K = counts.sum(), num_labels
    w = N / (K * counts)
    return _t.tensor(w, dtype=_t.float32)

def main():
    a = parse_args()
    set_seed(a.seed)
    os.makedirs(a.outdir, exist_ok=True)
    samp_tag = a.sampling if a.sampling == "none" else f"{a.sampling}-a{a.alpha}"
    if a.loss == "cwl":
        samp_tag = f"{samp_tag}+cwl"
    tag = f"{a.data}__{a.model.replace('/','-')}__{samp_tag}__seed{a.seed}"
    print(f"=== {tag} ===  (sampling={a.sampling}, alpha={a.alpha})")

    tr_df, va_df, te_df = (load_split(a.data, s) for s in ["train", "valid", "test"])
    num_labels = int(pd.concat([tr_df, va_df, te_df])["label_id"].max()) + 1
    print(f"데이터: train {len(tr_df):,} / valid {len(va_df):,} / test {len(te_df):,} | 클래스 {num_labels}")

    tok = AutoTokenizer.from_pretrained(a.model)

    def encode(df):
        ds = Dataset.from_pandas(df[["text", "label_id"]].rename(columns={"label_id": "labels"}),
                                 preserve_index=False)
        return ds.map(lambda b: tok(b["text"], truncation=True, max_length=a.maxlen),
                      batched=True, remove_columns=["text"])

    tr_ds, va_ds = encode(tr_df), encode(va_df)

    try:
        model = AutoModelForSequenceClassification.from_pretrained(
            a.model, num_labels=num_labels, use_safetensors=True, dtype=torch.float32)
    except Exception:
        model = AutoModelForSequenceClassification.from_pretrained(
            a.model, num_labels=num_labels, dtype=torch.float32)
    if a.grad_ckpt:
        model.gradient_checkpointing_enable()

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        return metrics(labels, np.argmax(logits, axis=-1))

    import inspect
    valid = set(inspect.signature(TrainingArguments.__init__).parameters)

    wanted = dict(
        output_dir=os.path.join(a.outdir, tag),
        per_device_train_batch_size=a.batch,
        per_device_eval_batch_size=32,
        gradient_accumulation_steps=a.accum,
        learning_rate=a.lr,
        num_train_epochs=a.epochs,
        warmup_ratio=0.1,
        weight_decay=0.01,
        fp16=torch.cuda.is_available(),
        logging_steps=50,
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        seed=a.seed,
        report_to="none",
    )
    if "eval_strategy" in valid:
        wanted["eval_strategy"] = "epoch"
    elif "evaluation_strategy" in valid:
        wanted["evaluation_strategy"] = "epoch"
    if "save_strategy" in valid:
        wanted["save_strategy"] = "epoch"

    ta_kwargs = {k: v for k, v in wanted.items() if k in valid}
    dropped = [k for k in wanted if k not in valid]
    if dropped:
        print(f"[알림] 이 transformers 버전이 지원하지 않아 생략된 인자: {dropped}")
    args = TrainingArguments(**ta_kwargs)

    trainer_params = set(inspect.signature(Trainer.__init__).parameters)
    tok_kw = {"processing_class": tok} if "processing_class" in trainer_params else {"tokenizer": tok}

    sw = sample_weights(tr_df.reset_index(drop=True), a.sampling, a.alpha)
    if sw is not None:
        _lang = tr_df["domain"].map(make_lang).reset_index(drop=True)
        exp_lang = pd.Series(sw).groupby(_lang).sum()
        print(f"[샘플링] {a.sampling} α={a.alpha} | 기대 언어노출: "
              + ", ".join(f"{k}={v:.3f}" for k, v in exp_lang.items()))

    cw = class_weights(tr_df, num_labels) if a.loss == "cwl" else None
    if cw is not None:
        print(f"[손실] class-weighted loss 적용 (가중치 min={cw.min():.3f}, max={cw.max():.3f})")

    trainer = BalancedTrainer(
        model=model, args=args,
        train_dataset=tr_ds, eval_dataset=va_ds,
        data_collator=DataCollatorWithPadding(tok),
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
        sample_w=sw, class_w=cw,
        **tok_kw,
    )
    trainer.train()

    te_ds = encode(te_df)
    t0 = time.time()
    pred = trainer.predict(te_ds)
    ms_per_query = (time.time() - t0) / len(te_df) * 1000
    preds = np.argmax(pred.predictions, axis=-1)
    labels = pred.label_ids

    result = {"tag": tag, "data": a.data, "model": a.model,
              "sampling": a.sampling, "alpha": a.alpha, "loss": a.loss,
              "seed": a.seed, "num_labels": num_labels, "ms_per_query": round(ms_per_query, 2)}
    ov = metrics(labels, preds)
    result["test_accuracy"] = round(ov["accuracy"], 4)
    result["test_macro_f1"] = round(ov["macro_f1"], 4)

    dom = te_df["domain"].values
    is_foreign = np.isin(dom, ["banking", "clinc"])
    if is_foreign.any() and (~is_foreign).any():
        foreign_name = "banking" if (dom == "banking").any() else "clinc"
        for name, mask in [("korean", ~is_foreign), (foreign_name, is_foreign)]:
            m = metrics(labels[mask], preds[mask])
            result[f"{name}_accuracy"] = round(m["accuracy"], 4)
            result[f"{name}_macro_f1"] = round(m["macro_f1"], 4)

        group_f1 = {}
        for d in sorted(set(dom)):
            mask = (dom == d)
            if mask.sum() >= 5:
                group_f1[d] = f1_score(labels[mask], preds[mask], average="macro")
        if group_f1:
            vals = np.array(list(group_f1.values()))
            result["worst_group_f1"] = round(vals.min(), 4)
            result["group_gap"] = round(vals.max() - vals.min(), 4)
            result["group_std"] = round(vals.std(), 4)
            result["_group_f1"] = {k: round(v, 4) for k, v in sorted(group_f1.items())}
            print(f"[그룹평가] worst={vals.min():.3f} gap={vals.max()-vals.min():.3f} std={vals.std():.3f}")

    with open(os.path.join(a.outdir, f"{tag}.json"), "w", encoding="utf-8") as fp:
        json.dump(result, fp, ensure_ascii=False, indent=2)
    schema = ["tag", "data", "model", "sampling", "alpha", "loss", "seed", "num_labels", "ms_per_query",
              "test_accuracy", "test_macro_f1",
              "korean_accuracy", "korean_macro_f1",
              "banking_accuracy", "banking_macro_f1",
              "clinc_accuracy", "clinc_macro_f1",
              "worst_group_f1", "group_gap", "group_std"]
    summ = os.path.join(a.outdir, "summary_sampling.csv")
    row = pd.DataFrame([result]).reindex(columns=schema)
    row.to_csv(summ, mode="a", header=not os.path.exists(summ),
               index=False, encoding="utf-8-sig")

    print("\n=== 결과 ===")
    for k, v in result.items():
        print(f"  {k}: {v}")

if __name__ == "__main__":
    main()
