from datasets import load_dataset, DatasetDict, concatenate_datasets
from collections import Counter
import json, os

# ── label unification ──────────────────────────────────────────────
# every dataset uses different names/orderings — we map all to:
# 0 = entailment, 1 = neutral, 2 = contradiction

LABEL_MAPS = {
    "snli": {0: 0, 1: 1, 2: 2},          # already correct order
    "multi_nli": {0: 2, 1: 0, 2: 1},      # mnli: 0=contra,1=ent,2=neutral
    "fever": {"SUPPORTS": 0, "REFUTES": 2, "NOT ENOUGH INFO": 1},
    "vitaminc": {"SUPPORTS": 0, "REFUTES": 2, "NOT ENOUGH INFO": 1},
    "anli": {0: 0, 1: 1, 2: 2},           # already correct order
}

def unify(example, dataset_name, premise_col, hypothesis_col, label_col):
    label_raw = example[label_col]
    mapped = LABEL_MAPS[dataset_name].get(label_raw, -1)
    return {
        "premise":    example[premise_col],
        "hypothesis": example[hypothesis_col],
        "label":      mapped,
        "source":     dataset_name,
    }

# ── load & process each dataset ───────────────────────────────────

def load_snli():
    ds = load_dataset("snli")
    # snli has -1 labels for unannotated — drop them
    ds = ds.filter(lambda x: x["label"] != -1)
    return ds.map(lambda x: unify(x, "snli", "premise", "hypothesis", "label"),
                  remove_columns=ds["train"].column_names)

def load_mnli():
    ds = load_dataset("multi_nli")
    # mnli has no test labels — use validation_matched as test
    return DatasetDict({
        "train": ds["train"].map(
            lambda x: unify(x, "multi_nli", "premise", "hypothesis", "label"),
            remove_columns=ds["train"].column_names),
        "validation": ds["validation_matched"].map(
            lambda x: unify(x, "multi_nli", "premise", "hypothesis", "label"),
            remove_columns=ds["validation_matched"].column_names),
        "test": ds["validation_mismatched"].map(
            lambda x: unify(x, "multi_nli", "premise", "hypothesis", "label"),
            remove_columns=ds["validation_mismatched"].column_names),
    })

def load_fever():
    # using fever nli mirror — same data, modern parquet format
    ds = load_dataset("pietrolesci/nli_fever")
    
    label_map = {"entailment": 0, "neutral": 1, "contradiction": 2}
    
    def proc(x):
        return {
            "premise":    x["premise"],
            "hypothesis": x["hypothesis"],
            "label":      label_map.get(x["label"], -1),
            "source":     "fever",
        }
    
    return ds.map(proc, remove_columns=ds["train"].column_names)

def load_vitaminc():
    ds = load_dataset("tals/vitaminc")
    return ds.map(
        lambda x: unify(x, "vitaminc", "claim", "evidence", "label"),
        remove_columns=ds["train"].column_names)

def load_anli():
    splits = {}
    combined_train, combined_val, combined_test = [], [], []
    for round_name in ["r1", "r2", "r3"]:
        ds = load_dataset("anli")
        key = f"train_{round_name}"
        combined_train.append(ds[key].map(
            lambda x: unify(x, "anli", "premise", "hypothesis", "label"),
            remove_columns=ds[key].column_names))
        combined_val.append(ds[f"dev_{round_name}"].map(
            lambda x: unify(x, "anli", "premise", "hypothesis", "label"),
            remove_columns=ds[f"dev_{round_name}"].column_names))
        combined_test.append(ds[f"test_{round_name}"].map(
            lambda x: unify(x, "anli", "premise", "hypothesis", "label"),
            remove_columns=ds[f"test_{round_name}"].column_names))
    return DatasetDict({
        "train":      concatenate_datasets(combined_train),
        "validation": concatenate_datasets(combined_val),
        "test":       concatenate_datasets(combined_test),
    })

# ── combine everything ─────────────────────────────────────────────

def build_combined():
    print("Loading SNLI...")
    snli = load_snli()
    print("Loading MNLI...")
    mnli = load_mnli()
    print("Loading FEVER...")
    fever = load_fever()
    print("Loading VitaminC...")
    vitc = load_vitaminc()
    print("Loading ANLI...")
    anli = load_anli()

    # cast all label columns to plain int64 so they can be concatenated
    from datasets import Value
    def cast_label(ds):
        return ds.cast_column("label", Value("int64"))

    snli  = DatasetDict({k: cast_label(v) for k, v in snli.items()})
    mnli  = DatasetDict({k: cast_label(v) for k, v in mnli.items()})
    fever = DatasetDict({k: cast_label(v) for k, v in fever.items()})
    vitc  = DatasetDict({k: cast_label(v) for k, v in vitc.items()})
    anli  = DatasetDict({k: cast_label(v) for k, v in anli.items()})

    combined = DatasetDict({
        "train": concatenate_datasets([
            snli["train"], mnli["train"],
            fever["train"], vitc["train"], anli["train"]
        ]),
        "validation": concatenate_datasets([
            snli["validation"], mnli["validation"],
            fever["dev"], vitc["validation"], anli["validation"]
        ]),
        "test": concatenate_datasets([
            snli["test"], mnli["test"],
            fever["test"], anli["test"]
        ]),
    })

    combined = combined.filter(lambda x: x["label"] != -1)
    return combined
# ── compute class weights ──────────────────────────────────────────

def compute_class_weights(dataset):
    counts = Counter(dataset["label"])
    total = sum(counts.values())
    n_classes = 3
    weights = {
        cls: round(total / (n_classes * counts[cls]), 4)
        for cls in range(n_classes)
    }
    print(f"\nClass counts: {dict(counts)}")
    print(f"Class weights: {weights}")
    return weights

# ── run ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    os.makedirs("data/unified", exist_ok=True)
    os.makedirs("data/stats", exist_ok=True)

    combined = build_combined()

    print(f"\nDataset sizes:")
    for split, ds in combined.items():
        print(f"  {split}: {len(ds):,} examples")

    weights = compute_class_weights(combined["train"])

    # save dataset
    combined.save_to_disk("data/unified/nli_combined")
    print("\nDataset saved to data/unified/nli_combined")

    # save class weights for Person 1
    with open("data/stats/class_weights.json", "w") as f:
        json.dump(weights, f, indent=2)
    print("Class weights saved to data/stats/class_weights.json")