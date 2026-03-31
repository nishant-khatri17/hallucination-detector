from datasets import load_from_disk
import json

ds = load_from_disk("data/unified/nli_combined")

# check 1: all labels are 0, 1, or 2
for split in ds:
    bad = [x for x in ds[split]["label"] if x not in [0, 1, 2]]
    assert len(bad) == 0, f"{split} has {len(bad)} invalid labels!"
    print(f"{split}: labels OK ({len(ds[split]):,} rows)")

# check 2: all rows have premise and hypothesis
for split in ds:
    empty = [i for i, x in enumerate(ds[split]) if not x["premise"] or not x["hypothesis"]]
    assert len(empty) == 0, f"{split} has {len(empty)} empty rows!"
    print(f"{split}: no empty text OK")

# check 3: class weights loaded correctly
with open("data/stats/class_weights.json") as f:
    w = json.load(f)
print(f"\nClass weights: {w}")
assert len(w) == 3, "Should have 3 class weights"

print("\nAll checks passed. Data is ready for Person 1.")