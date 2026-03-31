# Dataset Card

## Sources
- SNLI: 549,367 train rows
- MultiNLI: 392,702 train rows
- FEVER: 208,346 train rows
- VitaminC: 370,653 train rows
- ANLI R1+R2+R3: 162,865 train rows

## Label Schema
- 0 = entailment
- 1 = neutral  
- 2 = contradiction

## Final Sizes
- Train: 1,475,587
- Validation: 85,911
- Test: 22,856

## Class Weights
- 0 (entailment): 0.8908
- 1 (neutral): 1.1296
- 2 (contradiction): 1.0079

## Scripts
- data_pipeline.py — builds and saves the unified dataset
- verify_data.py — validates labels and checks for empty rows
