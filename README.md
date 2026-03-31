# Hallucination Detector

NLI-based hallucination detection API using DeBERTa-v3.

## Team
- Person 1: Model training
- Person 2: Data pipeline
- Person 3: API
- Person 4: Evaluation

## Data Pipeline (Person 2)
```bash
pip install datasets transformers torch
python3 data_pipeline.py
python3 verify_data.py
```

## Dataset Stats
- Train: 1,475,587 rows
- Validation: 85,911 rows  
- Test: 22,856 rows
- Sources: SNLI, MultiNLI, FEVER, VitaminC, ANLI
