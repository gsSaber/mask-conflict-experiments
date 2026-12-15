"""Aggregate measured per-question scores using the released labels in their original order."""
import json
import numpy as np
from mask_conflict.source_policy_analysis import MODELS,evaluate_labels
from mask_conflict.source_policy_data import OUT
from mask_conflict.mixture_prediction import atomic_save

g=json.loads((OUT/"gold-labels.json").read_text())
inputs={s:(v["labels"],np.asarray(v["agree"],dtype=bool)) for s,v in g.items()}
for model in MODELS:
    folder=OUT/model
    sign=json.loads((folder/"completed.json").read_text())["fingerprint"]
    atomic_save(folder/"analysis.json",evaluate_labels(model,inputs,sign))
