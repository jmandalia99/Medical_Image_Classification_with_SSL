import json
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

# ----------------------------
# 1) Load your merged results
# ----------------------------
import os
import json

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
JSON_PATH = os.path.join(SCRIPT_DIR, "all_results_merged.json")

with open(JSON_PATH, "r") as f:
    results = json.load(f)

print("Loaded:", JSON_PATH)

# Change these to what you want:
METHOD = "imagenet"        # "scratch", "imagenet", "mae", "moco"
LABEL_FRAC = 1.0           # 0.25, 0.5, 1.0

# Class names (edit if your mapping is different)
class_names = ["A", "B", "C", "D"]   # or ["0","1","2","3"]
labels_list = [0, 1, 2, 3]

# -------------------------------------------
# 2) Aggregate labels/preds over all 5 folds
# -------------------------------------------
y_true_all = []
y_pred_all = []

subset = [d for d in results if d["pretraining"] == METHOD and d["label_fraction"] == LABEL_FRAC]

print(f"Found {len(subset)} folds for method={METHOD}, label_fraction={LABEL_FRAC}")

for d in subset:
    y_true_all.append(np.array(d["labels"]))
    y_pred_all.append(np.array(d["predictions"]))

y_true_all = np.concatenate(y_true_all)
y_pred_all = np.concatenate(y_pred_all)

# ----------------------------
# 3) Confusion matrix
# ----------------------------
cm = confusion_matrix(y_true_all, y_pred_all, labels=labels_list)

# Normalized confusion matrix (row-normalized)
cm_norm = cm / (cm.sum(axis=1, keepdims=True) + 1e-12)

# ----------------------------
# 4) Per-class recall
# recall_i = TP_i / (TP_i + FN_i)
# ----------------------------
per_class_recall = np.diag(cm) / (cm.sum(axis=1) + 1e-12)

print("\nPer-class recall:")
for cname, r in zip(class_names, per_class_recall):
    print(f"  Class {cname}: {r:.3f}")

# ----------------------------
# 5) Plot confusion matrix
# ----------------------------
plt.figure(figsize=(7, 6))
plt.imshow(cm_norm, interpolation="nearest")
plt.title(f"Confusion Matrix (Normalized) - {METHOD.upper()} - {int(LABEL_FRAC*100)}% labels")
plt.colorbar()

tick_marks = np.arange(len(class_names))
plt.xticks(tick_marks, class_names)
plt.yticks(tick_marks, class_names)

# Annotate cells
for i in range(cm_norm.shape[0]):
    for j in range(cm_norm.shape[1]):
        plt.text(j, i, f"{cm_norm[i, j]:.2f}", ha="center", va="center")

plt.ylabel("True Class")
plt.xlabel("Predicted Class")
plt.tight_layout()
plt.show()
