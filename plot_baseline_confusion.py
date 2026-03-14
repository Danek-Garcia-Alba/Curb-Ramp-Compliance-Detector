import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# confusion matrix from your test results
cm = np.array([
    [5, 3],
    [3, 5]
])

labels = ["Bad Ramp", "Good Ramp"]

plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=labels,
            yticklabels=labels)

plt.title("Baseline Model Confusion Matrix (HOG + SVM)")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.tight_layout()
plt.savefig("baseline_confusion_matrix.png", dpi=300)
plt.show()