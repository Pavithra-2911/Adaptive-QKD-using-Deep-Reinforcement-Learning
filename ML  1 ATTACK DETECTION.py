# -*- coding: utf-8 -*-
"""
Created on Thu Feb  5 12:00:06 2026

@author: pavithra saravanan
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

np.random.seed(123)

# -----------------------------
# PARAMETERS
# -----------------------------
num_samples_per_attack = 500
total_classes = 5

# -----------------------------
# DATASET GENERATION
# -----------------------------
data = []

for attack in range(total_classes):
    for _ in range(num_samples_per_attack):

        mean_photon_number = np.random.uniform(0.1, 0.8)
        fiber_length_km = np.random.uniform(10, 100)
        fiber_loss_db = fiber_length_km * 0.2 + np.random.normal(0, 0.5)
        detector_efficiency = np.random.uniform(0.6, 0.9)
        dead_time_ns = np.random.uniform(10, 50)

        # Attack specific behavior
        if attack == 0:  # No Attack
            qber = np.random.normal(0.02, 0.005)
            visibility = np.random.normal(0.95, 0.02)
            coincidence_rate = np.random.normal(0.8, 0.05)
            timing_jitter_ps = np.random.normal(50, 5)

        elif attack == 1:  # Beam-Splitting
            qber = np.random.normal(0.05, 0.01)
            visibility = np.random.normal(0.85, 0.03)
            coincidence_rate = np.random.normal(0.6, 0.07)
            timing_jitter_ps = np.random.normal(55, 6)

        elif attack == 2:  # PNS
            qber = np.random.normal(0.04, 0.01)
            visibility = np.random.normal(0.88, 0.02)
            coincidence_rate = np.random.normal(0.55, 0.06)
            timing_jitter_ps = np.random.normal(52, 5)

        elif attack == 3:  # Intercept-Resend
            qber = np.random.normal(0.12, 0.02)
            visibility = np.random.normal(0.70, 0.05)
            coincidence_rate = np.random.normal(0.4, 0.08)
            timing_jitter_ps = np.random.normal(65, 8)

        else:  # Time-Shift
            qber = np.random.normal(0.03, 0.01)
            visibility = np.random.normal(0.90, 0.03)
            coincidence_rate = np.random.normal(0.75, 0.05)
            timing_jitter_ps = np.random.normal(90, 10)

        observed_click_rate = mean_photon_number * detector_efficiency * np.exp(-fiber_loss_db / 10)

        data.append([
            mean_photon_number, fiber_length_km, fiber_loss_db,
            detector_efficiency, dead_time_ns, observed_click_rate,
            qber, visibility, coincidence_rate, timing_jitter_ps,
            attack
        ])

columns = [
    "mean_photon_number", "fiber_length_km", "fiber_loss_db",
    "detector_efficiency", "dead_time_ns", "observed_click_rate",
    "qber", "visibility", "coincidence_rate", "timing_jitter_ps",
    "attack_label"
]

df = pd.DataFrame(data, columns=columns)

print("Dataset generated:", df.shape)

# -----------------------------
# FEATURE SELECTION
# -----------------------------
features = columns[:-1]
X = df[features].values
y = df["attack_label"].values

# -----------------------------
# NORMALIZATION
# -----------------------------
X = (X - X.mean(axis=0)) / X.std(axis=0)

# -----------------------------
# TRAIN TEST SPLIT
# -----------------------------
indices = np.random.permutation(len(X))
split = int(0.8 * len(X))

X_train, X_test = X[indices[:split]], X[indices[split:]]
y_train, y_test = y[indices[:split]], y[indices[split:]]

# -----------------------------
# KNN FUNCTION
# -----------------------------
def knn_predict(x, X_train, y_train, k=5):
    distances = np.linalg.norm(X_train - x, axis=1)
    nearest_indices = np.argsort(distances)[:k]
    nearest_labels = y_train[nearest_indices]
    return np.bincount(nearest_labels).argmax()

# -----------------------------
# PREDICTIONS
# -----------------------------
y_train_pred = np.array([knn_predict(x, X_train, y_train) for x in X_train])
y_test_pred = np.array([knn_predict(x, X_train, y_train) for x in X_test])

train_accuracy = np.mean(y_train_pred == y_train)
test_accuracy = np.mean(y_test_pred == y_test)

print("Training Accuracy:", train_accuracy)
print("Testing Accuracy:", test_accuracy)

# -----------------------------
# SAVE CLEAR TEXT REPORT
# -----------------------------
attack_names = [
    "No Attack",
    "Beam-Splitting",
    "PNS",
    "Intercept-Resend",
    "Time-Shift"
]

with open("cow_attack_detection_results.txt", "w") as f:
    f.write("COW-QKD ATTACK DETECTION REPORT\n")
    f.write("=" * 50 + "\n\n")

    f.write(f"Training Accuracy: {train_accuracy*100:.2f}%\n")
    f.write(f"Testing Accuracy: {test_accuracy*100:.2f}%\n\n")

    for i in range(5):
        total = np.sum(y_test == i)
        correct = np.sum((y_test == i) & (y_test_pred == i))
        acc = (correct / total) * 100 if total > 0 else 0

        f.write(f"Attack: {attack_names[i]}\n")
        f.write(f"  Total Test Samples: {total}\n")
        f.write(f"  Correctly Detected: {correct}\n")
        f.write(f"  Detection Accuracy: {acc:.2f}%\n\n")

print("Report saved as cow_attack_detection_results.txt")

# -----------------------------
# PLOTTING (NO SEABORN)
# -----------------------------
plt.style.use("ggplot")

plt.figure()
plt.hist(df["qber"], bins=50)
plt.title("Distribution of QBER")
plt.xlabel("QBER")
plt.ylabel("Frequency")
plt.show()

plt.figure()
plt.scatter(df["qber"], df["visibility"])
plt.title("QBER vs Visibility")
plt.xlabel("QBER")
plt.ylabel("Visibility")
plt.show()


      