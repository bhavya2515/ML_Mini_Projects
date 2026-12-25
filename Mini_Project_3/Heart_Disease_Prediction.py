# MINI PROJECT
# HEART DISEASE PREDICTION USING GAUSSIAN NAIVE BAYES
# SUPERVISED LEARNING - CLASSIFICATION

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# 1. Load the dataset
df = pd.read_csv("heart_disease.csv")

# 2. Understand the dataset
print("\nFirst Five Records:")
print(df.head())

print("\nDataset Shape:", df.shape)

print("\nDataset Information:")
df.info()

print("\nMissing Values:")
print(df.isnull().sum())

print("\nStatistical Summary:")
print(df.describe())

# 3. Data preprocessing

# Remove rows with missing target values
df = df.dropna(subset=["target"])

# Separate input and output
X = df.drop(columns=["target"])
y = df["target"]

# Check whether the target is binary
if not set(y.unique()).issubset({0, 1}):
    raise ValueError(
        "Target column must contain binary values: 0 and 1"
    )

print("\nTarget Distribution:")
print(y.value_counts())

# 4. Data visualization

plt.figure(figsize=(6, 5))

y.value_counts().sort_index().plot(
    kind="bar",
    color=["skyblue", "salmon"],
    edgecolor="black"
)

plt.title("Heart Disease Distribution")
plt.xlabel("Heart Disease (0 = No, 1 = Yes)")
plt.ylabel("Number of Patients")
plt.xticks(rotation=0)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()

# 5. Split the dataset

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Data Size:", X_train.shape)
print("Testing Data Size:", X_test.shape)

# 6. Build the model

# Fill missing input values using the median
# Then train the Gaussian Naive Bayes model

model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("classifier", GaussianNB())
])

# 7. Train the model
model.fit(X_train, y_train)

# 8. Predict the test data
y_pred = model.predict(X_test)

# 9. Evaluate the model

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(
    y_test, y_pred, zero_division=0
)
recall = recall_score(
    y_test, y_pred, zero_division=0
)
f1 = f1_score(
    y_test, y_pred, zero_division=0
)

print("\nMODEL EVALUATION")
print("---------------------------")
print(f"Accuracy  : {accuracy * 100:.2f}%")
print(f"Precision : {precision * 100:.2f}%")
print(f"Recall    : {recall * 100:.2f}%")
print(f"F1-Score  : {f1 * 100:.2f}%")

# 10. Classification report

print("\nClassification Report:")
print(classification_report(
    y_test, y_pred, zero_division=0
))

# 11. Confusion matrix

cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["No Heart Disease", "Heart Disease"]
)

display.plot(
    cmap="Blues",
    values_format="d"
)

plt.title("Confusion Matrix - Gaussian Naive Bayes")
plt.tight_layout()
plt.show()

# 12. Compare actual and predicted values

results = pd.DataFrame({
    "Actual": y_test,
    "Predicted": y_pred
})

print("\nActual vs Predicted Results:")
print(results.head(10))

# 13. Predict heart disease for new patient data
# Uses one existing test record as a demonstration

new_patient = X_test.iloc[[0]]

prediction = model.predict(new_patient)[0]

probability = model.predict_proba(new_patient)[0]

print("\nPATIENT PREDICTION")
print("---------------------------")

if prediction == 1:
    print("Prediction: Heart Disease Present")
else:
    print("Prediction: Heart Disease Not Present")

print(
    f"Probability of Heart Disease: "
    f"{probability[1] * 100:.2f}%"
)

print(
    f"Probability of No Heart Disease: "
    f"{probability[0] * 100:.2f}%"
)