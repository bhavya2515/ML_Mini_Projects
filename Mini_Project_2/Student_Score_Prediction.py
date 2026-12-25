# STUDENT SCORE PREDICTION PROJECT
# SUPERVISED LEARNING - LINEAR REGRESSION

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# 1. Load the dataset
data = pd.read_csv("Student_Performance.csv")

print("Original Dataset:")
print(data.head())

# 2. Data Cleaning
# Convert columns to numerical values
# Invalid values like 'c' become NaN

data["study_hours"] = pd.to_numeric(
    data["study_hours"], errors="coerce"
)

data["final_grade"] = pd.to_numeric(
    data["final_grade"], errors="coerce"
)

# Display invalid or missing values
print("\nMissing or Invalid Values:")
print(data.isnull().sum())

# Remove invalid and missing values
data = data.dropna(
    subset=["study_hours", "final_grade"]
)

print("\nCleaned Dataset:")
print(data.head())

# 3. Input and Output
X = data[["study_hours"]]
y = data["final_grade"]

# 4. Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# 5. Train the model
model = LinearRegression()
model.fit(X_train, y_train)

# 6. Predict the scores
predicted_scores = model.predict(X_test)

# 7. Evaluate the model
mae = mean_absolute_error(y_test, predicted_scores)
mse = mean_squared_error(y_test, predicted_scores)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, predicted_scores)

# 8. Display evaluation results
print("\nMODEL EVALUATION RESULTS")
print("-------------------------")
print("Mean Absolute Error (MAE):", round(mae, 2))
print("Mean Squared Error (MSE):", round(mse, 2))
print("Root Mean Squared Error (RMSE):", round(rmse, 2))
print("R² Score:", round(r2, 4))

# 9. Histogram
plt.figure(figsize=(10, 6))

plt.hist(
    data["final_grade"],
    bins=30,
    color="skyblue",
    edgecolor="black"
)

plt.title("Distribution of Final Exam Scores")
plt.xlabel("Final Exam Score")
plt.ylabel("Number of Students")
plt.grid(True)
plt.show()

# 10. Scatter Plot and Regression Line
sorted_X = X.sort_values(by="study_hours")

plt.figure(figsize=(10, 6))

plt.scatter(
    X,
    y,
    color="blue",
    label="Actual Scores"
)

plt.plot(
    sorted_X,
    model.predict(sorted_X),
    color="red",
    linewidth=2,
    label="Regression Line"
)

plt.title("Model Prediction vs Actual Scores")
plt.xlabel("Study Hours")
plt.ylabel("Final Grade")
plt.legend()
plt.grid(True)
plt.show()

# 11. Predict score for new study hours
new_hours = 9

new_data = pd.DataFrame({
    "study_hours": [new_hours]
})

predicted_new_score = model.predict(new_data)[0]

print("\nNEW STUDENT SCORE PREDICTION")
print("----------------------------")

print(
    f"Predicted Final Score for {new_hours} hours "
    f"is {predicted_new_score:.2f}"
)