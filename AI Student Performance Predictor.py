import pandas as pd
import numpy as np

np.random.seed(42)

students = 200

study_hours = np.random.uniform(1, 10, students)
attendance = np.random.uniform(50, 100, students)
quiz_score = np.random.uniform(40, 100, students)
sleep_hours = np.random.uniform(4, 9, students)
previous_grade = np.random.uniform(40, 100, students)

final_grade = (
    study_hours * 3
    + attendance * 0.25
    + quiz_score * 0.30
    + sleep_hours * 1.5
    + previous_grade * 0.20
)

noise = np.random.normal(0, 5, students)

final_grade = final_grade + noise
final_grade = np.clip(final_grade, 0, 100)

data = pd.DataFrame({
    "study_hours": study_hours.round(2),
    "attendance": attendance.round(2),
    "quiz_score": quiz_score.round(2),
    "sleep_hours": sleep_hours.round(2),
    "previous_grade": previous_grade.round(2),
    "final_grade": final_grade.round(2)
})

data.to_csv("student_data.csv", index=False)

print("Dataset created successfully!")
print(data.head())

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# =========================
# Load Dataset
# =========================

data = pd.read_csv("student_data.csv")

print("First 5 rows:")
print(data.head())

print("\nDataset Information:")
print(data.info())


# =========================
# Prepare Data
# =========================

X = data[
    [
        "study_hours",
        "attendance",
        "quiz_score",
        "sleep_hours",
        "previous_grade"
    ]
]

y = data["final_grade"]


# =========================
# Split Dataset
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# =========================
# Create Model
# =========================

model = LinearRegression()

model.fit(X_train, y_train)


# =========================
# Prediction
# =========================

predictions = model.predict(X_test)


# =========================
# Model Evaluation
# =========================

mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("\nModel Evaluation")
print("-----------------------")
print(f"MAE: {mae:.2f}")
print(f"MSE: {mse:.2f}")
print(f"R2 Score: {r2:.2f}")


# =========================
# Compare Actual vs Predicted
# =========================

comparison = pd.DataFrame({
    "Actual Grade": y_test.values,
    "Predicted Grade": predictions.round(2)
})

print("\nActual vs Predicted:")
print(comparison.head(10))


# =========================
# Feature Importance
# =========================

coefficients = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": model.coef_
})

print("\nFeature Impact:")
print(coefficients.sort_values(
    by="Coefficient",
    ascending=False
))


# =========================
# Visualization
# =========================

plt.figure(figsize=(8, 6))

plt.scatter(
    y_test,
    predictions
)

plt.xlabel("Actual Grade")
plt.ylabel("Predicted Grade")
plt.title("Actual vs Predicted Student Grades")

plt.plot(
    [0, 100],
    [0, 100]
)

plt.grid(True)

plt.show()


# =========================
# Test New Student
# =========================

print("\nEnter New Student Information")

study = float(input("Study hours per day: "))
attendance_input = float(input("Attendance percentage: "))
quiz = float(input("Quiz score: "))
sleep = float(input("Sleep hours: "))
previous = float(input("Previous grade: "))

new_student = pd.DataFrame({
    "study_hours": [study],
    "attendance": [attendance_input],
    "quiz_score": [quiz],
    "sleep_hours": [sleep],
    "previous_grade": [previous]
})

predicted_grade = model.predict(new_student)[0]

predicted_grade = max(0, min(100, predicted_grade))

print("\n==============================")
print(f"Predicted Final Grade: {predicted_grade:.2f}")
print("==============================")

if predicted_grade >= 85:
    print("Performance Level: Excellent")

elif predicted_grade >= 70:
    print("Performance Level: Good")

elif predicted_grade >= 50:
    print("Performance Level: Average")

else:
    print("Performance Level: Needs Improvement")