# ============================================================
#  🎓 Student Score Predictor — Linear Regression Project
#  Beginner-friendly Machine Learning with Python
# ============================================================
#
#  WHAT THIS PROJECT DOES:
#  We want to predict a student's exam score based on
#  how many hours they studied. This is a classic example
#  of "supervised learning" — we teach the model using
#  known data (hours → score), then let it predict new scores.
#
#  LIBRARIES USED:
#  - numpy    → number crunching & arrays
#  - pandas   → organizing data in tables
#  - matplotlib → plotting graphs
#  - scikit-learn → machine learning tools
# ============================================================

# ----- STEP 1: Import the tools we need -----
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score


# ----- STEP 2: Create our dataset manually -----
# Think of this as a table of student records.
# Each row is one student: (hours studied, exam score)
# In a real project, you'd load this from a CSV file.

data = {
    "Hours_Studied": [1, 2, 2.5, 3, 4, 4.5, 5, 5.5, 6, 7, 7.5, 8, 9, 9.5, 10],
    "Exam_Score":    [35, 45, 48, 52, 60, 63, 68, 72, 75, 80, 84, 87, 91, 94, 97]
}

# Load into a pandas DataFrame — like a smart spreadsheet in Python
df = pd.DataFrame(data)

print("=" * 50)
print("📊 Our Student Dataset")
print("=" * 50)
print(df.to_string(index=False))
print(f"\nTotal students in dataset: {len(df)}")


# ----- STEP 3: Prepare X (input) and y (output) -----
# X = the "feature" we use to make predictions (hours studied)
# y = the "label" we want to predict (exam score)
#
# reshape(-1, 1) turns a flat list [1,2,3] into a column [[1],[2],[3]]
# because scikit-learn expects 2D input for X.

X = df[["Hours_Studied"]].values   # shape: (15, 1)
y = df["Exam_Score"].values        # shape: (15,)


# ----- STEP 4: Split data into Training and Testing sets -----
# We don't use ALL data to train the model.
# We keep 20% hidden (test set) to evaluate how well the model learned.
# test_size=0.2 → 20% for testing, 80% for training
# random_state=42 → ensures we get the same split every time (reproducibility)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\n✅ Training samples : {len(X_train)}")
print(f"✅ Testing  samples : {len(X_test)}")


# ----- STEP 5: Create and Train the Model -----
# LinearRegression finds the best straight line through our data points.
# "Training" = the model learns the relationship between hours and scores.

model = LinearRegression()
model.fit(X_train, y_train)  # ← This is where the learning happens!

# The model found a line: Score = (slope × Hours) + intercept
print("\n" + "=" * 50)
print("📈 What the Model Learned")
print("=" * 50)
print(f"  Slope (m)     : {model.coef_[0]:.2f}")
print(f"  Intercept (b) : {model.intercept_:.2f}")
print(f"\n  Formula → Score = {model.coef_[0]:.2f} × Hours + {model.intercept_:.2f}")
print(f"\n  Meaning: Each extra hour of study adds ~{model.coef_[0]:.1f} points!")


# ----- STEP 6: Evaluate the Model -----
# Let's test how accurate our model is on the hidden test data.

y_pred_test = model.predict(X_test)

mse = mean_squared_error(y_test, y_pred_test)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred_test)

print("\n" + "=" * 50)
print("🧪 Model Performance on Test Data")
print("=" * 50)
print(f"  RMSE (Root Mean Squared Error) : {rmse:.2f}")
print(f"  R² Score (Accuracy)            : {r2:.4f}")
print(f"\n  💡 R² of {r2:.2f} means the model explains")
print(f"     {r2*100:.1f}% of the variation in scores — excellent!")


# ----- STEP 7: Plot the Data and Regression Line -----
# A picture is worth a thousand numbers!
# We'll plot:
#   - Blue dots  = actual data points
#   - Red line   = what the model predicts

# Generate a smooth line for plotting (from 0 to 11 hours)
X_line = np.linspace(0, 11, 300).reshape(-1, 1)
y_line = model.predict(X_line)

plt.figure(figsize=(10, 6))
plt.style.use("seaborn-v0_8-whitegrid")

# Scatter plot of actual data
plt.scatter(X, y, color="#2196F3", s=80, zorder=5, label="Actual Data Points")

# Highlight test points differently
plt.scatter(X_test, y_test, color="#FF9800", s=100, zorder=6,
            edgecolors="black", linewidths=0.8, label="Test Data Points")

# Regression line
plt.plot(X_line, y_line, color="#E53935", linewidth=2.5,
         label=f"Regression Line (y = {model.coef_[0]:.2f}x + {model.intercept_:.2f})")

# Labels and formatting
plt.xlabel("Hours Studied", fontsize=13)
plt.ylabel("Exam Score", fontsize=13)
plt.title("🎓 Student Score Predictor — Linear Regression", fontsize=15, fontweight="bold")
plt.legend(fontsize=11)
plt.xlim(0, 11)
plt.ylim(20, 105)

# Add annotation for R² score
plt.annotate(f"R² = {r2:.4f}", xy=(1, 95), fontsize=12,
             color="#388E3C", fontweight="bold")

plt.tight_layout()
plt.savefig("/mnt/user-data/outputs/score_predictor_plot.png", dpi=150)
plt.show()
print("\n📊 Plot saved as 'score_predictor_plot.png'")


# ----- STEP 8: Predict score for a new student -----
# This is the fun part — use the trained model on new, unseen input!

print("\n" + "=" * 50)
print("🔮 Make a Prediction")
print("=" * 50)

while True:
    try:
        user_hours = float(input("\nEnter study hours to predict score (e.g. 6.5): "))
        if user_hours < 0:
            print("⚠️  Hours can't be negative. Try again.")
            continue
        if user_hours > 24:
            print("⚠️  Nobody studies more than 24 hours a day! Try again.")
            continue
        break
    except ValueError:
        print("⚠️  Please enter a valid number (e.g. 5 or 7.5).")

# Predict using the model
predicted_score = model.predict([[user_hours]])[0]

# Cap score between 0 and 100 (scores can't exceed 100%)
predicted_score = max(0, min(100, predicted_score))

print(f"\n  📚 Hours studied    : {user_hours}")
print(f"  🎯 Predicted score  : {predicted_score:.1f} / 100")

# Give a friendly grade message
if predicted_score >= 90:
    grade = "A+ 🏆 Outstanding!"
elif predicted_score >= 75:
    grade = "A  🌟 Great job!"
elif predicted_score >= 60:
    grade = "B  👍 Good work!"
elif predicted_score >= 45:
    grade = "C  📖 Keep studying!"
else:
    grade = "D  💪 More effort needed!"

print(f"  📝 Grade            : {grade}")
print("\n" + "=" * 50)
print("✅ Project complete! Happy learning 🎓")
print("=" * 50)
