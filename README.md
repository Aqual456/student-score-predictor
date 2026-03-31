# 🎓 Student Score Predictor — Linear Regression

A beginner-friendly Machine Learning project that predicts a student's exam score based on hours studied, built using Python and scikit-learn.

---

## 📌 What This Project Does

Given a dataset of students (hours studied vs exam score), this project:
- Trains a **Linear Regression** model using scikit-learn
- Evaluates accuracy with **R² score** and **RMSE**
- Plots the **data points and regression line** with matplotlib
- Lets you **input study hours** and get a predicted score + grade

---

## 🛠️ Tech Stack

| Library | Purpose |
|---|---|
| `numpy` | Numerical computations |
| `pandas` | Data handling (DataFrame) |
| `matplotlib` | Plotting graphs |
| `scikit-learn` | ML model (LinearRegression) |

---

## 📊 Model Results

| Metric | Value |
|---|---|
| R² Score | 0.9818 |
| RMSE | 3.11 points |
| Formula learned | `Score = 6.50 × Hours + 33.64` |

> Each extra hour of study adds approximately **6.5 points** to the score!

---

## 🚀 How to Run

**1. Clone the repo**
```bash
git clone https://github.com/Aqual456/student-score-predictor.git
cd student-score-predictor
```

**2. Install dependencies**
```bash
pip install numpy pandas matplotlib scikit-learn
```

**3. Run the script**
```bash
python student_score_predictor.py
```

**4. Enter study hours when prompted**
```
Enter study hours to predict score (e.g. 6.5): 7
  📚 Hours studied    : 7.0
  🎯 Predicted score  : 79.1 / 100
  📝 Grade            : A  🌟 Great job!
```

---

## 📈 Output Plot

The script saves a regression plot as `score_predictor_plot.png`:

- 🔵 Blue dots = actual data points  
- 🔴 Red line = regression line predicted by the model  
- 🟠 Orange dots = test data points (hidden during training)

---

## 📁 Project Structure

```
student-score-predictor/
├── student_score_predictor.py   # Main Python script
├── score_predictor_plot.png     # Generated regression plot
└── README.md                    # This file
```

---

## 🧠 Concepts Covered

- Supervised Learning
- Linear Regression
- Train/Test Split
- Model Evaluation (R², RMSE)
- Data Visualization

---

## 👤 Author

**Sujal Yadavi** — [@Aqual456](https://github.com/Aqual456)
