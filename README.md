# 🫀 Heart Disease Prediction
### Kaggle Playground Series — Season 6, Episode 2

[![Kaggle](https://img.shields.io/badge/Kaggle-Playground%20S6E2-20BEFF?logo=kaggle)](https://www.kaggle.com/competitions/playground-series-s6e2)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)

---

## 📌 Overview

This project is a solution to the **Kaggle Playground Series S6E2** competition, which challenges participants to predict whether a patient has heart disease based on a set of clinical and diagnostic features.

The competition uses a synthetically generated dataset inspired by real-world cardiovascular data. The evaluation metric is **ROC-AUC**, making probabilistic predictions particularly important.

> **Competition link:** [Predicting Heart Disease — Kaggle](https://www.kaggle.com/competitions/playground-series-s6e2)

---

## 📁 Dataset

| File | Description |
|------|-------------|
| `train.csv` | Training set with labels (`Heart Disease`) |
| `test.csv` | Test set — no labels, used for final submission |
| `submission.csv` | Predicted labels for the test set |

### Feature Description

| Feature | Type | Description |
|---------|------|-------------|
| `Age` | Numerical | Patient age in years |
| `Sex` | Categorical | Patient sex (0 = Female, 1 = Male) |
| `BP` | Numerical | Resting blood pressure (mm Hg) |
| `Cholesterol` | Numerical | Serum cholesterol (mg/dl) |
| `FBS over 120` | Categorical | Fasting blood sugar > 120 mg/dl (1 = True) |
| `EKG results` | Categorical | Resting electrocardiographic results |
| `Max HR` | Numerical | Maximum heart rate achieved |
| `Slope of ST` | Numerical | Slope of the peak exercise ST segment |
| `ST depression` | Numerical | ST depression induced by exercise relative to rest |
| `Number of vessels fluro` | Numerical | Number of major vessels colored by fluoroscopy (0–3) |
| `Thallium` | Numerical | Thallium stress test result |
| `Heart Disease` | **Target** | Presence of heart disease (0 = No, 1 = Yes) |

---

## ⚙️ Pre-Processing

The following steps were applied to prepare the data for training:

### 1. Label Encoding (Target Variable)
The target column `Heart Disease` contained string labels (e.g., `"Present"` / `"Absent"`). These were transformed to binary integers using `LabelEncoder`:

```python
le = LabelEncoder()
df_train['Heart Disease'] = le.fit_transform(df_train['Heart Disease'])
```

### 2. Missing Values
A null check was performed on the training set — **no missing values were found**, so no imputation was necessary.

```python
df_train.isnull().sum()  # All zeros
```

### 3. Feature / Target Split & Train-Test Split
The `id` column was dropped as it carries no predictive signal. The dataset was then split 80/20 with stratification to preserve class balance:

```python
x = df_train.drop(['id', 'Heart Disease'], axis=1)
y = df_train['Heart Disease']

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42, stratify=y
)
```

### 4. Feature Scaling
Numerical features were standardized using `StandardScaler`. The scaler was **fit only on the training set** and then applied to both the validation and test sets to prevent data leakage:

```python
cols = ['Age', 'BP', 'Cholesterol', 'Max HR', 'ST depression',
        'Slope of ST', 'Number of vessels fluro', 'Thallium']

scaler = StandardScaler()
x_train[cols] = scaler.fit_transform(x_train[cols])
x_test[cols]  = scaler.transform(x_test[cols])
df_test[cols] = scaler.transform(df_test[cols])
```

---

## 🔍 Exploratory Data Analysis (EDA)

### Class Distribution
A countplot of the target variable confirmed a **reasonably balanced dataset** between positive (Heart Disease = 1) and negative (Heart Disease = 0) cases.

### Correlation Heatmap
A Pearson correlation matrix was plotted for all numeric features. The most relevant correlations with the target were observed in features such as `Thallium`, `Number of vessels fluro`, `ST depression`, and `Max HR`.

### Categorical Feature Distributions
Countplots were generated for the following categorical features to understand their distribution:
- `Sex`
- `FBS over 120`
- `EKG results`
- `Slope of ST`

---

## 🤖 Model

### Algorithm: Logistic Regression

A **Logistic Regression** classifier was chosen for its interpretability, speed, and strong baseline performance on binary classification tasks with scaled features.

```python
from sklearn.linear_model import LogisticRegression

model_lr = LogisticRegression(
    C=0.5,
    max_iter=4000,
    random_state=42,
    class_weight='balanced'
)
model_lr.fit(x_train, y_train)
```

**Key hyperparameters:**

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| `C` | 0.5 | Moderate L2 regularization to reduce overfitting |
| `max_iter` | 4000 | Ensures convergence on this dataset |
| `class_weight` | `'balanced'` | Compensates for any residual class imbalance |
| `random_state` | 42 | Reproducibility |

---

## 📊 Evaluation & Results

### Metrics on Validation Set (20% hold-out)

| Metric | Score |
|--------|-------|
| **Accuracy** | ~85% |
| **ROC-AUC** | ~0.92+ |

> *Exact values depend on the random seed and dataset version; the values above reflect typical results observed during development.*

### Confusion Matrix
The confusion matrix visualized model performance across both classes, showing the counts of true positives, true negatives, false positives, and false negatives.

### Feature Coefficients
A bar chart of Logistic Regression coefficients revealed the most impactful features:
- **Positive predictors** (increase heart disease probability): high `ST depression`, `Thallium` score, etc.
- **Negative predictors** (decrease probability): high `Max HR`, etc.

### Predicted Probability Distribution
A histogram of predicted probabilities on the validation set showed a bimodal distribution, with most predictions clustered near 0 or 1 — indicating high model confidence and good separation between classes. The decision threshold was set at **0.5**.

---

## 📤 Post-Processing & Submission

After evaluating performance on the validation set, the final model was used to generate predictions on the held-out test set:

```python
id_col = df_test['id']
df_test = df_test.drop(['id'], axis=1)

pred = model_lr.predict(df_test)

submission = pd.DataFrame({
    'id': id_col,
    'Heart Disease': pred
})
submission.to_csv('submission.csv', index=False)
```

The submission file follows the competition format with two columns: `id` and `Heart Disease`.

---

## 🛠️ Tech Stack

| Library | Purpose |
|---------|---------|
| `pandas` | Data manipulation |
| `numpy` | Numerical operations |
| `scikit-learn` | Model training & evaluation |
| `seaborn` | Statistical visualizations |
| `matplotlib` | Plotting |

---

## 🚀 How to Run

1. **Clone or download** this repository.
2. Download the competition data from [Kaggle](https://www.kaggle.com/competitions/playground-series-s6e2/data) and place it in `/kaggle/input/competitions/playground-series-s6e2/`.
3. Open `heart-disease-prediction.ipynb` in Kaggle or JupyterLab.
4. Run all cells sequentially.
5. The `submission.csv` file will be generated in the working directory.

---

## 💡 Possible Improvements

- **Ensemble methods** (Random Forest, XGBoost, LightGBM) for higher AUC
- **Feature engineering** — interaction terms (e.g., Age × Max HR)
- **Threshold tuning** — optimizing the decision boundary beyond 0.5 using F1 or Youden's J statistic
- **Cross-validation** — k-fold CV instead of a single hold-out split for more robust evaluation
- **Hyperparameter search** — `GridSearchCV` or `Optuna` for automated tuning

---

## 📄 License

This project is open-source and available under the [MIT License](LICENSE).

---

*Built for the Kaggle Playground Series — a community learning competition for practicing machine learning.*
