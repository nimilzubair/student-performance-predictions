# Student Performance Prediction

## 1. Project Overview

This project uses machine learning classification techniques to predict whether a student is likely to achieve high academic performance based on demographic, social, and school-related attributes.

The project compares two classification algorithms:

- Logistic Regression
- Decision Tree

The models are evaluated using multiple performance metrics, followed by hyperparameter tuning to improve their predictive performance.

## 2. Dataset

The project uses the **Student Performance Dataset (Portuguese language course)** from the UCI Machine Learning Repository.

- **Dataset:** `student-por.csv`
- **Number of records:** 649
- **Number of original features:** 33
- **Target variable:** `high`

The target variable was created using the final grade (`G3`):

- `1` — High performance (`G3 >= 15`)
- `0` — Not high performance (`G3 < 15`)

The dataset contains 131 high-performing students (approximately 20.2%) and 518 other students (approximately 79.8%).

**Dataset source:**  
Cortez, P. (2008). *Student Performance*. UCI Machine Learning Repository.  
https://doi.org/10.24432/C5TG7T

## 3. Methodology

### 3.1 Data Preparation

The following preparation steps were performed:

- Created a binary target variable based on the final grade.
- Excluded `G1`, `G2`, and `G3` from the input features to prevent target leakage.
- Separated the target variable from the predictor features.
- Applied ordinal encoding to ordinal categorical features.
- Applied one-hot encoding to binary and nominal categorical features.
- Applied standard scaling to numerical features for Logistic Regression.
- Kept numerical features unscaled for the Decision Tree model.

Preprocessing was implemented using Scikit-learn pipelines.

### 3.2 Models

**Logistic Regression**

A classification algorithm that estimates the probability of a student belonging to the high-performance class.

**Decision Tree**

A tree-based classification algorithm that makes predictions through a sequence of feature-based decisions.

Both models used balanced class weights to account for the imbalance in the target variable.

### 3.3 Model Evaluation

The models were evaluated using stratified 5-fold cross-validation.

The following evaluation metrics were used:

| Metric | Purpose |
|---|---|
| Accuracy | Overall proportion of correct predictions |
| Precision | Proportion of predicted high performers who actually belong to that class |
| Recall | Proportion of actual high performers correctly identified |
| F1-score | Harmonic mean of precision and recall |
| ROC-AUC | Ability to distinguish between the two classes |
| PR-AUC (Average Precision) | Performance in identifying the positive class, considering precision and recall |

### 3.4 Hyperparameter Tuning

GridSearchCV was used to identify better hyperparameter configurations.

- Logistic Regression: tuned the regularization parameter `C`.
- Decision Tree: tuned `max_depth`, `min_samples_split`, `min_samples_leaf`, and `criterion`.

Average Precision was used as the optimization metric because the dataset has an imbalanced target variable.

**Best Logistic Regression parameters:**

```python
{'clf__C': 0.1}
```

**Best Decision Tree parameters:**

```python
{
    'clf__criterion': 'entropy',
    'clf__max_depth': None,
    'clf__min_samples_leaf': 15,
    'clf__min_samples_split': 2
}
```

## 4. Results

### 4.1 Baseline Model Comparison

The following are the mean results from the initial 5-fold cross-validation:

| Metric | Logistic Regression | Decision Tree |
|---|---:|---:|
| Accuracy | 0.656 | 0.542 |
| Precision | 0.327 | 0.286 |
| Recall | 0.649 | 0.831 |
| F1-score | 0.432 | 0.425 |
| ROC-AUC | 0.733 | 0.651 |
| PR-AUC (AP) | 0.394 | 0.283 |

Logistic Regression performed better in accuracy, precision, F1-score, ROC-AUC, and PR-AUC. Decision Tree achieved higher recall, identifying more high-performing students but also producing more false positives.

### 4.2 Hyperparameter Tuning Results

GridSearchCV produced the following best cross-validation Average Precision scores:

| Model | Best PR-AUC (AP) |
|---|---:|
| Logistic Regression | 0.408 |
| Decision Tree | 0.325 |

### 4.3 Tuned Model Evaluation

The tuned models were evaluated using the same stratified 5-fold cross-validation setup.

The ROC and Precision-Recall visualizations showed:

| Metric | Logistic Regression | Decision Tree |
|---|---:|---:|
| ROC-AUC | 0.729 | 0.681 |
| PR-AUC (AP) | 0.369 | 0.312 |

The tuned Logistic Regression model performed better on both ROC-AUC and Average Precision.

### 4.4 Tuned Model Confusion Matrices

**Logistic Regression**

| | Predicted Not High | Predicted High |
|---|---:|---:|
| Actual Not High | 350 | 168 |
| Actual High | 45 | 86 |

**Decision Tree**

| | Predicted Not High | Predicted High |
|---|---:|---:|
| Actual Not High | 337 | 181 |
| Actual High | 50 | 81 |

Logistic Regression correctly identified more high-performing students while producing fewer false positives than the tuned Decision Tree.

## 5. Feature Analysis

Feature importance and model coefficients were examined to understand which student attributes influenced the models' predictions.

Some important features identified included:

- Previous failures
- Study time
- Whether the student wants to pursue higher education
- Whether the student receives school support
- Parents' education and occupation

For the Decision Tree, feature importance represents each feature's contribution to the model's splits.

For Logistic Regression, positive coefficients indicate an increase in the predicted log-odds of high performance, while negative coefficients indicate a decrease, holding other features constant.

These relationships do not establish causation.

## 6. Statistical Comparison

A corrected paired t-test using the Nadeau-Bengio approach was performed to compare the baseline models' PR-AUC scores.

- Mean difference (Logistic Regression − Decision Tree): 0.1118
- t-statistic: 1.4617
- p-value: 0.2176
- 95% confidence interval: (-0.1005, 0.3241)

The difference was not statistically significant at the 0.05 significance level. Therefore, the results do not provide sufficient statistical evidence that one baseline model is superior to the other.

## 7. Conclusion

Logistic Regression showed better overall performance than Decision Tree across most evaluation metrics, particularly ROC-AUC and PR-AUC.

Decision Tree achieved higher recall in the baseline evaluation, making it more effective at identifying high-performing students at the cost of more false positives.

Based on the observed tuned-model results, Logistic Regression is the stronger overall candidate. However, the statistical comparison of the baseline models did not establish a significant performance difference.

## 8. Tools and Technologies

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

## 9. Project Structure

```text
student-performance-predictions/
│
├── data/
│   └── student-por.csv
│
├── notebooks/
│   └── ds-project-eda-lr-dt.ipynb
│
├── README.md
├── requirements.txt
└── .gitignore
```

## 10. How to Run the Project

1. Clone the repository:

```bash
git clone https://github.com/nimilzubair/student-performance-predictions.git
```

2. Navigate to the project directory:

```bash
cd student-performance-predictions
```

3. Install the required libraries:

```bash
pip install -r requirements.txt
```

4. Open the Jupyter Notebook:

```bash
jupyter notebook
```

5. Open the notebook inside the `notebooks` folder and run the cells.

## 11. References

1. Cortez, P. (2008). *Student Performance*. UCI Machine Learning Repository. https://doi.org/10.24432/C5TG7T
2. Scikit-learn Documentation: https://scikit-learn.org/stable/
3. Pandas Documentation: https://pandas.pydata.org/docs/
4. Matplotlib Documentation: https://matplotlib.org/stable/
5. Seaborn Documentation: https://seaborn.pydata.org/
