# 📌 Decision Tree Classifier on Bank Marketing Dataset

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, roc_auc_score
)
import joblib

# 1. Load dataset

df = pd.read_csv("bank.csv", sep=';')
print("Dataset Shape:", df.shape)
print(df.head())

# 2. Preprocessing

df['y'] = df['y'].map({'yes': 1, 'no': 0})

# One-hot encode categorical variables
X = pd.get_dummies(df.drop('y', axis=1), drop_first=True)
y = df['y']

# Train-test split (stratify keeps class balance)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# 3. Hyperparameter tuning with GridSearchCV

params = {
    "criterion": ["gini", "entropy"],
    "max_depth": [3, 5, 7, 9, None],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4]
}

grid = GridSearchCV(
    DecisionTreeClassifier(random_state=42, class_weight="balanced"),
    param_grid=params,
    scoring="f1",
    cv=5,
    n_jobs=-1,
    verbose=1
)

grid.fit(X_train, y_train)
best_clf = grid.best_estimator_

print("✅ Best Parameters:", grid.best_params_)

# 4. Model Evaluation

y_pred = best_clf.predict(X_test)
y_pred_proba = best_clf.predict_proba(X_test)[:, 1]

print("\n📊 Model Performance")
print("Accuracy:", round(accuracy_score(y_test, y_pred)*100, 2), "%")
print("ROC AUC Score:", roc_auc_score(y_test, y_pred_proba))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["No", "Yes"], yticklabels=["No", "Yes"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()


# 5. Visualize Decision Tree (limited depth for clarity)

plt.figure(figsize=(20,10))
plot_tree(best_clf, feature_names=X.columns, class_names=["No", "Yes"], filled=True, fontsize=6, max_depth=3)
plt.show()

# 6. Save Model

joblib.dump(best_clf, "decision_tree_bank_model.joblib")
print("\n💾 Model saved as decision_tree_bank_model.joblib")