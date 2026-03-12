import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.metrics import roc_auc_score

from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import RidgeClassifier
from sklearn.naive_bayes import GaussianNB

from imblearn.over_sampling import SMOTE


# ===============================
# 1 Load Dataset
# ===============================
data = pd.read_csv("data/online_shoppers_intention.csv")


# ===============================
# 2 Target and Features
# ===============================
y = data["Revenue"]
X = data.drop("Revenue", axis=1)


# ===============================
# 3 Feature Engineering
# Returning Visitor Indicator
# ===============================
X["ReturningVisitor"] = X["VisitorType"].apply(
    lambda x: 1 if x == "Returning_Visitor" else 0
)

X = X.drop("VisitorType", axis=1)


# ===============================
# 4 One Hot Encoding
# ===============================
X = pd.get_dummies(X, columns=["Month"], drop_first=True)


# ===============================
# 5 Train Test Split
# ===============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# ===============================
# 6 Handle Class Imbalance
# ===============================
smote = SMOTE(random_state=42)

X_train, y_train = smote.fit_resample(X_train, y_train)


# ===============================
# 7 Feature Selection
# ===============================
selector = SelectKBest(score_func=chi2, k=10)

X_train = selector.fit_transform(X_train, y_train)
X_test = selector.transform(X_test)


# ===============================
# 8 Model Comparison
# ===============================
models = {
    "SVM": SVC(probability=True),
    "Random Forest": RandomForestClassifier(),
    "Decision Tree": DecisionTreeClassifier(),
    "KNN": KNeighborsClassifier(),
    "Ridge Classifier": RidgeClassifier(),
    "Naive Bayes": GaussianNB()
}

print("\nModel Performance (10-Fold Cross Validation ROC-AUC)\n")

for name, model in models.items():

    scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=10,
        scoring="roc_auc"
    )

    print(f"{name}: {scores.mean():.4f}")


# ===============================
# 9 Hyperparameter Tuning
# Random Forest
# ===============================
rf = RandomForestClassifier(random_state=42)

param_grid = {
    "n_estimators": [100, 200, 300],
    "max_depth": [None, 10, 20],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [1, 2]
}

grid_search = GridSearchCV(
    estimator=rf,
    param_grid=param_grid,
    cv=5,
    scoring="roc_auc",
    n_jobs=-1
)

grid_search.fit(X_train, y_train)

print("\nBest Parameters:", grid_search.best_params_)
print("Best ROC-AUC:", grid_search.best_score_)


# ===============================
# 10 Final Model
# ===============================
best_model = grid_search.best_estimator_

best_model.fit(X_train, y_train)


# ===============================
# 11 Test Evaluation
# ===============================
y_pred_prob = best_model.predict_proba(X_test)[:, 1]

test_auc = roc_auc_score(y_test, y_pred_prob)

print("\nTest ROC-AUC:", test_auc)


# ===============================
# 12 Save Model and Preprocessing
# ===============================
joblib.dump(best_model, "models/random_forest_model.pkl")
joblib.dump(selector, "models/selector.pkl")
joblib.dump(X.columns.tolist(), "models/features.pkl")

print("\nModel and preprocessing objects saved successfully!")