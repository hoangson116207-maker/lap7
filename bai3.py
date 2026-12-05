from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, train_test_split

data = load_breast_cancer()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.2, random_state=42, stratify=data.target
)

for n in [10, 50, 100, 200]:
    rf = RandomForestClassifier(n_estimators=n, max_depth=6, random_state=42)
    scores = cross_val_score(rf, X_train, y_train, cv=5, scoring="accuracy")
    print(f"n_estimators = {n:3d} -> Mean CV Accuracy: {scores.mean():.4f} (+/- {scores.std():.4f})")