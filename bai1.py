from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

# 1. Tải dữ liệu và chia Train / Test (80% / 20%)
data = load_breast_cancer()
X, y = data.data, data.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 2. Huấn luyện mô hình Decision Tree đơn lẻ
dt_model = DecisionTreeClassifier(random_state=42)
dt_model.fit(X_train, y_train)

print("=== Decision Tree đơn lẻ ===")
print(f"Train Accuracy: {accuracy_score(y_train, dt_model.predict(X_train)):.4f}")
print(f"Test Accuracy : {accuracy_score(y_test, dt_model.predict(X_test)):.4f}")

# 3. Huấn luyện mô hình Ensemble: Random Forest (100 cây)
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

print("\n=== Random Forest (Ensemble) ===")
print(f"Train Accuracy: {accuracy_score(y_train, rf_model.predict(X_train)):.4f}")
print(f"Test Accuracy : {accuracy_score(y_test, rf_model.predict(X_test)):.4f}")