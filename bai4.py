from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# 1. Chuẩn bị dữ liệu
data = load_breast_cancer()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.2, random_state=42, stratify=data.target
)

# 2. Khởi tạo các mô hình Ensemble
rf = RandomForestClassifier(n_estimators=100, random_state=42)
gb = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, random_state=42)

# Voting Classifier kết hợp Logistic Regression + Random Forest + SVC
voting = VotingClassifier(
    estimators=[
        ("lr", make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))),
        ("rf", RandomForestClassifier(n_estimators=100, random_state=42)),
        ("svc", make_pipeline(StandardScaler(), SVC(probability=True, random_state=42))),
    ],
    voting="soft",
)

# 3. Huấn luyện và so sánh kết quả
models = {
    "Random Forest": rf,
    "Gradient Boosting": gb,
    "Voting Classifier": voting,
}

for name, model in models.items():
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))
    print(f"{name:18s} -> Test Accuracy: {acc:.4f}")

# 4. In báo cáo chi tiết cho mô hình tốt nhất (Voting Classifier)
y_pred = voting.predict(X_test)
print("\nBáo cáo phân loại chi tiết (Voting Classifier):")
print(classification_report(y_test, y_pred, target_names=data.target_names))