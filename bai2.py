import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

data = load_breast_cancer()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.2, random_state=42, stratify=data.target
)

rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

# Trích xuất và sắp xếp độ quan trọng của từng đặc trưng
importances = pd.Series(rf_model.feature_importances_, index=data.feature_names)
top_features = importances.sort_values(ascending=False)

print("Top 5 đặc trưng quan trọng nhất:")
print(top_features.head(5))