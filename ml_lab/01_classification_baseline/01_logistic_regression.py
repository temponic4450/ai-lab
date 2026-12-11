# %%
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# %%
# 1. sample data load 
X, y = load_breast_cancer(return_X_y=True)

# %%
# 2. split data into train and test set
# stratify=y : 클래스 비율이 한쪽으로 치우치지 않게 train/test set을 나눔
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# %%
# 3. scaling + logistic regression model pipeline config
# make_pipeline : 여러개의 전처리 및 모델을 하나의 pipeline으로 묶어줌
# StandardScaler : 평균 0, 표준편차 1로 scaling
# LogisticRegression : 로지스틱 회귀 모델
# max_iter=1000 : 최대 반복 횟수, random_state=42 : 랜덤 시드 고정
model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=1000, random_state=42)
)

# %%
# 4. model training and prediction
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# %% 
# 5. model evaluation
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))


