# %%
# 3.3.4 훈련 데이터와 테스트 데이터의 스케일을 같은 방법으로 조정
from sklearn.datasets import make_blobs
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
import mglearn
import matplotlib.pyplot as plt 
import koreanize_matplotlib

# 인위적인 데이터셋 생성
X, _ = make_blobs(n_samples=50, centers=5, random_state=4, cluster_std=2) # type: ignore
# 훈련 세트와 테스트 세트로 분리
X_train, X_test = train_test_split(X, random_state=5, test_size=.1)

# 훈련 세트와 테스트 세트의 산점도 그리기
fig, axes= plt.subplots(1,3,figsize=(13,4))
axes[0].scatter(X_train[:,0], X_train[:,1],
                c=mglearn.cm2.colors[0], label="훈련 세트", s=60) # type: ignore
axes[0].scatter(X_test[:,0], X_test[:,1],marker='^',
                c=mglearn.cm2.colors[1], label="테스트 세트", s=60) # type: ignore

axes[0].legend(loc='upper left')
axes[0].set_title('원본 데이터')

# MinMaxScaler를 사용해 스케일 조정
scaler = MinMaxScaler()
scaler.fit(X_train)
X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test)

# scale이 조정된 데이터의 산점도 그리기
axes[1].scatter(X_train_scaled[:,0], X_train_scaled[:,1],
                c=mglearn.cm2.colors[0], label="훈련 세트", s=60) # type: ignore
axes[1].scatter(X_test_scaled[:,0], X_test_scaled[:,1],marker='^',
                c=mglearn.cm2.colors[1], label="테스트 세트", s=60) # type: ignore
axes[1].set_title("스케일 조정된 데이터")

# 테스트 세트의 스케일을 따로 조정
# 테스트 세트의 최솟값은 0, 최대값은 1
# 이는 예제를 위한 것 - 사용 지양
test_scaler = MinMaxScaler()
test_scaler.fit(X_test)
X_test_scaled_badly = test_scaler.transform(X_test)

# 잘못 조정된 데이터의 산점도 그리기
axes[2].scatter(X_train_scaled[:,0], X_train_scaled[:,1],
                c=mglearn.cm2.colors[0], label="훈련 세트", s=60) # type: ignore
axes[2].scatter(X_test_scaled_badly[:,0], X_test_scaled_badly[:,1],marker='^',
                c=mglearn.cm2.colors[1], label="테스트 세트", s=60) # type: ignore
axes[2].set_title("잘못 조정된 데이터")

for ax in axes :
    ax.set_xlabel("특성 0")
    ax.set_ylabel("특성 1")