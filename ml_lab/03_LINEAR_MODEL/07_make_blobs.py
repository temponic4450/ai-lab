# %%
from sklearn.datasets import make_blobs
import matplotlib.pyplot as plt
import koreanize_matplotlib
import mglearn

X, y = make_blobs(random_state=42)

mglearn.discrete_scatter(X[:,0], X[:,1], y)
plt.xlabel("특성 0")
plt.ylabel("특성 1")
plt.legent(["클래스 0","클래스 1","클래스 2"])

# %%
from sklearn.svm import LinearSVC

linear_svm = LinearSVC().fit(X,y)

print("계수 배열의 크기:", linear_svm.coef_.shape)
print("절편 배열의 크기:", linear_svm.intercept_.shape)

# %%
# 세 개의 이진 분류기가 만드는 경계 시각화
import numpy as np
mglearn.discrete_scatter(X[:, 0], X[:, 1], y)
line = np.linspace(-15, 15)

for coef, intercept, color in zip(linear_svm.coef_, linear_svm.intercept_,
                                  mglearn.cm3.colors):
    plt.plot(line, -(line * coef[0] + intercept)/ coef[1], c=color)

plt.ylim(-10, 15)
plt.xlim(-10, 8)
plt.xlabel("특성 0")
plt.ylabel("특성 1")
plt.legend(['클래스 0','클래스 1','클래스 2', '클래스 0 경계','클래스 1 경계','클래스 2 경계'], 
           loc=(1.01, 0.3))


# %%
# 2차원 평면의 모든 포인트에 대한  예측 결과
mglearn.plots.plot_2d_classification(linear_svm, X, fill=True, alpha=.7)
mglearn.discrete_scatter(X[:, 0],X[:,1],y)
line = np.linspace(-15,15)
for coef, intercept, color in zip(linear_svm.coef_
                                  , linear_svm.intercept_
                                  , mglearn.cm3.colors) :
    plt.plot(line, -(line * coef[0] + intercept) / coef[1], c=color)
plt.legend(['클래스 0','클래스 1','클래스 2', '클래스 0 경계','클래스 1 경계','클래스 2 경계'], 
           loc=(1.01, 0.3))
plt.xlabel("특성 0")
plt.ylabel("특성 1")