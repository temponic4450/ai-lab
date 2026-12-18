# %%
from sklearn.datasets import make_blobs
import mglearn
from sklearn.svm import LinearSVC
import matplotlib.pyplot as plt
import koreanize_matplotlib
# %%
X, y = make_blobs(centers=4, random_state=8) # type: ignore
y = y % 2

mglearn.discrete_scatter(X[:,0], X[:,1], y)

plt.xlabel("특성 0")
plt.ylabel("특성 1")

# %%
linear_svm = LinearSVC().fit(X,y)

mglearn.plots.plot_2d_separator(linear_svm, X)
mglearn.discrete_scatter(X[:,0], X[:,1], y)
plt.xlabel("특성 0")
plt.ylabel("특성 1")


# %%
import numpy as np
from mpl_toolkits.mplot3d import Axes3D, axes3d # 불필요한 부분
# 두 번째 특성을 제곱하여 추가
X_new = np.hstack([X, X[:,1:] ** 2])

figure = plt.figure()
ax = figure.add_subplot(projection='3d')   # 3D 축을 figure에 추가
ax.view_init(elev=-152, azim=-26)          # 시점 지정
# y == 0인 포인트를 먼저 그리고 그 다음 y == 1 인 포인트를 그림
mask = y == 0
ax.scatter(X_new[mask,0], X_new[mask,1], X_new[mask,2], c='b', s=60, cmap=mglearn.cm2, edgecolor='k')
ax.scatter(X_new[~mask,0], X_new[~mask,1], X_new[~mask,2], c='r', s=60, cmap=mglearn.cm2, edgecolor='k', marker='^')

ax.set_xlabel("특성0")
ax.set_ylabel("특성1")
ax.set_zlabel("특성1 ** 2")

# %%
linear_svm_3d = LinearSVC().fit(X_new, y)
coef, intercept = linear_svm_3d.coef_.ravel(), linear_svm_3d.intercept_

# 선형 결정 경계 그리기
figure = plt.figure()
ax = figure.add_subplot(projection='3d')   # 3D 축을 figure에 추가
ax.view_init(elev=-152, azim=-26)          # 시점 지정

xx = np.linspace(X_new[:,0].min() - 2, X_new[:,0].max() + 2, 50)
yy = np.linspace(X_new[:,1].min() - 2, X_new[:,1].max() + 2, 50)

XX, YY = np.meshgrid(xx,yy)
ZZ = (coef[0] * XX + coef[1] * YY + intercept) / -coef[2]
ax.plot_surface(XX,YY,ZZ, rstride=8, cstride=8, alpha=0.3)

ax.scatter(X_new[mask,0], X_new[mask,1], X_new[mask,2], c='b', s=60, cmap=mglearn.cm2, edgecolor='k')
ax.scatter(X_new[~mask,0], X_new[~mask,1], X_new[~mask,2], c='r', s=60, cmap=mglearn.cm2, edgecolor='k', marker='^')
ax.set_xlabel("특성0")
ax.set_ylabel("특성1")
ax.set_zlabel("특성1 ** 2")

# %%
ZZ = YY ** 2
dec = linear_svm_3d.decision_function(np.c_[XX.ravel(), YY.ravel(), ZZ.ravel()])
plt.contourf(XX, YY, dec.reshape(XX.shape), levels=[dec.min(), 0, dec.max()],
            cmap=mglearn.cm2, alpha=0.5)
mglearn.discrete_scatter(X[:,0], X[:,1], y)
plt.xlabel("특성 0")
plt.ylabel("특성 1")

# %%
## SVM 이해하기
from sklearn.svm import SVC

X, y = mglearn.tools.make_handcrafted_dataset()
svm = SVC(kernel='rbf', C=10, gamma=0.1).fit(X,y)
mglearn.plots.plot_2d_separator(svm, X, eps=0.5)

# 데이터 포인트 그리기
mglearn.discrete_scatter(X[:,0], X[:,1], y)
# 서포트 벡터
sv = svm.support_vectors_
# dual_coef_의 부호에 의해 서포트 벡터의 클래스 레이블이 결정
sv_labels = svm.dual_coef_.ravel() > 0
mglearn.discrete_scatter(sv[:,0], sv[:,1], sv_labels, s=15, markeredgewidth=3)
plt.xlabel("특성 0")
plt.ylabel("특성 1")

# %%
## SVM 매개변수 튜닝
fig, axes = plt.subplots(3,3,figsize=(15,10))

for ax, C in zip(axes, [-1,0,3]):
    for a, gamma in zip(ax, range(-1,2)) :
        mglearn.plots.plot_svm(log_C=C, log_gamma=gamma, ax=a)

axes[0,0].legend(["클래스 0","클래스 1","클래스 0 서포트 벡터","클래스 1 서포트 벡터"], ncol=4, loc=(0.9,1.2))

# %%
## RBF 커널 SVM을 유방암 데이터셋에 적용
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_breast_cancer

cancer = load_breast_cancer()

X_train, X_test, y_train, y_test = train_test_split(cancer.data, cancer.target, random_state=0) # type: ignore
svc = SVC()
svc.fit(X_train, y_train)

print("훈련 세트 정확도 : {:.2f}".format(svc.score(X_train,y_train)))
print("테스트 세트 정확도 : {:.2f}".format(svc.score(X_test,y_test)))


# %% 
## log scale
plt.boxplot(X_train, manage_ticks=False)
plt.yscale("symlog")
plt.xlabel("특성 목록")
plt.ylabel("특성 크기")