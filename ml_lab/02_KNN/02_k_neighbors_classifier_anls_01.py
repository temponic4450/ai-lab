# %%
from sklearn.model_selection import train_test_split
import mglearn

X, y = mglearn.datasets.make_forge()

X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)

# %%
from sklearn.neighbors import KNeighborsClassifier
clf = KNeighborsClassifier(n_neighbors=3)

# %%
clf.fit(X_train,y_train)

# %%
print("테스트 세트 예측:", clf.predict(X_test))

# %%
print("테스트 세트 정확도 : {:.2f}".format(clf.score(X_test,y_test)))

# %%
# KNeighborsClassifier 분석
import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 3, figsize=(10,3))

for n_neighbors, ax in zip([1,3,9], axes) :
    # fit 메소드는 self 오브젝트를 리턴
    # 그래서 객체 생성과 fit 메소드를 한 줄에 쓸 수 있음
    clf = KNeighborsClassifier(n_neighbors=n_neighbors).fit(X, y)
    mglearn.plots.plot_2d_separator(clf, X, fill=True, eps=0.5, ax=ax, alpha=0.4)
    mglearn.discrete_scatter(X[:,0], X[:,1], y, ax=ax)
    ax.set_title("{} 이웃".format(n_neighbors))
    ax.set_xlabel("특성 0")
    ax.set_ylabel("특성 1")
axes[0].legend(loc=3)