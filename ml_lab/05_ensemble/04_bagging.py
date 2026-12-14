# %%
from preamble import *
from sklearn.model_selection import train_test_split
from sklearn.datasets import make_moons
from sklearn.datasets import load_breast_cancer

Xm,ym = make_moons(n_samples=100, noise=0.25, random_state=3)
Xm_train, Xm_test, ym_train, ym_test = train_test_split(Xm, ym, stratify=ym, random_state=42)

cancer = load_breast_cancer()
Xc_train, Xc_test, yc_train, yc_test = train_test_split(cancer.data, cancer.target, random_state=0)


# %%
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import BaggingClassifier

bagging = BaggingClassifier(LogisticRegression(), n_estimators=100,
                            oob_score=True, n_jobs=-1, random_state=42)

bagging.fit(Xc_train, yc_train)

# %%
print("훈련 세트 정확도 : {:.3f}".format(bagging.score(Xc_train,yc_train)))
print("테스트 세트 정확도 : {:.3f}".format(bagging.score(Xc_test,yc_test)))
print("OOB 샘플의 정확도: {:.3f}".format(bagging.oob_score_))

# %%
from sklearn.tree import DecisionTreeClassifier
bagging = BaggingClassifier(DecisionTreeClassifier(), n_estimators=5,
                            n_jobs=-1, random_state=42)

bagging.fit(Xm_train,ym_train)



# %%
import matplotlib.pyplot as plt
import koreanize_matplotlib
import mglearn

fig, axes = plt.subplots(2,3,figsize=(20,10))
for i, (ax, tree) in enumerate(zip(axes.ravel(), bagging.estimators_)):
    ax.set_title("트리 {}".format(i))
    mglearn.plots.plot_tree_partition(Xm,ym,tree, ax=ax)

mglearn.plots.plot_2d_separator(bagging, Xm, fill=True, ax=axes[-1,-1], alpha=0.4)
axes[-1,-1].set_title("배깅")
mglearn.discrete_scatter(Xm[:,0],Xm[:,1], ym)
plt.show()


# %%
bagging = BaggingClassifier(DecisionTreeClassifier(), n_estimators=100,
                            oob_score=True, n_jobs=-1, random_state=42)

bagging.fit(Xc_train, yc_train)

# %%
print("훈련 세트 정확도 : {:.3f}".format(bagging.score(Xc_train,yc_train)))
print("테스트 세트 정확도 : {:.3f}".format(bagging.score(Xc_test,yc_test)))
print("OOB 샘플의 정확도: {:.3f}".format(bagging.oob_score_))