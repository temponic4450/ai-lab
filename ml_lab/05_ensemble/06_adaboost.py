# %%
from preamble import preamble_core, preamble_nemo
from sklearn.model_selection import train_test_split
from sklearn.datasets import make_moons
from sklearn.datasets import load_breast_cancer

Xm,ym = make_moons(n_samples=100, noise=0.25, random_state=3)
Xm_train, Xm_test, ym_train, ym_test = train_test_split(Xm, ym, stratify=ym, random_state=42)

cancer = load_breast_cancer()
Xc_train, Xc_test, yc_train, yc_test = train_test_split(cancer.data, cancer.target, random_state=0) # type: ignore


# %%
from sklearn.ensemble import AdaBoostClassifier
ada = AdaBoostClassifier(n_estimators=5, random_state=42)
ada.fit(Xm_train,ym_train)

# %%
import matplotlib.pyplot as plt
import koreanize_matplotlib
import mglearn

fig, axes = plt.subplots(2,3,figsize=(20,10))
for i, (ax, tree) in enumerate(zip(axes.ravel(), ada.estimators_)):
    ax.set_title("트리 {}".format(i))
    mglearn.plots.plot_tree_partition(Xm, ym, tree, ax=ax)

mglearn.plots.plot_2d_separator(ada, Xm, fill=True, ax=axes[-1,-1], alpha=0.4) # type: ignore
axes[-1,-1].set_title("엑스트라 트리")
mglearn.discrete_scatter(Xm[:,0], Xm[:,1], ym)
plt.show()    

# %%
ada = AdaBoostClassifier(n_estimators=100,  random_state=42)
ada.fit(Xc_train, yc_train)

print("훈련 세트 정확도 : {:.3f}".format(ada.score(Xc_train,yc_train)))
print("테스트 세트 정확도 : {:.3f}".format(ada.score(Xc_test,yc_test)))

# %%
import numpy as np
n_features = cancer.data.shape[1] # type: ignore 

plt.barh(range(n_features), ada.feature_importances_, align='center')
plt.yticks(np.arange(n_features), cancer.feature_names) # type: ignore
plt.xlabel("특성 중요도")
plt.ylabel("특성")
plt.ylim(-1, n_features)
plt.show()