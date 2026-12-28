# %%
# page 196
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
import numpy as np
import mglearn

cancer = load_breast_cancer()

fig, axes = plt.subplots(15,2,figsize=(10,20))
malignant = cancer.data[cancer.target == 0] #type: ignore
benign = cancer.data[cancer.target == 1] #type: ignore

ax = axes.ravel()

for i in range(30) :
    _, bins = np.histogram(cancer.data[:, i], bins=50) #type: ignore
    ax[i].hist(malignant[:,i], bins=bins, color=mglearn.cm3(0), alpha=0.5)
    ax[i].hist(benign[:,i], bins=bins, color=mglearn.cm3(2), alpha=0.5)
    ax[i].set_title(cancer.feature_names[i])
    ax[i].set_yticks(())

ax[0].set_xlabel("특성 크기")
ax[0].set_ylabel("빈도")
ax[0].legend(['악성','양성'], loc="best")
fig.tight_layout()