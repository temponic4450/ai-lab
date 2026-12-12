# %%
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
import matplotlib.pyplot as plt
import koreanize_matplotlib
import mglearn

X, y = mglearn.datasets.make_forge()

fig, axes = plt.subplots(1,2, figsize=(10,30))

for model, ax in zip([LinearSVC(), LogisticRegression()], axes) :
    clf = model.fit(X,y)

    mglearn.plots.plot_2d_separator(clf, X, fill=False, eps=0.5, ax=ax, alpha=0.7)
    mglearn.discrete_scatter(X[:, 0], X[:, 1], y, ax=ax)
    ax.set_title(clf.__class__.__name__)
    ax.set_xlabel("특성 0")
    ax.set_ylabel("특성 1")

axes[0].legend()