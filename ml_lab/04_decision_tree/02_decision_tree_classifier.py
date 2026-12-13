# %%
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_breast_cancer

cancer = load_breast_cancer()

X_train, X_test, y_train, y_test = train_test_split(
    cancer.data
    , cancer.target
    , stratify=cancer.target
    , random_state=42
)

tree = DecisionTreeClassifier(random_state=0)

tree.fit(X_train, y_train)

print("훈련 세트 정확도 : {:.3f}".format(tree.score(X_train,y_train)))
print("테스트 세트 정확도 : {:.3f}".format(tree.score(X_test, y_test)))


# %%
tree = DecisionTreeClassifier(max_depth=4,random_state=0)

tree.fit(X_train, y_train)

print("훈련 세트 정확도 : {:.3f}".format(tree.score(X_train,y_train)))
print("테스트 세트 정확도 : {:.3f}".format(tree.score(X_test, y_test)))


# %%
from sklearn.tree import export_graphviz
export_graphviz(tree, out_file="tree.dot",class_names=["악성","양성"],
                feature_names=cancer.feature_names, impurity=False, filled=True)

# %%
import graphviz
from IPython.display import display

with open("tree.dot") as f:
    dot_graph = f.read()
display(graphviz.Source(dot_graph))

# %%
# 특성 중요도
print("특성 중요도:\n", tree.feature_importances_)


# %%
import numpy as np
import matplotlib.pyplot as plt
import koreanize_matplotlib

def plot_feaure_importances_cancer(model) :
    n_features = cancer.data.shape[1]
    plt.barh(np.arange(n_features), model.feature_importances_, align='center')
    plt.yticks(np.arange(n_features), cancer.feature_names)
    plt.xlabel("특성 중요도")
    plt.ylabel("특성")
    plt.ylim(-1, n_features)

plot_feaure_importances_cancer(tree)
# %%
import mglearn
from IPython.display import display
tree =mglearn.plots.plot_tree_not_monotone()
display(tree)

# %% 
# 외삽 
import os 
import pandas as pd
ram_prices = pd.read_csv(os.path.join(mglearn.datasets.DATA_PATH, "ram_price.csv"))

plt.yticks(fontname= "Arial")
plt.semilogy(ram_prices.date, ram_prices.price)
plt.xlabel("년")
plt.ylabel("가격 ($/Mbyte)")