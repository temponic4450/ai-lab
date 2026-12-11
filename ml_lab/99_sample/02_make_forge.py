# %%
import mglearn
import matplotlib.pyplot as plt
# create dataset
X, y = mglearn.datasets.make_forge()
# draw the scatter plot
mglearn.discrete_scatter(X[:,0], X[:,1], y)
plt.legend(["클레스 0", "클래스 1"], loc=4)
plt.xlabel("첫 번째 특성")
plt.ylabel("두 번째 특성")
print("X.shape:", X.shape)