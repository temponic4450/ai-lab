# %%
# 특성 추출
from sklearn.datasets import fetch_lfw_people
import matplotlib.pyplot as plt

people = fetch_lfw_people(min_faces_per_person=20, resize=0.7)
image_shape = people.images[0].shape

fig, axes = plt.subplots(2,5,figsize=(15,8),
                         subplot_kw={'xticks':(), 'yticks':()})

for target, image, ax in zip(people.target, people.images, axes.ravel()):
    ax.imshow(image)
    ax.set_title(people.target_names[target])

# %%
print("people.images.shape:", people.images.shape)
print("클래스 개쉬:", len(people.target_names))

# %%
import numpy as np
# 각 타깃이 나타난 횟수 계산
counts = np.bincount(people.target)
# 타깃별 이름과 횟수 출력
for i, (count, name) in enumerate(zip(counts, people.target_names)):
    print("{0:25} {1:3}".format(name, count), end='  ')
    if (i + 1) % 3 == 0 :
        print()

# %%
# 데이터의 편증을 없애기 위해 사람마다 50개의 이미지만 선택
mask = np.zeros(people.target.shape, dtype=np.bool)
for target in np.unique(people.target):
    mask[np.where(people.target == target)[0][:50]] = 1

X_people = people.data[mask]
y_people = people.target[mask]

# 0 ~ 255 사이의 흑백 이미지의 픽셀 값은 0 ~ 1 스케일로 조정
X_people = X_people / 255.

# %%
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X_people, y_people, stratify=y_people, random_state=0
)

# 이웃 개수를 한 개로 하여 KNeighborsClassifier 모델 생성
knn = KNeighborsClassifier(n_neighbors=1)
knn.fit(X_train, y_train)

print("1-최근접 이웃의 테스트 세트 점수:{:.2f}".format(knn.score(X_test,y_test)))

# %%
# page 207
from sklearn.decomposition import PCA
pca = PCA(n_components=100, whiten=True, random_state=0).fit(X_train)

X_train_pca = pca.transform(X_train)
X_test_pca = pca.transform(X_test)

print("X_train_pca.shape:", X_train_pca.shape)

# %%
knn = KNeighborsClassifier(n_neighbors=1)
knn.fit(X_train_pca,y_train)

print("테스트 세트 정확도: {:.2f}".format(knn.score(X_test_pca, y_test)))

# %%
print("pca.components.shape:",pca.components_.shape)

# %%
import koreanize_matplotlib
fig, axes = plt.subplots(3,5,figsize=(15,12), subplot_kw={'xticks':(), 'yticks':()})

for i, (component, ax) in enumerate(zip(pca.components_, axes.ravel())):
    ax.imshow(component.reshape(image_shape), cmap='viridis')
    ax.set_title("주성분 {}".format(i+1))

# %% 
import mglearn

mglearn.plots.plot_pca_faces(X_train, X_test, image_shape)


# %%
mglearn.discrete_scatter(X_train_pca[:,0], X_train_pca[:,1], y_train)
plt.xlabel("첫 번째 주성분")
plt.ylabel("두 번째 주성분")