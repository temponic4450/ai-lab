# %%
from sklearn.datasets import load_digits
import matplotlib.pyplot as plt 

digits = load_digits()

fig, axes = plt.subplots(2,5, figsize=(10,5),
                         subplot_kw={'xticks':(), 'yticks':()})

for ax, img in zip(axes.ravel(), digits.images):
    ax.imshow(img)

# %% 
# PCA를 사용해 데이터를 2차원으로 축소해 시각화
from sklearn.decomposition import PCA
# PCA 모델 생성
pca = PCA(n_components=2)
pca.fit(digits.data)

# 처음 두 개의 주성분으로 숫자 데이터를 변환
digits_pca = pca.transform(digits.data)

colors=["#476A2A", "#7851B8", "#BD3430", "#4A2D3E", "#875525",
        "#A83683", "#4E655E", "#853541", "#3A3120", "#535D8E"]

plt.figure(figsize=(10,10))

plt.xlim(digits_pca[:,0].min(), digits_pca[:,0].max())
plt.xlim(digits_pca[:,1].min(), digits_pca[:,1].max())
for i in range(len(digits.data)):
    # 숫자 텍스트를 이용해 산점도 구성
    plt.text(digits_pca[i,0], digits_pca[i,1], 
             str(digits.target[i]), 
             color = colors[digits.target[i]],
             fontdict={'weight':'bold', 'size':9} )

plt.xlabel("첫 번째 주성분")
plt.ylabel("두 번째 주성분")

# %%
from sklearn.manifold import TSNE
tsne = TSNE(random_state=42)

# TSNE에는 transform 메서드가 없으므로 대신 fit_transform을 사용
digits_tsne = tsne.fit_transform(digits.data)

# %%
plt.figure(figsize=(10,10))
plt.xlim(digits_tsne[:,0].min(), digits_tsne[:,0].max() + 1)
plt.ylim(digits_tsne[:,1].min(), digits_tsne[:,1].max() + 1)

for i in range(len(digits.data)):
    # 숫자 텍스트를 이용해 산점도 구성
    plt.text(digits_tsne[i,0], digits_tsne[i,1], 
             str(digits.target[i]), 
             color = colors[digits.target[i]],
             fontdict={'weight':'bold', 'size':9} )

plt.xlabel("첫 번째 주성분")
plt.ylabel("두 번째 주성분")