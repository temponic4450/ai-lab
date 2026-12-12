# %%
import matplotlib.pyplot as plt
import koreanize_matplotlib
import numpy as np
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import train_test_split
import mglearn

X, y = mglearn.datasets.make_wave(n_samples=40)

# wave 데이터셋을 훈련 세트와 테스트 세트로 나눔
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)

fig, axes = plt.subplots(1,3,figsize=(15,4))
# -3과 3 사이에 1000 개의 데이터 포인트를 생성
line = np.linspace(-3,3,1000).reshape(-1,1)

for n_neighbors, ax in zip([1,3,9],axes) :
    # 1, 3, 9 이웃을 사용한 에측
    reg = KNeighborsRegressor(n_neighbors=n_neighbors)
    reg.fit(X_train,y_train)
    ax.plot(line, reg.predict(line))
    ax.plot(X_train, y_train, '^', c=mglearn.cm2(0), markersize=8)
    ax.plot(X_test, y_test, 'v', c=mglearn.cm2(1), markersize=8)


    ax.set_title(
        "{} 이웃 훈련 스코어 : {:.2f} 테스트 스코어 : {:.2f}".format(
            n_neighbors, reg.score(X_train, y_train), reg.score(X_test,y_test)
        )
    )

    ax.set_xlabel("특성")
    ax.set_ylabel("타깃")

axes[0].legend(["모델 예측","훈련 데이터/타깃", "테스트 데이터/타깃"], loc='best')
