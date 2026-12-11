# scikit-learn에 있는 위스콘신 유방암 데이터를 기반으로 예측
# %%
from sklearn.datasets import load_breast_cancer
import numpy as np
cancer = load_breast_cancer()
print("cancer.keys():\n", cancer.keys())

# %%
# 569개의 데이터 포인트, 30개의 특성
print("유방암 데이터의 형태 :", cancer.data.shape)


# %%
print("클래스 별 샘플 개수 :\n",
      {n : v for n, v in zip(cancer.target_names, np.bincount(cancer.target))})


# %%
print("특성 이름:\n", cancer.feature_names)

print("DESCR:\n", cancer.DESCR)

