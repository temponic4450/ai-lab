# ai-lab 실습 가이드

> ML·DL 예제를 **한 줄씩 실행하며** 학습하기 위한 작업 방법과 참고 자료 모음
> 최종 확인: 2026-12-07 (링크는 작성 시점 기준)

---

## 목차

1. [한 줄씩 실행하며 테스트하는 방법](#1-한-줄씩-실행하며-테스트하는-방법)
2. [참고 자료](#2-참고-자료)
3. [예제 하나를 만드는 순서](#3-예제-하나를-만드는-순서)
4. [바로 해볼 첫 실험](#4-바로-해볼-첫-실험)

---

## 1. 한 줄씩 실행하며 테스트하는 방법

### 1-1. VS Code의 `# %%` 셀 기능 (Python Interactive window)

`.py` 파일에 `# %%`를 넣으면 그 구간이 **셀**이 되고, 셀 단위로 실행할 수 있다.
결과는 옆의 **Interactive 창**에 출력된다.

- 노트북처럼 쓰면서도 파일은 `.py`로 남음 → **git diff가 깔끔하고 노트북 충돌 문제가 없음**
- 셀 위에 나타나는 **Run Cell**을 클릭하거나 `Ctrl+Enter`로 실행
- `Shift+Enter`는 설정에 따라 터미널로 실행될 수 있으므로, Interactive 창으로 실행되지 않으면 Run Cell이나 `Ctrl+Enter`를 사용

```python
# %%
from sklearn.datasets import load_breast_cancer
data = load_breast_cancer()
X, y = data.data, data.target

# %%
X.shape, y.shape          # 데이터 크기 확인

# %%
import numpy as np
np.bincount(y)            # 클래스 비율 확인
```

**준비물**

| 항목 | 설명 | 링크 |
|---|---|---|
| VS Code Python 확장 | Python 실행, 인터프리터 선택 | [Marketplace](https://marketplace.visualstudio.com/items?itemName=ms-python.python) |
| VS Code Jupyter 확장 | Interactive 창, 셀 실행 | [Marketplace](https://marketplace.visualstudio.com/items?itemName=ms-toolsai.jupyter) |
| ipykernel | 가상환경에서 셀을 실행하는 커널 | [PyPI](https://pypi.org/project/ipykernel/) |
| 공식 문서 | Python Interactive window 사용법 | [VS Code Docs](https://code.visualstudio.com/docs/python/jupyter-support-py) |

```bash
# 가상환경을 활성화한 상태에서 (Mac, Windows 각각 한 번씩)
pip install ipykernel
```

이후 VS Code에서 `Python: Select Interpreter`로 레포의 `.venv`를 선택한다.

### 1-2. 한 줄씩 볼 때 확인하면 좋은 것

| 확인 대상 | 코드 | 왜 보나 |
|---|---|---|
| 데이터 크기 | `X.shape` | 행·열 수가 예상과 같은지 |
| 객체·자료형 | `type(X)`, `X.dtype` | NumPy 배열인지, DataFrame인지, float인지 |
| 실제 값 | `X[:5]` | 값의 범위, 스케일 감 잡기 |
| 모델 설정 | `model.get_params()` | 어떤 하이퍼파라미터로 학습했는지 |
| 학습 결과 | `model.coef_`, `model.intercept_` | 모델이 실제로 무엇을 배웠는지 |
| 인자 설명 | `help(LogisticRegression)` | 파라미터 의미와 기본값 |

> pipeline 안의 모델은 `model.named_steps["logisticregression"].coef_`처럼 꺼내서 본다.

### 1-3. 노트북(.ipynb)을 쓸 때

노트북은 실행 결과가 파일에 저장되어 git 충돌이 잦다. 커밋할 때 출력을 자동으로 지워 주는 도구를 설치해 둔다.

```bash
pip install nbstripout
nbstripout --install   # 레포 안에서 기기마다 한 번씩
```

- [nbstripout (GitHub)](https://github.com/kynan/nbstripout)

---

## 2. 참고 자료

### 2-1. 공식 문서 (가장 먼저 볼 곳)

**scikit-learn** (ml_lab)

| 자료 | 내용 | 링크 |
|---|---|---|
| User Guide | 알고리즘별 개념, 수식, 파라미터 설명 | [바로가기](https://scikit-learn.org/stable/user_guide.html) |
| Examples 갤러리 | 완성된 실습 코드 모음. 예제를 짤 때 출발점 | [바로가기](https://scikit-learn.org/stable/auto_examples/index.html) |
| API Reference | 클래스·함수별 인자와 반환값 | [바로가기](https://scikit-learn.org/stable/api/index.html) |
| LogisticRegression | 현재 `01_classification_baseline`에서 쓰는 모델 | [바로가기](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html) |
| Pipeline | 전처리와 모델을 묶는 방법 | [바로가기](https://scikit-learn.org/stable/modules/compose.html) |

**PyTorch** (dl_lab)

| 자료 | 내용 | 링크 |
|---|---|---|
| Tutorials 메인 | 전체 튜토리얼 목록 | [바로가기](https://docs.pytorch.org/tutorials/) |
| Learn the Basics | Tensors → Datasets → Build Model → Autograd → Optimization → Save/Load 순서. dl_lab 초반 구성으로 그대로 활용 가능 | [바로가기](https://docs.pytorch.org/tutorials/beginner/basics/intro.html) |
| MPS (Apple Silicon) | Mac에서 GPU 가속 사용법 | [바로가기](https://docs.pytorch.org/docs/stable/notes/mps.html) |
| 설치 명령 생성기 | OS별(CPU / CUDA / Mac) 설치 명령 | [바로가기](https://pytorch.org/get-started/locally/) |

### 2-2. 교재 (코드와 이론이 함께 있는 것)

**Dive into Deep Learning (d2l.ai)**: 무료 온라인 교재

- 개념, 수식, 코드가 한 페이지에 함께 있고 PyTorch 코드를 지원
- 온라인으로 읽기, PDF 다운로드, 노트북 실행 모두 가능
- [웹사이트](https://d2l.ai/)
- [PDF 다운로드 (PyTorch 버전, 약 75MB)](https://d2l.ai/pdf/Dive-into-Deep-Learning-pytorch.pdf)

**Hands-On Machine Learning (Aurélien Géron)**

- ML부터 DL까지 실습 중심. 2025년 10월에 **PyTorch판**(*Hands-On Machine Learning with Scikit-Learn and PyTorch*)이 새로 나옴
- 저자가 GitHub에 노트북 코드를 공개하고 있고, Colab에서 바로 열어 볼 수 있음

**판별 노트북 코드 (저자 공식 GitHub)**

| 판 | 프레임워크 | 상태 | 노트북 링크 |
|---|---|---|---|
| PyTorch판 1판 (2025.10) | scikit-learn + PyTorch | **최신**, dl_lab 코드 비교용 | [ageron/handson-mlp](https://github.com/ageron/handson-mlp) |
| 3판 | scikit-learn + Keras/TensorFlow | 유지 중, 최신 라이브러리 기준 코드 | [ageron/handson-ml3](https://github.com/ageron/handson-ml3) |
| 2판 | scikit-learn + Keras/TensorFlow 2 | 지원 종료(deprecated) | [ageron/handson-ml2](https://github.com/ageron/handson-ml2) |
| 1판 | scikit-learn + TensorFlow 1 | 구버전(outdated) | [ageron/handson-ml](https://github.com/ageron/handson-ml) |

**기타 링크**

| 자료 | 링크 |
|---|---|
| 저자 공식 사이트 | [ageron.github.io](https://ageron.github.io) |
| O'Reilly 도서 페이지 (PyTorch판) | [바로가기](https://www.oreilly.com/library/view/hands-on-machine-learning/9798341607972/) |

**집에 있는 책(2025년 이전 구입, TensorFlow/Keras판) 활용법**

| 책의 부분 | 활용 방법 | 참고할 노트북 |
|---|---|---|
| 1부: 머신러닝 (분류, 회귀, 트리, 앙상블, 차원 축소, 비지도 학습) | 책 그대로 따라가기 → ml_lab | 코드가 최신 scikit-learn에서 오류·경고가 나면 [handson-ml3](https://github.com/ageron/handson-ml3)의 같은 장 참고 |
| 2부: 딥러닝 (신경망, CNN, RNN, Transformer) | 개념은 책으로, 코드는 PyTorch로 직접 작성 → dl_lab | [handson-mlp](https://github.com/ageron/handson-mlp)의 같은 주제 노트북과 비교 |

> - 2판 노트북은 지원이 종료되었으므로, 책이 2판이어도 코드는 **3판(handson-ml3)** 기준으로 보는 것이 안전하다.
> - 현재 `01_classification_baseline`은 책의 **3장(분류)**과 연결된다. 정밀도/재현율, 혼동 행렬, ROC 곡선을 이어서 실습하면 된다.

### 2-3. 논문

| 자료 | 용도 | 링크 |
|---|---|---|
| arXiv | 논문 원문 검색, PDF 다운로드 | [arxiv.org](https://arxiv.org/) |
| Hugging Face Papers | 최근 주목받는 논문을 코드·모델과 함께 보기 | [huggingface.co/papers](https://huggingface.co/papers) |

**논문 읽는 방법 (초기 단계)**

1. 처음부터 끝까지 읽지 않는다.
2. **초록 → 그림 → 실험 결과 표** 순서로 핵심만 본다.
3. 핵심 아이디어 하나를 작은 코드로 재현해 본다.

> ML 기초 단계에서는 논문보다 공식 문서와 교재가 훨씬 많이 쓰인다. 논문은 Transformer, LLM 쪽(llm_lab)으로 갈 때 본격적으로 필요하다.

---

## 3. 예제 하나를 만드는 순서

| 단계 | 할 일 | 메모 |
|---|---|---|
| ① 문서 읽기 | 해당 알고리즘의 [User Guide](https://scikit-learn.org/stable/user_guide.html)에서 개념과 주요 파라미터 파악 | 파라미터 2~3개만 골라 두기 |
| ② 따라 쳐 보기 | [Examples 갤러리](https://scikit-learn.org/stable/auto_examples/index.html)나 튜토리얼 코드를 **복사하지 않고 직접 타이핑**, `# %%` 셀로 한 줄씩 실행 | 각 셀마다 `.shape`, 값 확인 |
| ③ 하나만 바꿔 보기 | 파라미터 하나(예: `C`, `max_depth`) 또는 전처리 하나(스케일링 유무)만 바꾸고 결과 비교 | **이 단계에서 가장 많이 배움** |
| ④ README 기록 | 무엇을 바꿨는지, 결과가 어땠는지, 왜 그런지 3~5줄 | Notion에 길게 정리했다면 링크만 |
| ⑤ 커밋 | 무엇을 실험했는지 보이는 메시지로 남기기 | 예: `ml_lab/01_classification_baseline: C 값에 따른 정확도 비교` |

**README 기록 템플릿**

```markdown
## 실험: (무엇을 바꿨나)
- 조건: (바꾼 파라미터 / 전처리)
- 결과: (Accuracy, F1 등 수치)
- 해석: (왜 이런 결과가 나왔다고 생각하나)
- 참고: (본 문서 링크)
```

**작업 습관 (두 기기 사용 시)**

```bash
git pull     # 작업 시작 전
# ... 실습 ...
git add .
git commit -m "ml_lab/01_classification_baseline: 스케일링 유무 비교"
git push     # 작업 끝나면
```

---

## 4. 바로 해볼 첫 실험

**대상:** `ml_lab/01_classification_baseline/01_logistic_regression.py`

**실험:** pipeline에서 `StandardScaler()`를 빼고 실행해 본다.

```python
# 스케일링 있음 (기존)
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42))

# 스케일링 없음 (비교)
model = make_pipeline(LogisticRegression(max_iter=1000, random_state=42))
```

**확인할 것**

- 수렴 경고(`ConvergenceWarning`)가 뜨는지
- Accuracy와 Classification Report가 어떻게 달라지는지
- `X[:5]`로 특성마다 값의 크기 차이가 얼마나 나는지

→ "왜 스케일링이 필요한가"를 직접 확인하는 가장 확실한 방법이다.
