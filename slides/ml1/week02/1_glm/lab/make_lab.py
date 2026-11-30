"""실습 노트북 원본: 이 파일을 고치고 실행하면 glm.ipynb(학생용) / glm_solution.ipynb(정답) 이 다시 만들어진다.
   ~/Documents/manim_shorts/_env/v/bin/python make_lab.py
코드 줄 끝의 '#@ANS 빈칸버전' = solution 노트북엔 앞부분, student 노트북엔 빈칸버전이 들어간다.
데이터: 슬라이드와 같은 런던 V-1 1 km 칸 289개 (../data/bomb_cells.csv, data.py bomb_cells) 와 월드컵 본선 골 (../data/worldcup_goals.csv).
노트북은 lab/data/ 에 없으면 GitHub 저장소의 ../data/ 파일을 내려받는다 (lab/data/ 는 .gitignore)."""
import os, re, sys
sys.path.insert(0, os.path.expanduser("~/book-ml/lessons/_tools"))
import lab

HERE = os.path.dirname(os.path.abspath(__file__))
TOPIC = re.sub(r"^\d+_", "", os.path.basename(os.path.dirname(HERE)))   # 1_glm → glm
REL = os.path.relpath(HERE, os.path.expanduser("~/book-ml"))
RAW = f"https://raw.githubusercontent.com/SuminHan/book-ml/main/{os.path.dirname(REL)}/data"

CELLS = [
("md", """# 포아송 회귀 실습: 거리 → 평균 폭탄 수, 실력 차 → 평균 골

$y \\mid x \\sim \\mathrm{Poisson}(\\lambda(x))$, $\\;\\hat y = \\lambda(x) = e^{w_0 + w_1 x}$. 슬라이드와 같은 런던 V-1 폭탄과 월드컵 골 데이터로 슬라이드의 숫자를 재현한다.

- **파트 1**: 포아송 확률 $P(y) = \\lambda^y e^{-\\lambda} / y!$ 를 직접 만들고, 클라크 (1946) 의 576구역 표와 비교
- **파트 2**: 로지스틱회귀 경사하강법에서 `sigmoid` 를 `exp` 로 바꿔 폭탄 포아송 회귀 → "1 km 마다 ×0.93" 재현
- **파트 3**: 같은 함수로 월드컵 골 → "Elo 100 앞설 때마다 ×1.22"

`None` 으로 비워 둔 `TODO` 줄을 채우고 셀을 차례로 실행하세요."""),
("code", """import os
import urllib.request
from math import exp, factorial
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import PoissonRegressor"""),
("md", """## 데이터

- `bomb_cells.csv`: 1944년 런던 시에 떨어진 V-1 낙하 지점을 1 km 칸 289개로 나눈 것. `distance_km` = 칸에서 타워 브리지 (조준점) 까지 거리, `bombs` = 그 칸의 폭탄 수.
- `worldcup_goals.csv`: 월드컵 본선 1930~2026 경기마다 두 팀 쪽에서 한 줄씩. `elo_diff` = 경기 전 실력 차 (내 팀 − 상대), `goals` = 내 팀이 넣은 골.

처음 실행하면 CSV 를 내려받는다."""),
("code", f"""os.makedirs("data", exist_ok=True)
for name in ["bomb_cells.csv", "worldcup_goals.csv"]:
    if not os.path.exists(f"data/{{name}}"):
        urllib.request.urlretrieve(f"{RAW}/{{name}}", f"data/{{name}}")
df = pd.read_csv("data/bomb_cells.csv")
print(len(df), "cells,", df.bombs.sum(), "bombs, mean per cell", round(df.bombs.mean(), 2))
df.head()"""),
("md", """## 파트 1. 포아송 확률을 만들고 클라크의 표와 비교

클라크는 런던 남부에서 폭탄 밀도가 고른 576구역 (모두 같은 $\\lambda$) 에 떨어진 537발을 셌다.
평균 $\\lambda = 537/576$ 인 포아송이면 $y$ 발 구역은 $576 \\times P(y)$ 개쯤이어야 한다."""),
("code", """def poisson_pmf(y, lam):
    return lam ** y * exp(-lam) / factorial(y)         #@ANS return None             # TODO: λ^y e^{-λ} / y!

lam = 537 / 576
actual = [229, 211, 93, 35, 7]                          # Clarke (1946): areas with 0, 1, 2, 3, 4 bombs
for y, a in enumerate(actual):
    print(f"{y} bombs: expected {576 * poisson_pmf(y, lam):6.1f} areas   actual {a}")"""),
("md", """**확인**: 0발 227 · 1발 211 · 2발 99 를 기대하고, 실제는 229 · 211 · 93 이다. 슬라이드의 클라크 표와 같은 숫자다.

## 파트 2. 폭탄 포아송 회귀: `sigmoid` 를 `exp` 로

로지스틱회귀 경사하강법과 기울기 식이 똑같다: $\\frac{1}{m}\\sum(\\hat y - y)$, $\\frac{1}{m}\\sum(\\hat y - y)\\,x$.
다른 줄은 예측 하나, $\\hat y = e^{w_0 + w_1 x}$ 뿐이다. 시작은 $w_0 = \\log(\\text{평균})$, $w_1 = 0$ (모든 칸을 평균으로 예측)."""),
("code", """def gradient_descent(x, y, lr, steps):
    w0, w1 = np.log(y.mean()), 0.0
    for _ in range(steps):
        y_hat = np.exp(w0 + w1 * x)                      #@ANS y_hat = None            # TODO: the only line that differs from logistic regression
        err = y_hat - y
        w0, w1 = w0 - lr * err.mean(), w1 - lr * (err * x).mean()
    return w0, w1

x, y = df["distance_km"].values, df["bombs"].values
w0, w1 = gradient_descent(x, y, lr=0.01, steps=5000)
print(f"w0 = {w0:.3f}, w1 = {w1:.4f}")
print(f"each 1 km farther: x{np.exp(w1):.2f}")
for km in [2, 10, 30]:
    print(f"{km:2d} km cell: {np.exp(w0 + w1 * km):.2f} bombs on average")
sk = PoissonRegressor(alpha=0).fit(df[["distance_km"]], y)
print(f"sklearn: w0 = {sk.intercept_:.3f}, w1 = {sk.coef_[0]:.4f}")"""),
("code", """# Compare with a straight line (linear regression): far away it predicts negative bombs
k1, k0 = np.polyfit(x, y, 1)
xs = np.linspace(0, 32, 200)
plt.scatter(x, y, s=10, alpha=0.3, label="cells")
plt.plot(xs, np.exp(w0 + w1 * xs), lw=3, label="Poisson regression")
plt.plot(xs, k0 + k1 * xs, "--", label="straight line")
plt.axhline(0, color="k", lw=0.7)
plt.xlabel("distance to Tower Bridge (km)"); plt.ylabel("bombs per 1 km cell"); plt.legend(); plt.show()
print(f"straight line at 30 km: {k0 + k1 * 30:.2f} bombs   Poisson regression: {np.exp(w0 + w1 * 30):.2f}")"""),
("md", """**확인**: $w_1 \\approx -0.072$, 1 km 멀어질 때마다 ×0.93. 직선은 30 km 에서 음수 폭탄 수를 예측하지만 포아송 회귀는 언제나 양수다.

## 파트 3. 같은 함수로 월드컵 골

실력 차 Elo 는 수백 점이라 **100 으로 나눠** 넣는다 (단위: 100점). 그러면 $e^{w_1}$ 이 "100점 앞설 때마다 몇 배"다."""),
("code", """wc = pd.read_csv("data/worldcup_goals.csv")
xw = wc["elo_diff"].values / 100                          # unit: 100 Elo points
yw = wc["goals"].values
v0, v1 = gradient_descent(xw, yw, lr=0.05, steps=5000)
ratio = np.exp(v1)                                        #@ANS ratio = None            # TODO: goals multiply by this for each +100 Elo
print(f"w0 = {v0:.3f}, w1 = {v1:.4f} per 100 Elo  ->  x{ratio:.2f} per 100 Elo")
for elo in [-400, 0, 400]:
    lam = np.exp(v0 + v1 * elo / 100)
    print(f"Elo {elo:+4d}: {lam:.2f} goals on average, P(0 goals) = {poisson_pmf(0, lam):.0%}")"""),
("md", """**확인 질문**
1. 파트 2 에서 로지스틱회귀와 다른 줄은 정확히 어디인가? 기울기 식은 왜 같은 모양일까?
2. 폭탄은 $w_1 < 0$, 월드컵은 $w_1 > 0$ 이다. 각각 무슨 뜻인가? 둘 다 $e^{z}$ 를 쓰는 이유는?
3. 파트 3 에서 Elo 를 100 으로 나누지 않으면 `lr=0.05` 에서 무슨 일이 생길까? 직접 바꿔 보자.
4. 실력이 비슷한 경기 (`elo_diff` 가 −50 ~ +50) 만 골라 골 수의 평균과 분산을 구해 보자. 포아송이면 둘이 같아야 한다. 실제로는?

데이터 출처: Shaw, L. (2025) V1 and V2 impact sites in London (Zenodo, CC BY 4.0) · Clarke, R. D. (1946) · martj42 International football results (CC0)."""),
]

if __name__ == "__main__":
    COLAB = f"https://colab.research.google.com/github/SuminHan/book-ml/blob/main/{REL}/{TOPIC}.ipynb"
    kind, first = CELLS[0]                                   # 첫 칸 제목 아래에 Colab 배지
    CELLS[0] = (kind, first.replace("\n", f"\n\n[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]({COLAB})\n", 1))
    lab.build(CELLS, f"{HERE}/{TOPIC}.ipynb", f"{HERE}/{TOPIC}_solution.ipynb")
    sys.path.insert(0, os.path.expanduser("~/book-ml/slides/tools"))
    from expected import add_expected                         # 학생용 코드 칸 아래에 '예상 결과' (정답을 실제 실행한 출력)
    print(add_expected(f"{HERE}/{TOPIC}.ipynb", f"{HERE}/{TOPIC}_solution.ipynb"))
