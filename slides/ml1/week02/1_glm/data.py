"""GLM 차시 공유 숫자 (슬라이드 · 그림 · 노트 일치). 실행하면 assert 로 확인한다.
데이터
- 점수: 1주차 선형회귀의 학생 30명 (공부 시간 → 점수), ../../week01/2_linear_regression/data.py 와 같은 배열
- 체스: lichess 2013년 1월, 승패가 난 117,003판 (CC0), data/chess_2013_01.csv.gz (로지스틱회귀 덱과 같은 파일)
- 월드컵: 본선 1930~2026 23개 대회 1068경기의 팀별 골 수 2136줄 (martj42/international_results, CC0),
  x = 경기 전 Elo 차이 (내 팀 − 상대, 홈 +100 포함). data/worldcup_goals.csv 는 prep_worldcup.py 가 만든다
- 말 발길질: Bortkiewicz (1898) 프로이센 기병 10개 부대 x 20년 = 200 부대-년, 한 해 말에 차여 죽은 병사 수
- V-1 폭탄: Clarke (1946) 런던 남부 144 km² 를 576 구역 (0.25 km²) 으로, 구역마다 떨어진 폭탄 수 (537발). 원 논문 ref/clarke1946_poisson_flying_bombs.pdf
- V-1 실제 낙하 지점: Shaw, L. (2025) "V1 and V2 impact sites in London" (Zenodo 14883986, CC BY 4.0), 런던 시의회 (LCC) 구역 887발,
  LCC Bomb Damage Maps 에서 손으로 옮긴 좌표 (영국 격자 easting/northing, m). data/v1_impacts_lcc.csv
  포아송 분포 숫자는 Clarke 576 구역, 포아송 회귀는 이 낙하 지점 (1 km 칸, x = 타워 브리지까지 거리)
- 붓꽃: Fisher (1936) iris 150송이 (sklearn.datasets.load_iris), 꽃잎 길이 하나로 세 종
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))

STUDY_HOURS = [6.4, 9.0, 7.9, 2.6, 3.4, 8.8, 0.6, 8.3, 8.1, 4.9, 3.4, 3.1, 2.9, 4.7, 5.3, 5.8, 10.0, 8.0, 6.4, 9.9, 2.5, 2.0, 6.3, 0.9, 0.8, 5.4, 4.9, 9.2, 6.5, 5.4]
STUDY_SCORES = [65, 83, 74, 49, 62, 80, 43, 86, 77, 64, 57, 56, 48, 64, 73, 61, 94, 81, 69, 99, 57, 44, 72, 47, 43, 70, 64, 89, 80, 64]


def study():
    return np.array(STUDY_HOURS), np.array(STUDY_SCORES, dtype=float)


def chess():
    d = pd.read_csv(os.path.join(HERE, "data", "chess_2013_01.csv.gz"))
    return (d.white - d.black).values.astype(float), d.white_win.values.astype(float)


def goals():
    d = pd.read_csv(os.path.join(HERE, "data", "worldcup_goals.csv"))
    return d.elo_diff.values.astype(float), d.goals.values.astype(float)


def claims():
    """보충 예: freMTPL2freq (OpenML 41214) 중 1년 꼬박 채운 169,349계약. x = 보너스-말러스 등급, y = 1년 사고 청구 횟수 (prep_insurance.py)."""
    d = pd.read_csv(os.path.join(HERE, "data", "insurance_claims.csv"))
    return d.bonus_malus.values.astype(float), d.claims.values.astype(float)


def v1():
    d = pd.read_csv(os.path.join(HERE, "data", "v1_impacts_lcc.csv"))
    return d.easting.values, d.northing.values


def v1_lonlat():
    d = pd.read_csv(os.path.join(HERE, "data", "v1_impacts_lcc.csv"))
    return d.lon.values, d.lat.values


V1_CENTER = (-0.114, 51.454)             # 템스강 남쪽 (경도, 위도)
V1_BOX = (12000, 9000)                  # 가로 12 km x 세로 9 km (지도와 나란한 격자)
V1_CELL = 500                           # 0.5 km 칸 (0.25 km², Clarke 와 같은 크기) → 24 x 18 = 432칸


def v1_xy(lon, lat, center=V1_CENTER):
    """경위도 → 가운데 기준 m (동쪽 x, 북쪽 y). 이 넓이에서는 평면으로 봐도 된다."""
    return (lon - center[0]) * 111320 * np.cos(np.radians(center[1])), (lat - center[1]) * 110574


def v1_cells(lon, lat, box=V1_BOX, cell=V1_CELL):
    x, y = v1_xy(lon, lat); w, h = box; m = (np.abs(x) < w / 2) & (np.abs(y) < h / 2)
    return np.histogram2d(x[m], y[m], bins=[w // cell, h // cell], range=[[-w / 2, w / 2], [-h / 2, h / 2]])[0].astype(int), m.sum()


def v1_sim(k, cells, reps=10000, seed=0):
    """k 발을 cells 칸에 제멋대로 (칸마다 같은 확률) 떨어뜨리기를 reps 번: 칸별 개수 표 (reps x 6, 5+ 합침)."""
    rng = np.random.default_rng(seed)
    return np.array([np.bincount(np.minimum(np.bincount(rng.integers(0, cells, k), minlength=cells), 5), minlength=6) for _ in range(reps)])


TOWER_BRIDGE = (-0.0754, 51.5055)        # V-1 조준점으로 알려진 곳 (경도, 위도)


def bomb_cells(lon, lat, cell=1000, aim=TOWER_BRIDGE):
    """포아송 회귀용: 낙하 지점 887발을 1 km 칸으로. LCC 경계 대신 낙하 지점의 볼록 껍질 안에 네 꼭짓점이 다 들어가는 칸만.
    돌려주는 것: x = 칸 가운데에서 조준점까지 거리 (km), y = 칸의 폭탄 수, 칸 가운데 (경도, 위도 계산용 m 좌표)."""
    from scipy.spatial import Delaunay, ConvexHull
    x, y = v1_xy(lon, lat, aim); P = np.c_[x, y]; hull = Delaunay(P[ConvexHull(P).vertices])
    xs = np.arange(np.floor(x.min() / cell) * cell, x.max() + cell, cell); ys = np.arange(np.floor(y.min() / cell) * cell, y.max() + cell, cell)
    H = np.histogram2d(x, y, bins=[xs, ys])[0]
    CX, CY = np.meshgrid((xs[:-1] + xs[1:]) / 2, (ys[:-1] + ys[1:]) / 2, indexing="ij"); ins = np.ones_like(H, bool)
    for dx in (-cell / 2, cell / 2):
        for dy in (-cell / 2, cell / 2):
            ins &= hull.find_simplex(np.c_[(CX + dx).ravel(), (CY + dy).ravel()]).reshape(H.shape) >= 0
    return np.hypot(CX, CY)[ins] / 1000, H[ins], CX[ins], CY[ins]


def band_means(d, y, step=1.0):
    """거리 step km 마다: (가운데 거리, 칸당 평균 폭탄, 칸 수)."""
    out = []
    for a in np.arange(0, d.max() + step, step):
        m = (d >= a) & (d < a + step)
        if m.sum(): out.append((a + step / 2, y[m].mean(), m.sum()))
    return np.array(out)


def iris():
    from sklearn.datasets import load_iris
    X, y = load_iris(return_X_y=True)
    return X[:, 2], y


def sig(z):
    return 1 / (1 + np.exp(-z))


def fit_glm(x, y, mean_fn, lr, steps, scale=1.0, shift=0.0, w0=0.0):
    """GLM 경사하강법: w <- w - lr * mean((yhat - y) x). 분포마다 mean_fn (평균 = g(z)) 만 다르다.
    x 는 (x - shift) / scale 로 넣고 계수를 원래 단위로 되돌린다. w0 = 절편 시작값 (포아송은 log 평균에서 시작)."""
    u = (x - shift) / scale; A = np.c_[np.ones_like(u), u]; w = np.array([w0, 0.0])
    for _ in range(steps):
        w -= lr * A.T @ (mean_fn(A @ w) - y) / len(y)
    w1 = w[1] / scale
    return np.array([w[0] - w1 * shift, w1])


def fit_softmax(x, y, k=3, lr=0.5, steps=40000, shift=4.0):
    """소프트맥스 회귀 (클래스 k 개, 특징 하나), 같은 (yhat - y) x 경사하강법."""
    u = x - shift; A = np.c_[np.ones_like(u), u]; Y = np.eye(k)[y]; W = np.zeros((2, k))
    for _ in range(steps):
        Z = A @ W; P = np.exp(Z - Z.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
        W -= lr * A.T @ (P - Y) / len(y)
    W[0] -= W[1] * shift
    return W


def softmax_p(W, v):
    z = W[0] + W[1] * np.asarray(v, float)[..., None]; e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


# ---------------------------------------------------------------- 슬라이드에 적는 숫자 (아래 assert)
STUDY_W = (38.58, 5.25)                 # 선형회귀: 점수 = 38.58 + 5.25 x
CHESS_W = (0.09, 0.0047)                # 로지스틱: P(백 승) = sigma(0.09 + 0.0047 x)
CHESS_Z200, CHESS_P200 = 1.03, 0.74     # +200 점: z = 1.03 -> 74 %
GOALS_N, GOALS_MATCHES, GOALS_CUPS = 2136, 1068, 23
GOALS_MEAN = 1.42                       # 한 팀이 한 경기에 넣는 골 평균
GOALS_XMIN, GOALS_XMAX = -575, 575
GOALS_LINE = (1.418, 0.00276)           # 직선: 골 = 1.418 + 0.00276 x
GOALS_LINE_ZERO, GOALS_LINE_NEG = -513, 5    # 직선이 0 이 되는 Elo 차이, 음수로 예측한 줄 수
GOALS_POIS = (0.289, 0.00195)           # 포아송: 골 = e^(0.289 + 0.00195 x)
GOALS_RATIO = 1.22                      # Elo 100 앞설 때마다 x1.22
GOALS_P = {-400: 0.61, -300: 0.74, 0: 1.34, 300: 2.40}      # 포아송 예측
GOALS_L = {-400: 0.31, -300: 0.59, 0: 1.42, 300: 2.25}      # 직선 예측
GOALS_PMIN, GOALS_LMIN = 0.43, -0.17     # 가장 약한 쪽 (Elo -575): 포아송 / 직선
GOALS_BIN_M450 = (18, 0.83, 0.17)       # Elo 차이 -500 ~ -400: 줄 수, 실제 평균 골, 직선 (가운데 -450)
GOALS_EVEN = (462, 1.30, 1.68)          # Elo 차이 -50 ~ +50: 줄 수, 평균, 분산 (분포 그림)
HORSE_KICKS = [109, 65, 22, 3, 1]       # 사망 0,1,2,3,4 명인 부대-년 수 (200)
HORSE_MEAN = 0.61
V1_BOMBS = [229, 211, 93, 35, 7, 1]     # 폭탄 0,1,2,3,4,5+ 발인 구역 수 (576), 5+ 구역은 실제 7발
V1_N, V1_TOTAL, V1_MEAN = 576, 537, 0.93
POKER = {"원페어": (1098240, 3), "트리플": (54912, 60), "풀하우스": (3744, 880)}   # 5장 패 2,598,960 가지 중 경우 수, 판 수
POKER_LAM = 1.27                        # 세 경우 모두 판 수 x 확률 = 1.27
POKER_P = (42.26, 2.11, 0.144)          # 한 판에 나올 확률 (%)
POKER_GAP = (0.089, 0.004, 0.000)       # 이항 vs 포아송 확률 차이의 최댓값
V1_BINOM = (227, 212, 99, 31, 7)        # 537발이 각자 1/576 확률로 한 구역에: 이항으로 기대한 구역 수 (0~4발)
BOMB_CELLS, BOMB_TOTAL, BOMB_MEAN = 289, 812, 2.81   # 1 km 칸 수, 그 안의 폭탄 수, 칸당 평균
BOMB_BANDS = {0: 3.42, 2: 3.90, 4: 2.92, 6: 2.84, 8: 2.48, 10: 1.83}   # 거리 2 km 구간마다 칸당 평균 (0~2, 2~4, …)
BOMB_LINE = (4.204, -0.205)              # 직선: λ = 4.204 - 0.205 x (x = km)
BOMB_ZERO = 20.5                         # 직선이 0 이 되는 거리 (km)
BOMB_POIS = (1.506, -0.0723)             # 포아송 회귀: λ = e^(1.506 - 0.0723 x)
BOMB_RATIO = 0.93                        # 1 km 멀어질 때마다 x0.93
BOMB_P = {2: 3.90, 10: 2.19, 30: 0.51}   # 포아송 예측
BOMB_L = {2: 3.79, 10: 2.16, 30: -1.94}  # 직선 예측
BOMB_W0 = 1.03                           # 시작: w0 = log 2.81
BOMB_G1 = 1.53                           # 첫 걸음: 평균((yhat - y) x), x 는 km
CLAIMS_N, CLAIMS_POIS, CLAIMS_RATIO10 = 169349, (-4.137, 0.0260), 1.30   # 보험: 계약 수, λ = e^(-4.137 + 0.0260 x), 등급 10점마다 x1.30
CLAIMS_P = {50: 0.06, 100: 0.22, 150: 0.79}                               # 포아송 예측
CLARKE_EXP = (226.74, 211.39, 98.54, 30.62, 7.14, 1.57)   # Clarke (1946) 표: 포아송으로 기대한 구역 수 (0,1,2,3,4,5+)
CLARKE_CHI2 = (1.17, 0.88)              # Clarke: 카이제곱, 자유도 4 의 p
V1_VAR, V1_RATIO = 0.97, 1.04           # 576 구역 개수의 분산 (5+ 구역 = 7발), 분산 / 평균
V1_SIM = ((212, 241), (189, 235), (83, 114), (21, 40), (3, 12), (0, 4))   # 537발을 576구역에 제멋대로 1만 번: 0~4, 5+ 발 구역 수의 95% 범위
V1_SIM_RATIO = (0.89, 1.12)             # 같은 1만 번: 분산 / 평균 의 95% 범위
IRIS_P49 = (0.0, 0.42, 0.58)            # 꽃잎 4.9 cm: setosa / versicolor / virginica
IRIS_LOSS49 = 0.54                      # 4.9 cm 꽃이 virginica 일 때 교차 엔트로피 -ln 0.58
IRIS_CROSS = (2.6, 4.9)                 # 확률이 바뀌는 길이 (setosa|versicolor, versicolor|virginica)

if __name__ == "__main__":
    x, y = study(); w = np.linalg.lstsq(np.c_[np.ones_like(x), x], y, rcond=None)[0]
    print("study", w.round(2)); assert np.allclose(w, STUDY_W, atol=0.01)

    x, y = chess(); w = fit_glm(x, y, sig, lr=1.0, steps=3000, scale=100)
    print("chess", w.round(5), "z200", round(w[0] + 200 * w[1], 2), "p200", round(sig(w[0] + 200 * w[1]), 3))
    assert np.allclose(w, CHESS_W, atol=5e-3) and abs(w[1] - CHESS_W[1]) < 5e-5
    assert round(w[0] + 200 * w[1], 2) == CHESS_Z200 and round(sig(w[0] + 200 * w[1]), 2) == CHESS_P200

    vl, va = v1_lonlat(); d, y, _, _ = bomb_cells(vl, va); k = np.polyfit(d, y, 1)
    pd.DataFrame({"distance_km": d.round(3), "bombs": y.astype(int)}).to_csv(os.path.join(HERE, "data", "bomb_cells.csv"), index=False)   # 실습 노트북용
    print("bombs", len(d), y.sum(), y.mean().round(3), "line", k[::-1].round(4))
    assert (len(d), int(y.sum()), round(y.mean(), 2)) == (BOMB_CELLS, BOMB_TOTAL, BOMB_MEAN)
    assert all(round(y[(d >= a) & (d < a + 2)].mean(), 2) == v for a, v in BOMB_BANDS.items())
    assert tuple(k[::-1].round(3)) == BOMB_LINE and round(-k[1] / k[0], 1) == BOMB_ZERO
    wb = fit_glm(d, y, np.exp, lr=0.05, steps=20000, shift=6, w0=np.log(y.mean()))
    from sklearn.linear_model import PoissonRegressor
    sk = PoissonRegressor(alpha=0).fit(d[:, None], y); print("bomb poisson", wb.round(4), round(sk.intercept_, 4), sk.coef_.round(4))
    assert abs(sk.intercept_ - wb[0]) < 1e-3 and abs(sk.coef_[0] - wb[1]) < 1e-4
    assert (round(wb[0], 3), round(wb[1], 4)) == BOMB_POIS and round(np.exp(wb[1]), 2) == BOMB_RATIO
    assert all(abs(np.exp(wb[0] + wb[1] * v) - p) < 0.006 for v, p in BOMB_P.items()) and all(abs(np.polyval(k, v) - p) < 0.006 for v, p in BOMB_L.items())
    assert round(np.log(y.mean()), 2) == BOMB_W0 and round(np.mean((y.mean() - y) * d), 2) == BOMB_G1

    x, y = claims(); sk = PoissonRegressor(alpha=0, max_iter=3000).fit(x[:, None], y)
    print("claims", len(x), round(sk.intercept_, 3), sk.coef_.round(4))
    assert len(x) == CLAIMS_N and (round(sk.intercept_, 3), round(sk.coef_[0], 4)) == CLAIMS_POIS and round(np.exp(10 * sk.coef_[0]), 2) == CLAIMS_RATIO10
    assert all(round(np.exp(sk.intercept_ + sk.coef_[0] * v), 2) == p for v, p in CLAIMS_P.items())

    x, y = goals(); k = np.polyfit(x, y, 1)
    assert len(x) == GOALS_N
    m = np.abs(x) <= 50; assert (m.sum(), round(y[m].mean(), 2), round(y[m].var(), 2)) == GOALS_EVEN

    from math import exp, factorial
    h = np.repeat(np.arange(6), V1_BOMBS); h[h == 5] = 7; lam = h.mean()
    print("clarke", len(h), h.sum(), lam.round(4), h.var().round(4), (h.var() / lam).round(3))
    assert (len(h), h.sum(), round(lam, 2), round(h.var(), 2), round(h.var() / lam, 2)) == (V1_N, V1_TOTAL, V1_MEAN, V1_VAR, V1_RATIO)
    ex = [V1_N * lam ** j * exp(-lam) / factorial(j) for j in range(5)]
    assert tuple(round(e, 2) for e in ex) == CLARKE_EXP[:5] and round(V1_N - sum(ex), 2) == CLARKE_EXP[5]
    S = v1_sim(V1_TOTAL, V1_N); assert tuple(tuple(np.percentile(S[:, j], [2.5, 97.5]).astype(int)) for j in range(6)) == V1_SIM
    assert all(lo <= v <= hi for v, (lo, hi) in zip(V1_BOMBS, V1_SIM))
    rng = np.random.default_rng(1); R = [(lambda c: c.var() / c.mean())(np.bincount(rng.integers(0, V1_N, V1_TOTAL), minlength=V1_N)) for _ in range(10000)]
    assert tuple(np.percentile(R, [2.5, 97.5]).round(2)) == V1_SIM_RATIO

    x, y = iris(); W = fit_softmax(x, y); p = softmax_p(W, 4.9)
    xs = np.linspace(1, 7, 6001); P = softmax_p(W, xs)
    c01 = xs[np.argmax(P[:, 1] > P[:, 0])]; c12 = xs[np.argmax(P[:, 2] > P[:, 1])]
    print("iris W", W.round(2).tolist(), "p4.9", p.round(3), "cross", round(c01, 2), round(c12, 2), "acc", (softmax_p(W, x).argmax(1) == y).mean())
    assert round(-np.log(p[2]), 2) == IRIS_LOSS49
    assert np.allclose(p, IRIS_P49, atol=0.005) and (round(c01, 1), round(c12, 1)) == IRIS_CROSS
    print("data ok")
