"""GLM 덱 그림 원본. 실행: ~/Documents/manim_shorts/_env/v/bin/python make_figs.py  (figs/*.png 를 다시 만든다)
숫자는 data.py (assert 로 확인한 값) 와 같은 함수로 계산한다."""
import os, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import data as D

plt.rcParams.update({"font.family": "Noto Sans CJK KR", "axes.unicode_minus": False, "font.size": 15,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 160})
BLUE, RED, GOLD, GRAY, GREEN = "#2E3192", "#d62728", "#A9976B", "#888888", "#2a9d5c"
O = "figs/"
os.makedirs(O, exist_ok=True)
IRIS_NAMES = ["setosa", "versicolor", "virginica"]
IRIS_COL = [GOLD, GREEN, BLUE]


def types_fig(study, chess, goals, iris, seed=0):
    """맞힐 값 y 의 종류 네 가지: 실수 · 0/1 · 개수 · 여러 클래스."""
    rng = np.random.default_rng(seed)
    fig, ax = plt.subplots(1, 4, figsize=(17, 4.2))
    x, y = study; ax[0].scatter(x, y, s=34, color=GRAY)
    ax[0].set_xlabel("공부 시간"); ax[0].set_title("점수: 아무 실수", fontsize=16, fontweight="bold")
    x, y = chess; i = rng.choice(len(x), 300, replace=False)
    ax[1].scatter(x[i], y[i] + rng.uniform(-0.06, 0.06, 300), s=18, c=np.where(y[i] == 1, BLUE, RED), alpha=0.35, edgecolors="none")
    ax[1].set_yticks([0, 1], ["흑 승 0", "백 승 1"]); ax[1].set_xlabel("레이팅 차이"); ax[1].set_title("체스 승패: 0 / 1", fontsize=16, fontweight="bold")
    x, y = goals; ax[2].scatter(x, y + rng.uniform(-0.25, 0.25, len(y)), s=8, color=GREEN, alpha=0.3, edgecolors="none")
    ax[2].set_xlabel("Elo 차이 (상대보다)"); ax[2].set_title("월드컵 골 수: 0, 1, 2, …", fontsize=16, fontweight="bold"); ax[2].set_yticks(range(0, 9, 2))
    x, y = iris
    for k in range(3):
        m = y == k; ax[3].scatter(x[m], k + rng.uniform(-0.12, 0.12, m.sum()), s=18, color=IRIS_COL[k], alpha=0.6, edgecolors="none")
    ax[3].set_yticks([0, 1, 2], IRIS_NAMES); ax[3].set_xlabel("꽃잎 길이 (cm)"); ax[3].set_title("붓꽃 종: 셋 중 하나", fontsize=16, fontweight="bold")
    fig.tight_layout(); fig.savefig(O + "glm_types.png"); plt.close(fig)


def goal_means(x, y, step=100, min_n=15):
    """Elo 차이 step 구간마다 실제 평균 골 (줄이 min_n 개 이상인 구간만)."""
    out = []
    for lo in np.arange(-600, 600, step):
        m = (x >= lo) & (x < lo + step)
        if m.sum() >= min_n: out.append((lo + step / 2, y[m].mean(), m.sum()))
    return np.array(out)


def goals_axes(ax, x, y):
    """검은 점 = Elo 차이 100 구간마다 실제 평균 골 (점 크기 = 경기 수)."""
    g = goal_means(x, y)
    ax.scatter(g[:, 0], g[:, 1], s=g[:, 2] * 0.5 + 20, color="k", zorder=4, label="실제 평균 골 (점 크기 = 경기 수)")
    ax.axhline(0, color=GRAY, lw=1)
    ax.set_xlabel("Elo 차이 (내 팀 − 상대)   ← 약팀  ·  강팀 →"); ax.set_ylabel("한 경기에 넣은 골"); ax.set_xlim(-600, 600)


def goals_line_fig(x, y, k, at=-450):
    """개수에 직선: 약팀 골을 너무 낮게, 끝에서는 음수."""
    xs = np.linspace(-600, 600, 200); z0 = -k[1] / k[0]
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    ax.axhspan(-0.6, 0, color=RED, alpha=0.08)
    goals_axes(ax, x, y); ax.plot(xs, np.polyval(k, xs), color=GOLD, lw=3, label="직선")
    m = (x >= at - 50) & (x < at + 50); real, line = y[m].mean(), np.polyval(k, at)
    ax.annotate("", (at, line), (at, real), arrowprops=dict(arrowstyle="<->", color=BLUE, lw=2))
    ax.text(at - 140, real + 0.45, f"약팀: 실제 {real:.2f}골\n직선은 {line:.2f}골", fontsize=14, color=BLUE, fontweight="bold", va="center")
    ax.annotate(f"{-z0:.0f}점 넘게 뒤지면\n직선은 골 < 0", (-560, np.polyval(k, -560)), (-420, -0.5), fontsize=14, color=RED, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=RED))
    ax.set_ylim(-0.6, 3.4); ax.legend(frameon=False, loc="upper left", fontsize=12)
    fig.tight_layout(); fig.savefig(O + "glm_goals_line.png"); plt.close(fig)


def goals_pois_fig(x, y, k, wp, marks=(-300, 0, 300)):
    """포아송 회귀 e^z: 언제나 양수, Elo 100 마다 같은 배수."""
    xs = np.linspace(-600, 600, 200); pm = lambda v: np.exp(wp[0] + wp[1] * v)
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    goals_axes(ax, x, y)
    ax.plot(xs, np.polyval(k, xs), color=GOLD, lw=2, ls="--", label="직선")
    ax.plot(xs, pm(xs), color=BLUE, lw=3.5, label="포아송 회귀 $e^{z}$")
    for v in marks:
        ax.plot(v, pm(v), "o", color=BLUE, ms=10, zorder=5)
        ax.annotate(f"{v:+d}: {pm(v):.2f}골" if v else f"0: {pm(v):.2f}골", (v, pm(v)), (-30, 26), textcoords="offset points", fontsize=14, color=BLUE, fontweight="bold")
    ax.text(80, 0.25, f"Elo 100 앞설 때마다 ×{np.exp(100 * wp[1]):.2f}", fontsize=14, color=BLUE, fontweight="bold")
    ax.set_ylim(-0.6, 4.6); ax.legend(frameon=False, loc="upper left", fontsize=12)
    fig.tight_layout(); fig.savefig(O + "glm_goals_pois.png"); plt.close(fig)


def bomb_axes(ax, d, y, xmax=32, cells=True):
    """흐린 점 = 1 km 칸 하나 (세로로 살짝 흔듦), 검은 점 = 거리 1 km 마다 칸당 평균. 회색 = 런던 밖 (데이터 없음)."""
    if cells:
        j = np.random.default_rng(0).uniform(-0.15, 0.15, len(y))
        ax.scatter(d, y + j, s=14, color=GRAY, alpha=0.35, edgecolors="none", zorder=2, label="칸 하나")
    g = D.band_means(d, y)
    ax.scatter(g[:, 0], g[:, 1], s=60, color="k", zorder=4, label="거리 1 km 마다 칸당 평균")
    ax.axvspan(d.max(), xmax, color=GRAY, alpha=0.12, zorder=0); ax.text(d.max() + 0.6, 8.2, "런던 밖 (데이터 없음)", fontsize=12, color=GRAY)
    ax.axhline(0, color="k", lw=0.8); ax.set_xlim(0, xmax); ax.set_ylim(-2.6, 9.5)
    ax.set_xlabel("타워 브리지까지 거리 x (km)"); ax.set_ylabel("1 km 칸의 폭탄 수 y")


def bomb_scatter_fig(d, y):
    """데이터: 1 km 칸 289개 = 점 289개 (x = 거리, y = 폭탄 수)."""
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    j = np.random.default_rng(0).uniform(-0.15, 0.15, len(y))
    ax.scatter(d, y + j, s=26, color=RED, alpha=0.55, edgecolors="none")
    ax.set_xlim(0, 13); ax.set_ylim(-0.6, 12.8); ax.set_yticks(range(0, 13, 2))
    ax.set_xlabel("타워 브리지까지 거리 x (km)"); ax.set_ylabel("1 km 칸의 폭탄 수 y")
    ax.text(12.8, 12.2, f"점 하나 = 1 km 칸 하나 ({len(y)}칸)", ha="right", fontsize=14, color=RED, fontweight="bold")
    fig.tight_layout(); fig.savefig(O + "glm_bomb_scatter.png"); plt.close(fig)


def bomb_link_fig(lon, lat, picks=((2.5, 8), (6.5, 3), (11.0, 0)), z=12):
    """왼쪽 = 지도의 1 km 칸 (색 = 폭탄 수) 중 세 칸 A · B · C 와 타워 브리지까지 선 (= x),
    오른쪽 = 같은 289칸 산점도에서 A · B · C 가 어느 점인지."""
    from matplotlib.patches import Polygon
    d, y, cx, cy = D.bomb_cells(lon, lat); a0, a1 = D.TOWER_BRIDGE
    kx, ky = 111320 * np.cos(np.radians(a1)), 110574
    ll = lambda X, Y: (a0 + np.asarray(X, float) / kx, a1 + np.asarray(Y, float) / ky)
    to_px = lambda X, Y: _merc(*ll(X, Y), z)
    idx = [int(np.argmin((d - pd) ** 2 + 0.3 * (y - py) ** 2)) for pd, py in picks]
    cols = ["#d62728", "#2E3192", "#2a9d5c"]; names = "ABC"
    fig, ax = plt.subplots(1, 2, figsize=(13.5, 5.6), gridspec_kw={"width_ratios": [1.15, 1]})
    a = ax[0]; lo0, la0 = ll(cx.min() - 1200, cy.min() - 1200); lo1, la1 = ll(cx.max() + 1200, cy.max() + 1200)
    basemap(a, lo0, lo1, la0, la1, z)
    cmap = plt.get_cmap("Greys")
    for X, Y, v in zip(cx, cy, y):
        px, py = to_px([X - 500, X + 500, X + 500, X - 500], [Y - 500, Y - 500, Y + 500, Y + 500])
        a.add_patch(Polygon(np.c_[px, py], fc=cmap(0.15 + 0.6 * min(v, 8) / 8), ec="white", lw=0.4, alpha=0.6, zorder=2))
    sx, sy = _merc(a0, a1, z); a.plot(sx, sy, "*", color="#f5b700", ms=24, mec="k", mew=1.2, zorder=7)
    a.text(sx, sy - 40, "타워 브리지", ha="center", fontsize=13, fontweight="bold", zorder=8, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="k", lw=1))
    for n_, i_, c in zip(names, idx, cols):
        X, Y = cx[i_], cy[i_]; px, py = to_px([X - 500, X + 500, X + 500, X - 500], [Y - 500, Y - 500, Y + 500, Y + 500])
        a.add_patch(Polygon(np.c_[px, py], fc=c, ec="k", lw=1.5, alpha=0.9, zorder=5))
        qx, qy = to_px([X], [Y]); a.plot([sx, qx[0]], [sy, qy[0]], color=c, lw=2.5, ls="--", zorder=6)
        a.text(qx[0], qy[0] + 34, f"{n_}: {d[i_]:.1f} km, {int(y[i_])}발", ha="center", va="top", fontsize=13, color=c, fontweight="bold", zorder=8,
               bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=c, lw=1.5))
    a.text(0.995, 0.005, "© OpenStreetMap contributors", transform=a.transAxes, ha="right", va="bottom", fontsize=8, color="#555555", zorder=9)
    a.set_xticks([]); a.set_yticks([]); [s_.set_visible(False) for s_ in a.spines.values()]
    a.set_title("지도: 1 km 칸 (진할수록 폭탄 많음)", fontsize=15, fontweight="bold")
    b = ax[1]; j = np.random.default_rng(0).uniform(-0.15, 0.15, len(y))
    b.scatter(d, y + j, s=22, color=GRAY, alpha=0.45, edgecolors="none")
    for n_, i_, c in zip(names, idx, cols):
        b.scatter(d[i_], y[i_], s=200, color=c, edgecolors="k", linewidths=1.5, zorder=5)
        b.annotate(f"{n_}", (d[i_], y[i_]), (10, 8), textcoords="offset points", fontsize=17, color=c, fontweight="bold")
    b.set_xlim(0, 13); b.set_ylim(-0.6, 12.8); b.set_yticks(range(0, 13, 2))
    b.set_xlabel("x = 타워 브리지까지 거리 (km)"); b.set_ylabel("y = 칸의 폭탄 수")
    b.set_title(f"점 하나 = 칸 하나 ({len(y)}칸)", fontsize=15, fontweight="bold")
    fig.tight_layout(); fig.savefig(O + "glm_bomb_link.png"); plt.close(fig)
    return [(round(d[i_], 1), int(y[i_])) for i_ in idx]


def dart_fig(n=600, sd=4.0, half=10, seed=7):
    """다트 비유: 과녁 한가운데를 노리고 n 개 던짐 (손 흔들림 = 표준편차 sd). 1 칸 격자로 세면 가운데서 멀수록 칸당 다트가 적다."""
    rng = np.random.default_rng(seed); P = rng.normal(0, sd, (n, 2)); P = P[(np.abs(P) < half).all(1)]
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 5.2), gridspec_kw={"width_ratios": [1, 1.15]})
    a = ax[0]
    for r, c in zip((8, 6, 4, 2), ("#f3f3f3", "#e3e3e3", "#d0d0d0", "#bdbdbd")): a.add_patch(plt.Circle((0, 0), r, fc=c, ec="#888888", lw=1, zorder=0))
    a.add_patch(plt.Circle((0, 0), 0.7, fc=RED, ec="k", lw=1, zorder=1))
    for v in range(-half, half + 1): a.plot([v, v], [-half, half], color="#d97706", lw=0.4, alpha=0.6, zorder=1); a.plot([-half, half], [v, v], color="#d97706", lw=0.4, alpha=0.6, zorder=1)
    a.scatter(P[:, 0], P[:, 1], marker="x", s=22, color=BLUE, lw=1.3, zorder=3)
    a.set_xlim(-half, half); a.set_ylim(-half, half); a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
    for s_ in a.spines.values(): s_.set_visible(False)
    a.set_title(f"한가운데를 노리고 다트 {len(P)}개\n손 흔들림 = 정규분포 (σ = {sd:g}칸) 로 가정", fontsize=14, fontweight="bold")
    H = np.histogram2d(P[:, 0], P[:, 1], bins=[np.arange(-half, half + 1)] * 2)[0]
    c = np.arange(-half, half) + 0.5; X, Y = np.meshgrid(c, c, indexing="ij"); dd = np.hypot(X, Y).ravel(); hv = H.ravel()
    b = ax[1]; j = rng.uniform(-0.15, 0.15, len(hv))
    b.scatter(dd, hv + j, s=16, color=GRAY, alpha=0.45, edgecolors="none", label="칸 하나")
    g = D.band_means(dd, hv); e2 = 2 * np.sqrt(np.maximum(g[:, 1], 0.05) / g[:, 2])
    b.errorbar(g[:, 0], g[:, 1], yerr=e2, fmt="o", color="k", ms=7, elinewidth=2, capsize=4, zorder=4, label="칸당 평균 (다시 던지면 이 막대 안에서 바뀜, 95%)")
    b.annotate(f"칸 {int(g[0, 2])}개뿐\n→ 막대가 길다", (g[0, 0], g[0, 1]), (14, -6), textcoords="offset points", fontsize=13, color="k", fontweight="bold")
    b.set_xlabel("가운데까지 거리 x (칸)"); b.set_ylabel("칸의 다트 수"); b.set_xlim(0, 14); b.legend(frameon=False, fontsize=12)
    b.set_title("칸마다 세면: 멀수록 적다", fontsize=15, fontweight="bold")
    fig.tight_layout(); fig.savefig(O + "glm_dart.png"); plt.close(fig)


def bomb_line_fig(d, y, k, at=30):
    """폭탄 수에 직선: 런던 안에서는 맞지만 멀리 가면 음수."""
    xs = np.linspace(0, 32, 200)
    fig, ax = plt.subplots(figsize=(8.5, 4.6)); bomb_axes(ax, d, y)
    ax.plot(xs, np.polyval(k, xs), color=GOLD, lw=3, label="직선")
    v = np.polyval(k, at); ax.plot(at, v, "o", color=RED, ms=11, zorder=5)
    ax.annotate(f"{at} km: {v:.2f}발?", (at, v), (-150, 4), textcoords="offset points", fontsize=15, color=RED, fontweight="bold")
    ax.legend(frameon=False, loc="upper right", fontsize=12)
    fig.tight_layout(); fig.savefig(O + "glm_bomb_line.png"); plt.close(fig)


def bomb_pois_fig(d, y, k, wp, marks=(2, 10, 30), dists=(2, 10, 20), scale=9.0):
    """포아송 회귀 e^z: 언제나 양수, 1 km 마다 같은 배수. 파란 띠 = x 마다 포아송 λ(x) 의 80% 범위 (10~90%),
    옆으로 누운 막대 = x = 2 · 10 · 20 km 칸의 폭탄 수 분포 P(y) (포아송)."""
    from scipy.stats import poisson
    xs = np.linspace(0, 32, 321); pm = lambda v: np.exp(wp[0] + wp[1] * v)
    fig, ax = plt.subplots(figsize=(8.5, 4.8)); bomb_axes(ax, d, y)
    lo, hi = poisson.ppf(0.1, pm(xs)), poisson.ppf(0.9, pm(xs))
    ax.fill_between(xs, lo, hi, step="mid", color=BLUE, alpha=0.12, lw=0, label="80% 범위 (포아송)")
    for x0 in dists:
        lam = pm(x0); ks = np.arange(0, int(lam + 4 * lam ** 0.5) + 2)
        ax.barh(ks, poisson.pmf(ks, lam) * scale, left=x0, height=0.6, color=BLUE, alpha=0.55, zorder=3)
        ax.plot([x0, x0], [-0.3, ks[-1] + 0.3], color=BLUE, lw=1, zorder=3)
    ax.plot(xs, pm(xs), color=BLUE, lw=3.5, label="포아송 회귀 $e^{z}$ (평균)")
    for v in marks:
        ax.plot(v, pm(v), "o", color=BLUE, ms=10, zorder=5)
        ax.annotate(f"{v} km: {pm(v):.2f}발", (v, pm(v)), {2: (30, 46), 10: (40, 22)}.get(v, (-60, 14)), textcoords="offset points", fontsize=14, color=BLUE, fontweight="bold", zorder=6, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    ax.legend(frameon=False, loc="upper right", fontsize=11)
    fig.tight_layout(); fig.savefig(O + "glm_bomb_pois.png"); plt.close(fig)


def bomb_gd_fig(d, y, lr=0.01, steps=20000, shift=0.0, marks=(0, 10, 50, 200, 1000, 20000)):
    """경사하강법으로 포아송 회귀 학습: 왼쪽 = 걸음마다 곡선 e^(w0 + w1 x), 오른쪽 = 평균 손실 (ŷ − y log ŷ) 이 줄어드는 모습."""
    from scipy.special import gammaln
    u = d - shift; A = np.c_[np.ones_like(u), u]; w = np.array([np.log(y.mean()), 0.0]); W, L = {}, []; c0 = np.mean(gammaln(y + 1))
    for t in range(steps + 1):
        yh = np.exp(A @ w); L.append(np.mean(yh - y * np.log(yh)) + c0)
        if t in marks: W[t] = (w[0] - w[1] * shift, w[1])
        w -= lr * A.T @ (yh - y) / len(y)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.3, 1]})
    a = ax[0]; j = np.random.default_rng(0).uniform(-0.15, 0.15, len(y))
    a.scatter(d, y + j, s=12, color=GRAY, alpha=0.35, edgecolors="none")
    g = D.band_means(d, y); a.scatter(g[:, 0], g[:, 1], s=45, color="k", zorder=4, label="거리 1 km 마다 칸당 평균")
    xs = np.linspace(0, 13, 100); cmap = plt.get_cmap("Blues")
    for n_, t in enumerate(marks):
        w0, w1 = W[t]; c = cmap(0.3 + 0.7 * n_ / (len(marks) - 1))
        a.plot(xs, np.exp(w0 + w1 * xs), color=c, lw=2.5 if t == marks[-1] else 1.8, label=f"{t:,}걸음: $w_1$ = {w1:+.3f}")
    a.set_xlim(0, 13); a.set_ylim(-0.4, 9); a.set_xlabel("타워 브리지까지 거리 x (km)"); a.set_ylabel("칸의 폭탄 수 y")
    a.legend(frameon=False, fontsize=10.5, loc="upper right"); a.set_title("걸음마다 곡선 $e^{w_0 + w_1 x}$", fontsize=15, fontweight="bold")
    b = ax[1]; b.plot(np.arange(1, steps + 2), L, color=BLUE, lw=2.5); b.set_xscale("log")
    for t in marks[1:]: b.plot(t + 1, L[t], "o", color=RED, ms=6)
    b.set_xlabel("걸음 수 (로그 눈금)"); b.set_ylabel("평균  $\\hat y - y\\log\\hat y + \\log y!$"); b.set_title("손실이 줄어든다", fontsize=15, fontweight="bold")
    fig.tight_layout(); fig.savefig(O + "glm_bomb_gd.png"); plt.close(fig)
    return {t: (round(W[t][0], 3), round(W[t][1], 4), round(L[t], 4)) for t in marks}


def bomb_map_fig(lon, lat, z=12):
    """1 km 칸 (낙하 지점 볼록 껍질 안) 을 폭탄 수로 칠하고, 조준점 타워 브리지 (별) 와 5 · 10 km 원."""
    from matplotlib.patches import Polygon
    d, y, cx, cy = D.bomb_cells(lon, lat); a0, a1 = D.TOWER_BRIDGE
    kx, ky = 111320 * np.cos(np.radians(a1)), 110574
    ll = lambda X, Y: (a0 + np.asarray(X, float) / kx, a1 + np.asarray(Y, float) / ky)
    to_px = lambda X, Y: _merc(*ll(X, Y), z)
    fig, ax = plt.subplots(figsize=(8.6, 6.4)); fig.patch.set_facecolor("white")
    lo0, la0 = ll(cx.min() - 1500, cy.min() - 1500); lo1, la1 = ll(cx.max() + 1500, cy.max() + 1500)
    basemap(ax, lo0, lo1, la0, la1, z)
    cmap = plt.get_cmap("Reds"); vmax = 8
    for X, Y, v in zip(cx, cy, y):
        px, py = to_px([X - 500, X + 500, X + 500, X - 500], [Y - 500, Y - 500, Y + 500, Y + 500])
        ax.add_patch(Polygon(np.c_[px, py], fc=cmap(min(v, vmax) / vmax), ec="white", lw=0.4, alpha=0.75, zorder=2))
    t = np.linspace(0, 2 * np.pi, 200)
    for r in (5000, 10000):
        px, py = to_px(r * np.cos(t), r * np.sin(t)); ax.plot(px, py, color=BLUE, lw=1.5, ls="--", zorder=3)
        qx, qy = to_px([r * 0.7071], [-r * 0.7071]); ax.text(qx[0], qy[0], f"{r // 1000} km", color=BLUE, fontsize=15, fontweight="bold", ha="left", va="top", zorder=5,
                                                             bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
    sx, sy = _merc(a0, a1, z); ax.plot(sx, sy, "*", color="#f5b700", ms=26, mec="k", mew=1.2, zorder=6)
    ax.annotate("타워 브리지 (조준점)", (sx, sy), (sx + 60, sy - 110), fontsize=16, fontweight="bold", color="k", zorder=7,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="k", lw=1.5), arrowprops=dict(arrowstyle="-|>", color="k", lw=2))
    ax.text(0.995, 0.005, "© OpenStreetMap contributors", transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color="#555555", zorder=8)
    ax.set_xticks([]); ax.set_yticks([])
    for s_ in ax.spines.values(): s_.set_visible(False)
    fig.tight_layout(pad=0.2); fig.savefig(O + "glm_bomb_map.png"); plt.close(fig)


def split_dist_fig(nb=32, grids=(2, 4, 8), kmax=16, obs=None, wall=True):
    """3쪽 칸 쪼개기의 각 경우: 칸 A 의 폭탄 수 분포. 막대 = 이항 (n = 32, p = 1/칸 수, 정확), 점 = 포아송 λ = np,
    회색 점선 = 같은 평균 · 분산의 가우시안, 빨강 = 가우시안이 0 벽 (y = -0.5) 너머로 넘어간 부분 → 칸이 작을수록 벽에 밀려 찌그러진다."""
    from math import comb, exp, factorial, erf, sqrt
    fig, ax = plt.subplots(1, len(grids), figsize=(13, 4.4))
    for a, g in zip(ax, grids):
        p = 1 / (g * g); lam = nb * p; hi = min(kmax, int(lam + 4 * lam ** 0.5 + 2)); ks = np.arange(hi + 1)
        bi = [comb(nb, k) * p ** k * (1 - p) ** (nb - k) for k in ks]; po = [lam ** k * exp(-lam) / factorial(k) for k in ks]
        a.bar(ks, bi, color=BLUE, alpha=0.55, width=0.7, label="이항 (정확한 P(y))")
        a.plot(ks, po, "o-", color="k", lw=2, ms=6, label="포아송 (λ = np)")
        left = min(-1.6, lam - 3.2 * lam ** 0.5) if wall else -0.6; u = np.linspace(left, hi + 0.5, 400); gs = np.exp(-(u - lam) ** 2 / (2 * lam)) / np.sqrt(2 * np.pi * lam)
        top = max(max(bi), max(po), gs.max() if wall else 0)
        if wall:
            a.plot(u, gs, "--", color=GRAY, lw=2, label="가우시안 (평균 λ, 분산 λ)")
            m = u <= -0.5; a.fill_between(u[m], 0, gs[m], color=RED, alpha=0.45, lw=0)
            a.axvline(-0.5, color="#444444", lw=4, zorder=5)
            neg = 0.5 * (1 + erf((-0.5 - lam) / sqrt(2 * lam)))
            a.text(-0.35, top * 1.28, f"← 벽 너머 (음수) {100 * neg:.1f}%", fontsize=12.5, color=RED, fontweight="bold", va="center")
        a.set_title(f"칸 {g * g}개:  p = 1/{g * g},  λ = {lam:g}", fontsize=16, fontweight="bold"); a.set_xticks(ks[::2] if hi > 8 else ks)
        if obs is not None:
            v = obs[grids.index(g)]; a.axvline(v, color=GOLD, lw=2, ls=":", zorder=0)
            a.text(v + 0.15, top * 0.75, f"3쪽: {v}발", color="#7a6a3f", fontsize=12, fontweight="bold", zorder=6, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=GOLD, lw=1.2))
        a.set_xlim(left, hi + 0.6); a.set_ylim(0, top * 1.45)
        a.set_xlabel("칸 A 의 폭탄 수 y"); a.set_ylabel("P(y)")
    h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=13)
    fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(O + ("glm_split_wall.png" if wall else "glm_split_dist.png")); plt.close(fig)

def softmax_fig(x, y, W, v=4.9, seed=1):
    """꽃잎 길이 하나로 세 종의 확률 (소프트맥스 회귀)."""
    rng = np.random.default_rng(seed); xs = np.linspace(1, 7, 400); P = D.softmax_p(W, xs); pv = D.softmax_p(W, v)
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    for k in range(3):
        ax.plot(xs, P[:, k], color=IRIS_COL[k], lw=3.5, label=IRIS_NAMES[k])
        m = y == k; ax.scatter(x[m], -0.07 - 0.04 * k + rng.uniform(-0.012, 0.012, m.sum()), s=14, color=IRIS_COL[k], alpha=0.6, edgecolors="none")
    ax.axvline(v, color=GRAY, ls=":")
    ax.annotate(f"{v} cm\nversicolor {pv[1]:.0%}\nvirginica {pv[2]:.0%}", (v, 0.5), (5.25, 0.08), fontsize=14, color=BLUE, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=GRAY))
    ax.set_xlabel("꽃잎 길이 (cm)"); ax.set_ylabel("확률"); ax.set_ylim(-0.17, 1.05); ax.set_yticks([0, 0.5, 1])
    ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.92), fontsize=12)
    fig.tight_layout(); fig.savefig(O + "glm_softmax.png"); plt.close(fig)


def dists_fig(study, chess, iris, line=(38.58, 5.25), chess_at=200, n_near=500, iris_at=4.9):
    """2쪽 데이터 네 개에 분포 맞추기 (glm_types 와 같은 순서). 막대 = 실제 데이터, 검은 선/점 = 같은 평균의 분포."""
    from math import lgamma, exp, log
    fig, ax = plt.subplots(1, 4, figsize=(13, 3.9))
    # 점수: 직선에서 벗어난 정도 ~ 정규
    x, y = study; r = y - (line[0] + line[1] * x); sd = r.std()
    a = ax[0]; a.hist(r, bins=np.arange(-12, 13, 3), density=True, color=GRAY, alpha=0.5, label=f"{len(r)}명")
    u = np.linspace(-13, 13, 300); a.plot(u, np.exp(-u ** 2 / (2 * sd * sd)) / (sd * np.sqrt(2 * np.pi)), color="k", lw=2.5, label="정규")
    a.set_xlabel("점수 − 직선 예측"); a.set_title("점수 → 정규", fontsize=17, fontweight="bold"); a.legend(frameon=False, fontsize=11)
    # 체스: +200 점 근처 n_near 판 ~ 베르누이
    x, y = chess; i = np.argsort(np.abs(x - chess_at), kind="stable")[:n_near]; ph = y[i].mean()
    a = ax[1]; a.bar([0, 1], [1 - ph, ph], color=[RED, BLUE], width=0.5)
    for k, v in enumerate([1 - ph, ph]): a.text(k, v + 0.02, f"{int(round(v * n_near))}판", ha="center", fontsize=13)
    a.set_xticks([0, 1], ["흑 승 0", "백 승 1"]); a.set_ylim(0, 1)
    a.set_xlabel(f"+{chess_at}점 근처 {n_near}판"); a.set_title("체스 → 베르누이", fontsize=17, fontweight="bold")
    # 폭탄: Clarke 576 구역의 폭탄 수 ~ 포아송 (같은 평균)
    cnt = np.array(D.V1_BOMBS); ks = np.arange(len(cnt)); lam = D.V1_MEAN
    pois = np.array([exp(k * log(lam) - lam - lgamma(k + 1)) for k in ks])
    a = ax[2]; a.bar(ks, cnt / cnt.sum(), color=GREEN, alpha=0.6, width=0.7, label=f"{cnt.sum()}구역")
    a.plot(ks, pois, "o-", color="k", lw=2, ms=6, label="포아송")
    a.set_xticks(ks, [str(k) for k in ks[:-1]] + [f"{ks[-1]}+"]); a.set_xlabel("구역의 V-1 수 (Clarke)"); a.set_title("폭탄 → 포아송", fontsize=17, fontweight="bold")
    a.legend(frameon=False, fontsize=11, loc="upper right")
    # 붓꽃: 꽃잎 길이 근처 ~ 범주형
    x, y = iris; m = np.abs(x - iris_at) <= 0.1 + 1e-9; n = np.bincount(y[m], minlength=3)
    a = ax[3]; a.bar(range(3), n / n.sum(), color=IRIS_COL, width=0.5)
    for k, v in enumerate(n): a.text(k, v / n.sum() + 0.02, f"{v}송이", ha="center", fontsize=13)
    a.set_xticks(range(3), IRIS_NAMES); a.set_ylim(0, 1)
    a.set_xlabel(f"꽃잎 {iris_at - 0.1:.1f}~{iris_at + 0.1:.1f} cm ({n.sum()}송이)"); a.set_title("붓꽃 → 범주형", fontsize=17, fontweight="bold")
    for a in ax: a.set_yticks([])
    fig.tight_layout(); fig.savefig(O + "glm_dists.png"); plt.close(fig)
    return sd, ph, lam, n

def pois_pmf_fig(lams=(D.V1_MEAN, 5.0, 30.0)):
    """포아송 모양: λ = 0.93 (런던) · 5 · 30. 점선 = 같은 평균 · 분산 λ 의 가우시안, 빨강 = 가우시안이 0 벽 (y = -0.5) 밖으로 넘어간 부분.
    λ 가 작으면 벽에 밀려 찌그러지고 (포아송), 크면 벽과 멀어져 가우시안과 겹친다."""
    from math import lgamma, exp, log, erf, sqrt
    fig, ax = plt.subplots(1, len(lams), figsize=(13, 3.9))
    for a, lam in zip(ax, lams):
        hi = int(lam + 4 * lam ** 0.5 + 3); lo = max(0, int(lam - 4 * lam ** 0.5)); ks = np.arange(lo, hi + 1)
        pm = [exp(k * log(lam) - lam - lgamma(k + 1)) for k in ks]
        a.bar(ks, pm, width=0.75, color=GREEN, alpha=0.75, label="포아송")
        left = min(lo - 1.5, lam - 3.2 * lam ** 0.5); u = np.linspace(left, hi, 400); g = np.exp(-(u - lam) ** 2 / (2 * lam)) / np.sqrt(2 * np.pi * lam)
        a.plot(u, g, "--", color="k", lw=2, label="가우시안 (평균 λ, 분산 λ)")
        neg = 0.5 * (1 + erf((-0.5 - lam) / sqrt(2 * lam)))
        if lo == 0:
            m = u <= -0.5; a.fill_between(u[m], 0, g[m], color=RED, alpha=0.45, lw=0)
            a.axvline(-0.5, color="#444444", lw=5, zorder=5)
            a.text(-0.5, max(pm) * 1.02, " 0 벽", fontsize=14, fontweight="bold", color="#444444", va="bottom")
            a.text(*((left + 0.1, max(pm) * 0.55) if lam < 2 else (-0.2, max(pm) * 0.72)), f"음수 쪽\n{100 * neg:.1f}%", fontsize=13, color=RED, fontweight="bold")
        else:
            a.text(lo - 1.2, max(pm) * 0.9, "0 벽에서\n멀다", fontsize=13, color="#444444", fontweight="bold")
        a.set_title(f"λ = {lam:g}" + (" (런던)" if lam == D.V1_MEAN else ""), fontsize=17, fontweight="bold")
        a.set_xlabel("개수 y"); a.set_ylabel("P(y)"); a.set_xlim(left, hi + 0.5); a.set_ylim(0, max(pm) * 1.25)
    ax[0].legend(frameon=False, fontsize=11, loc="upper right")
    fig.tight_layout(); fig.savefig(O + "glm_pois_pmf.png"); plt.close(fig)

def split_cells_fig(nb=32, grids=(2, 4, 8), seed=24):
    """같은 폭탄 nb 발을 칸 4 · 16 · 64 개로 쪼갠다. 칸 A (왼쪽 아래 칸) 만 강조: 한 발이 A 에 떨어질 확률 p = 1/칸 수, λ = nb x p."""
    from matplotlib.patches import Rectangle
    rng = np.random.default_rng(seed); P = rng.random((nb, 2)); ys = []
    fig, ax = plt.subplots(1, len(grids), figsize=(13, 4.9))
    for a, g in zip(ax, grids):
        c = 1 / g
        for v in np.linspace(0, 1, g + 1): a.plot([v, v], [0, 1], color="#d97706", lw=1); a.plot([0, 1], [v, v], color="#d97706", lw=1)
        inA = (P[:, 0] < c) & (P[:, 1] < c)
        a.add_patch(Rectangle((0, 0), c, c, fc=BLUE, alpha=0.18, ec=BLUE, lw=3, zorder=1))
        a.scatter(P[~inA, 0], P[~inA, 1], marker="x", s=60, color="#e0211b", lw=2, zorder=3)
        a.scatter(P[inA, 0], P[inA, 1], marker="x", s=110, color=BLUE, lw=3, zorder=4)
        a.text(c / 2, c / 2, "A", ha="center", va="center", fontsize=22 if g < 8 else 13, color=BLUE, fontweight="bold", alpha=0.5, zorder=2)
        a.set_title(f"칸 {g * g}개:  p = 1/{g * g},  λ = {nb}/{g * g} = {nb / g ** 2:g}", fontsize=15, fontweight="bold")
        a.set_xlabel(f"칸 A 에 떨어진 폭탄 y = {inA.sum()}", fontsize=15, color=BLUE); ys.append(int(inA.sum()))
        a.set_xlim(-0.01, 1.01); a.set_ylim(-0.01, 1.01); a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
        for s_ in a.spines.values(): s_.set_visible(False)
    fig.tight_layout(); fig.savefig(O + "glm_split_cells.png"); plt.close(fig)
    return ys

def wall_push_fig(nb=32, cells=64, kmax=3):
    """칸 64개 (λ = 0.5). 왼쪽 = 원래 가우시안 (평균 0.5, 분산 0.5) 곡선, 0 벽 너머 (빨강) 까지.
    오른쪽 = y 마다 가우시안 칸 확률 (회색) + 벽 너머를 0 에 얹은 것 vs 실제 이항 P(y) (파랑)."""
    from math import comb, erf, sqrt
    p = 1 / cells; lam = nb * p; sd = sqrt(lam); F = lambda x: 0.5 * (1 + erf((x - lam) / (sd * sqrt(2))))
    ks = np.arange(kmax + 1); g = np.array([F(k + 0.5) - F(k - 0.5) for k in ks]); neg = F(-0.5)
    bi = np.array([comb(nb, k) * p ** k * (1 - p) ** (nb - k) for k in ks]); w = 0.36
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [1, 1.25]})
    a = ax[0]; u = np.linspace(-2, 3.5, 500); f = np.exp(-(u - lam) ** 2 / (2 * lam)) / np.sqrt(2 * np.pi * lam)
    a.plot(u, f, color="k", lw=2.5); m = u <= -0.5; a.fill_between(u[m], 0, f[m], color=RED, alpha=0.5, lw=0)
    for k in ks:
        mk = (u > k - 0.5) & (u <= k + 0.5); a.fill_between(u[mk], 0, f[mk], color=GRAY, alpha=0.25 + 0.15 * (k % 2), lw=0)
    a.axvline(-0.5, color="#444444", lw=4); a.text(-0.45, f.max() * 1.05, " 0 벽", fontsize=14, fontweight="bold", color="#444444")
    a.text(-1.95, f.max() * 0.45, f"벽 너머\n(음수)\n{100 * neg:.1f}%", fontsize=13, color=RED, fontweight="bold")
    a.set_title("① 원래 가우시안 (평균 0.5, 분산 0.5)", fontsize=15, fontweight="bold"); a.set_xlabel("y"); a.set_ylabel("확률 밀도"); a.set_ylim(0, f.max() * 1.25)
    a = ax[1]; w2 = 0.55
    a.bar(ks, g, width=w2, color=GRAY, alpha=0.55, label="① 을 칸 (y ± 0.5) 으로")
    a.bar([0], [neg], bottom=[g[0]], width=w2, color=RED, alpha=0.6, label=f"벽 너머 {100 * neg:.1f}% 를 0 에 얹음")
    base = g + np.r_[neg, np.zeros(len(ks) - 1)]; res = bi - base
    for k in ks:
        if res[k] > 0.02:
            a.bar([k], [res[k]], bottom=[base[k]], width=w2, fc="white", ec=BLUE, hatch="///", lw=1.5, label="그래도 모자람 (+)" if k == 0 else None)
            a.text(k + w2 / 2 + 0.05, base[k] + res[k] / 2, f"+{res[k]:.2f}", va="center", fontsize=13, color=BLUE, fontweight="bold")
        elif res[k] < -0.02:
            a.bar([k], [-res[k]], bottom=[bi[k]], width=w2, fc="white", ec=RED, hatch="xx", lw=1.5, label="남음 (−)")
            a.text(k + w2 / 2 + 0.05, bi[k] - res[k] / 2, f"{res[k]:.2f}", va="center", fontsize=13, color=RED, fontweight="bold")
        a.plot([k - w2 / 2 - 0.05, k + w2 / 2 + 0.05], [bi[k], bi[k]], color=BLUE, lw=3.5, zorder=6, label="실제 P(y) (이항)" if k == 0 else None)
        if bi[k] > 0.03: a.text(k - w2 / 2 - 0.07, bi[k], f"{bi[k]:.2f}", ha="right", va="center", fontsize=12, color=BLUE, fontweight="bold")
    a.set_title("② 칸으로 나누고 실제 P(y) 와 비교", fontsize=15, fontweight="bold")
    a.set_xticks(ks); a.set_xlabel("칸 A 의 폭탄 수 y  (칸 64개, λ = 0.5)"); a.set_ylabel("P(y)"); a.set_ylim(0, 0.8); a.set_xlim(-0.7, kmax + 0.6)
    a.legend(frameon=False, fontsize=11.5, loc="upper right")
    fig.tight_layout(); fig.savefig(O + "glm_wall_push.png"); plt.close(fig)
    return g.round(3), round(neg, 3), bi.round(3)

def time_split_fig(lam=D.V1_MEAN, ns=(2, 10, 1000), kmax=5):
    """같은 칸 A, 공격 기간을 n 조각으로: 조각마다 칸 A 에 폭탄이 올 확률 p = λ/n. 위 = 기간 막대 (n 조각), 아래 = 이항 P(y) vs 포아송 λ."""
    from math import comb, exp, factorial
    fig = plt.figure(figsize=(13, 4.8)); gsp = fig.add_gridspec(2, len(ns), height_ratios=[1, 5], hspace=0.25)
    ks = np.arange(kmax + 1); po = [lam ** k * exp(-lam) / factorial(k) for k in ks]
    for j, n in enumerate(ns):
        p = lam / n; t = fig.add_subplot(gsp[0, j])
        t.add_patch(plt.Rectangle((0, 0), 1, 1, fc="#eef0fa", ec=BLUE, lw=1.5))
        if n <= 50:
            for v in np.linspace(0, 1, n + 1)[1:-1]: t.plot([v, v], [0, 1], color=BLUE, lw=1.2)
        else:
            for v in np.linspace(0, 1, 201)[1:-1]: t.plot([v, v], [0, 1], color=BLUE, lw=0.4, alpha=0.6)
        t.set_xlim(-0.01, 1.01); t.set_ylim(0, 1); t.axis("off")
        t.set_title(f"게임 프레임 {n:,}번 (n = {n:,})\n한 프레임에 p = {lam:.2f} / {n:,} = {p:.3g}", fontsize=14, fontweight="bold")
        a = fig.add_subplot(gsp[1, j])
        bi = [comb(n, k) * p ** k * (1 - p) ** (n - k) if k <= n else 0 for k in ks]
        a.bar(ks, bi, color=BLUE, alpha=0.55, width=0.7, label="이항 P(y)")
        a.plot(ks, po, "o-", color="k", lw=2, ms=6, label=f"포아송 λ = {lam:.2f}")
        a.set_xticks(ks); a.set_xlabel("칸 A 의 폭탄 수 y"); a.set_ylabel("P(y)"); a.set_ylim(0, 0.62)
        a.text(0.97, 0.95, f"n·p = {n * p:.2f}", transform=a.transAxes, ha="right", va="top", fontsize=14, color=BLUE, fontweight="bold")
        if j == 0: a.legend(frameon=False, fontsize=12, loc="center right")
    fig.savefig(O + "glm_time_split.png", bbox_inches="tight"); plt.close(fig)

def goals_pois2_fig(x, y, dists=(-400, -200, 0, 200, 400), scale=300.0):
    """월드컵: Elo 차이 x 마다 평균 골 곡선 e^z + 그 실력 차의 골 수 분포 (누운 포아송 막대)."""
    from scipy.stats import poisson
    from sklearn.linear_model import PoissonRegressor
    sk = PoissonRegressor(alpha=0, max_iter=3000).fit(x[:, None], y); w0, w1 = sk.intercept_, sk.coef_[0]
    k = np.polyfit(x, y, 1); xs = np.linspace(-620, 620, 300); pm = lambda v: np.exp(w0 + w1 * v)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for x0 in dists:
        lam = pm(x0); ks = np.arange(0, 7)
        ax.barh(ks, poisson.pmf(ks, lam) * scale, left=x0, height=0.5, color=BLUE, alpha=0.35, zorder=2, label="그 실력 차의 분포 (포아송)" if x0 == dists[0] else None)
        ax.plot([x0, x0], [-0.3, 6.3], color=BLUE, lw=1, zorder=2)
        ax.text(x0 + 6, -0.62, f"0골 {100 * poisson.pmf(0, lam):.0f}%", fontsize=10, color=BLUE, fontweight="bold")
    g = []
    for a in range(-600, 600, 100):
        m = (x >= a) & (x < a + 100)
        if m.sum() >= 15: g.append((a + 50, y[m].mean(), m.sum()))
    g = np.array(g); ax.scatter(g[:, 0], g[:, 1], s=12 * np.log2(g[:, 2]) + 10, color="k", zorder=4, label="Elo 100 마다 실제 평균 골")
    ax.plot(xs, pm(xs), color=BLUE, lw=3.5, label="포아송 회귀 $e^{z}$ (평균)")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlim(-620, 620); ax.set_ylim(-0.9, 6.6); ax.set_yticks(range(7))
    ax.set_xlabel("경기 전 실력 차 x (Elo, 내 팀 − 상대)"); ax.set_ylabel("내 팀이 넣은 골 y")
    ax.legend(frameon=False, loc="upper left", fontsize=11, ncol=2)
    fig.tight_layout(); fig.savefig(O + "glm_goals_pois2.png"); plt.close(fig)


def goals_groups_fig(x, y, groups=((-500, -300, "약팀 (−500 ~ −300)"), (-50, 50, "비슷 (−50 ~ +50)"), (300, 500, "강팀 (+300 ~ +500)")), kmax=5):
    """월드컵: 실력 차가 비슷한 경기끼리 골 수 분포. 막대 = 실제 비율, 점 = 같은 평균의 포아송."""
    from scipy.stats import poisson
    fig, ax = plt.subplots(1, len(groups), figsize=(13, 4.0), sharey=True)
    for a, (lo, hi, name) in zip(ax, groups):
        m = (x >= lo) & (x < hi); v = y[m].astype(int); lam = v.mean(); ks = np.arange(kmax + 1)
        c = np.bincount(np.minimum(v, kmax), minlength=kmax + 1)[:kmax + 1] / m.sum()
        po = poisson.pmf(ks, lam); po[-1] = 1 - poisson.cdf(kmax - 1, lam)
        a.bar(ks, c, color=GREEN, alpha=0.6, width=0.65, label=f"실제 {m.sum()}경기-팀")
        a.plot(ks, po, "o-", color="k", lw=2, ms=7, label="포아송 (같은 평균)")
        a.set_title(f"{name}\n평균 {lam:.2f}골 · 분산 {v.var():.2f}", fontsize=14, fontweight="bold")
        a.set_xticks(ks, [str(k) for k in ks[:-1]] + [f"{kmax}+"]); a.set_xlabel("내 팀이 넣은 골 y"); a.set_ylabel("P(y)")
        a.legend(frameon=False, fontsize=11, loc="upper right")
    fig.tight_layout(); fig.savefig(O + "glm_goals_groups.png"); plt.close(fig)


def claims_pois_fig(x, y, dists=(50, 70, 90, 110, 130, 150), scale=17.0):
    """보험: 등급 x 마다 평균 곡선 e^z + 그 등급의 사고 횟수 분포 (누운 포아송 막대) + 80% 범위 띠."""
    from scipy.stats import poisson
    from sklearn.linear_model import PoissonRegressor
    sk = PoissonRegressor(alpha=0, max_iter=3000).fit(x[:, None], y); w0, w1 = sk.intercept_, sk.coef_[0]
    k = np.polyfit(x, y, 1); xs = np.linspace(45, 160, 300); pm = lambda v: np.exp(w0 + w1 * v)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for x0 in dists:
        lam = pm(x0); ks = np.arange(0, 4)
        ax.barh(ks, poisson.pmf(ks, lam) * scale, left=x0, height=0.45, color=BLUE, alpha=0.35, zorder=2, label="그 등급의 분포 (포아송)" if x0 == dists[0] else None)
        ax.plot([x0, x0], [-0.25, 3.25], color=BLUE, lw=1, zorder=3)
        for kk in ks[1:]:
            pk = poisson.pmf(kk, lam)
            if pk > 0.0095: ax.text(x0 + pk * scale + 0.6, kk, f"{100 * pk:.0f}%", va="center", fontsize=10, color=BLUE)
        ax.text(x0 + 0.5, -0.36, f"0번 {100 * poisson.pmf(0, lam):.0f}%", fontsize=10, color=BLUE, fontweight="bold")
    g = []
    for a in range(50, 160, 10):
        m = (x >= a) & (x < a + 10)
        if m.sum() >= 20: g.append((a + 5, y[m].mean(), m.sum()))
    g = np.array(g); ax.scatter(g[:, 0], g[:, 1], s=25 * np.log10(g[:, 2]) + 10, color="k", zorder=4, label="등급 10점마다 실제 평균")
    ax.plot(xs, np.polyval(k, xs), color=GOLD, lw=2, ls="--", label="직선")
    ax.plot(xs, pm(xs), color=BLUE, lw=3.5, label="포아송 회귀 $e^{z}$ (평균)")
    ax.set_xlim(45, 170); ax.set_ylim(-0.5, 3.4); ax.set_yticks(range(4))
    ax.set_xlabel("보너스-말러스 등급 x  (50 = 오래 무사고 · 100 = 처음)"); ax.set_ylabel("1년 사고 청구 횟수 y")
    ax.legend(frameon=False, loc="upper left", fontsize=11, ncol=2)
    fig.tight_layout(); fig.savefig(O + "glm_claims_pois.png"); plt.close(fig)


def claims_groups_fig(x, y, groups=((50, 51, "등급 50"), (95, 106, "등급 95~105"), (130, 160, "등급 130~159")), kmax=3):
    """보험: 등급이 비슷한 운전자끼리 1년 사고 횟수 분포. 막대 = 실제 비율, 점 = 같은 평균의 포아송."""
    from scipy.stats import poisson
    fig, ax = plt.subplots(1, len(groups), figsize=(13, 4.0))
    for a, (lo, hi, name) in zip(ax, groups):
        m = (x >= lo) & (x < hi); v = y[m].astype(int); lam = v.mean(); ks = np.arange(kmax + 1)
        c = np.bincount(np.minimum(v, kmax), minlength=kmax + 1)[:kmax + 1] / m.sum()
        a.bar(ks, c, color=GREEN, alpha=0.6, width=0.65, label=f"실제 {m.sum():,}계약")
        a.plot(ks, poisson.pmf(ks, lam), "o-", color="k", lw=2, ms=7, label="포아송 (같은 평균)")
        for k in ks: a.text(k, c[k] + 0.02, f"{100 * c[k]:.1f}%", ha="center", fontsize=12, color="#1f6b40", fontweight="bold")
        a.set_title(f"{name}:  평균 {lam:.2f} · 분산 {v.var():.2f}", fontsize=15, fontweight="bold")
        a.set_xticks(ks, [str(k) for k in ks[:-1]] + [f"{kmax}+"]); a.set_xlabel("1년 사고 청구 횟수 y"); a.set_ylabel("P(y)"); a.set_ylim(0, 1.08)
        a.legend(frameon=False, fontsize=11, loc="upper right")
    fig.tight_layout(); fig.savefig(O + "glm_claims_groups.png"); plt.close(fig)


def laplace_fig():
    """정규 vs 라플라스: 왼쪽 = 분포 모양 (분산 1 로 맞춤), 오른쪽 = −log p = 손실 (상수 빼고): 오차 제곱 vs 절댓값 오차."""
    u = np.linspace(-4, 4, 400); b = 1 / np.sqrt(2)
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.2))
    a = ax[0]
    a.plot(u, np.exp(-u ** 2 / 2) / np.sqrt(2 * np.pi), color=BLUE, lw=3, label="정규: $e^{-(y-\\mu)^2/2\\sigma^2}$ (둥근 종)")
    a.plot(u, np.exp(-np.abs(u) / b) / (2 * b), color=RED, lw=3, label="라플라스: $e^{-|y-\\mu|/b}$ (뾰족한 텐트)")
    sc = 0.7; a.plot(u, 1 / (np.pi * sc * (1 + (u / sc) ** 2)), color=GREEN, lw=3, ls="--", label="t ($\\nu = 1$): 꼬리가 아주 두꺼움")
    a.set_xlabel("y − μ"); a.set_ylabel("p(y)"); a.set_title("분포 모양", fontsize=15, fontweight="bold"); a.legend(frameon=False, fontsize=11)
    a = ax[1]
    a.plot(u, u ** 2 / 2, color=BLUE, lw=3, label="정규: $\\frac{1}{2}(y-\\hat{y})^2$ (오차 제곱)")
    a.plot(u, np.abs(u), color=RED, lw=3, label="라플라스: $|y-\\hat{y}|$ (절댓값 오차)")
    a.plot(u, np.log(1 + u ** 2), color=GREEN, lw=3, ls="--", label="t: $\\log(1 + (y-\\hat{y})^2)$ (거의 안 커짐)")
    a.annotate("크게 틀린 값 (튀는 값):\n제곱은 훨씬 큰 벌", (3.4, 3.4 ** 2 / 2), (0.3, 4.6), fontsize=12, color=BLUE, arrowprops=dict(arrowstyle="->", color=BLUE))
    a.set_ylim(0, 8); a.set_xlabel("오차 $y-\\hat{y}$"); a.set_ylabel("손실"); a.set_title("손실 = −log p (상수 뺌)", fontsize=15, fontweight="bold"); a.legend(frameon=False, fontsize=11, loc="upper center")
    fig.tight_layout(); fig.savefig(O + "glm_laplace.png"); plt.close(fig)


def clarke_fig(obs=D.V1_BOMBS, exp_=D.CLARKE_EXP):
    """Clarke (1946) 표 그대로: 576 구역의 실제 구역 수 (막대) vs 포아송 λ = 537/576 으로 기대한 구역 수 (점)."""
    ks = np.arange(len(obs)); lab = [str(k) for k in ks[:-1]] + [f"{ks[-1]}+"]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.bar(ks, obs, color="#e8322f", alpha=0.7, width=0.62, label="실제 구역 수")
    ax.plot(ks, exp_, "o-", color="k", lw=2, ms=7, label=f"포아송 λ = {D.V1_MEAN:.2f} 로 기대")
    for k in ks: ax.text(k, obs[k] + 6, str(obs[k]), ha="center", fontsize=14, color="#b01c1a", fontweight="bold")
    ax.set_xticks(ks, lab); ax.set_ylabel("구역 수"); ax.set_xlabel("한 구역 (0.25 km²) 에 떨어진 V-1 수 y"); ax.set_ylim(0, 255)
    ax.legend(frameon=False, fontsize=13)
    fig.tight_layout(); fig.savefig(O + "glm_clarke.png"); plt.close(fig)

def pois_examples_fig(sets, kmax=6):
    """개수 데이터 여러 개: 막대 = 실제 비율, 검은 점 = 같은 평균의 포아송. sets = [(제목, x 라벨, 개수 배열, 평균, 단위)]."""
    from math import lgamma, exp, log
    fig, ax = plt.subplots(1, len(sets), figsize=(4.6 * len(sets), 3.9))
    for a, (title, xl, cnt, lam, unit) in zip(ax, sets):
        cnt = np.asarray(cnt); ks = np.arange(len(cnt)); n = cnt.sum()
        pm = np.array([exp(k * log(lam) - lam - lgamma(k + 1)) for k in ks])
        a.bar(ks, cnt / n, color=GREEN, alpha=0.6, width=0.7, label=f"실제 {n:,}{unit}")
        a.plot(ks, pm, "o-", color="k", lw=2, ms=6, label=f"포아송 λ = {lam:.2f}")
        a.set_xticks(ks); a.set_xlabel(xl); a.set_title(title, fontsize=17, fontweight="bold"); a.set_ylabel("비율 · P(y)")
        a.legend(frameon=False, fontsize=12, loc="upper right")
    fig.tight_layout(); fig.savefig(O + "glm_pois_examples.png"); plt.close(fig)

def pois_origin_fig(poker=D.POKER, kmax=6):
    """포아송의 발명: 포커에서 드문 패를 많은 판에서 센다. 판 수 x 확률 = 1.27 로 같게 → 판은 많고 패는 드물수록 포아송."""
    from math import comb, exp, factorial
    T = comb(52, 5); ks = np.arange(kmax + 1)
    fig, ax = plt.subplots(1, len(poker), figsize=(13, 3.7), sharey=True)
    for a, (name, (c, n)) in zip(ax, poker.items()):
        p = c / T; lam = n * p; po = [lam ** k * exp(-lam) / factorial(k) for k in ks]
        bi = [comb(n, k) * p ** k * (1 - p) ** (n - k) if k <= n else 0 for k in ks]
        a.bar(ks, bi, color=BLUE, alpha=0.55, width=0.7, label="이항 P(y)")
        a.plot(ks, po, "o-", color="k", lw=2, ms=6, label="포아송")
        pct = f"{100 * p:.1f}%" if p > 0.01 else f"{100 * p:.3f}%"
        a.set_title(f"{name}: λ = np = {lam:.2f}\n" + (f"n = {n}, p = {p:.3f}" if p > 0.01 else f"n = {n}, p = {p:.5f}"), fontsize=15, fontweight="bold")
        a.set_xticks(ks); a.set_xlabel(f"{name} 횟수 y"); a.set_ylabel("P(y)"); a.legend(frameon=False, fontsize=12)
    fig.tight_layout(); fig.savefig(O + "glm_pois_origin.png"); plt.close(fig)


def scatter_cells_fig(nx=12, ny=8, lam=2, seed=3, kmax=8):
    """점을 흩뿌리고 칸마다 세기: 제멋대로 (포아송) · 고르게 (좁음) · 뭉침 (넓음). 아래 = 칸별 개수 막대 vs 같은 평균의 포아송."""
    from math import exp, factorial
    rng = np.random.default_rng(seed); N = nx * ny * lam
    rand = np.c_[rng.uniform(0, nx, N), rng.uniform(0, ny, N)]
    gx, gy = np.meshgrid(np.arange(nx * 2) / 2 + 0.25, np.arange(ny) + 0.5)
    reg = np.c_[gx.ravel(), gy.ravel()] + rng.uniform(-0.12, 0.12, (N, 2))
    cen = np.c_[rng.uniform(0.8, nx - 0.8, 8), rng.uniform(0.8, ny - 0.8, 8)]
    clu = np.clip(np.repeat(cen, N // 8, 0) + rng.normal(0, 0.45, (N, 2)), 0.01, [nx - 0.01, ny - 0.01])
    sets = [("제멋대로 (서로 상관없음)", rand, "포아송", "#2a9d5c"), ("고르게 (서로 밀어냄)", reg, "포아송보다 좁다", RED), ("뭉침 (서로 끌어당김)", clu, "포아송보다 넓다", RED)]
    ks = np.arange(kmax + 1); po = [lam ** k * exp(-lam) / factorial(k) for k in ks]
    fig, ax = plt.subplots(2, 3, figsize=(13, 6.6), gridspec_kw={"height_ratios": [1.05, 1]})
    out = []
    for j, (title, P, verdict, col) in enumerate(sets):
        a = ax[0, j]; a.scatter(P[:, 0], P[:, 1], s=7, color="k")
        for v in range(nx + 1): a.axvline(v, color="#cccccc", lw=0.6)
        for v in range(ny + 1): a.axhline(v, color="#cccccc", lw=0.6)
        a.add_patch(plt.Rectangle((2, 5), 1, 1, fill=False, ec="#2a9d5c", lw=2.5))
        a.set_xlim(0, nx); a.set_ylim(0, ny); a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
        for s_ in a.spines.values(): s_.set_visible(True)
        a.set_title(title, fontsize=16, fontweight="bold")
        c = np.histogram2d(P[:, 0], P[:, 1], bins=[nx, ny], range=[[0, nx], [0, ny]])[0].ravel().astype(int)
        b = ax[1, j]; cnt = np.bincount(np.minimum(c, kmax), minlength=kmax + 1) / len(c)
        b.bar(ks, cnt, color=GRAY, alpha=0.6, width=0.7, label="칸별 점 개수")
        b.plot(ks, po, "o-", color="k", lw=2, ms=5, label=f"포아송 λ = {lam}")
        b.set_xticks(ks, [str(k) for k in ks[:-1]] + [f"{kmax}+"]); b.set_yticks([]); b.set_xlabel(f"한 칸의 점 수 (평균 {c.mean():.0f}, 분산 {c.var():.1f})")
        b.set_title(f"→ {verdict}", fontsize=16, fontweight="bold", color=col); b.legend(frameon=False, fontsize=11)
        out.append((round(c.mean(), 2), round(c.var(), 2)))
    fig.tight_layout(); fig.savefig(O + "glm_pois_scatter.png"); plt.close(fig)
    return out

def _merc(lon, lat, z):
    """경위도 → z 단계 타일 픽셀 좌표 (웹 메르카토르)."""
    lat = np.radians(lat); n = 256 * 2 ** z
    return (np.asarray(lon) + 180) / 360 * n, (1 - np.log(np.tan(lat) + 1 / np.cos(lat)) / np.pi) / 2 * n


def basemap(ax, lon0, lon1, lat0, lat1, z=13, style="osm"):
    """OpenStreetMap 타일을 받아 (data/tiles 에 저장) 흑백 · 어둡게 바꿔 붙인다. 좌표는 z 단계 픽셀."""
    import io, urllib.request
    from PIL import Image
    x0, y1 = _merc(lon0, lat0, z); x1, y0 = _merc(lon1, lat1, z)
    tx = range(int(x0 // 256), int(x1 // 256) + 1); ty = range(int(y0 // 256), int(y1 // 256) + 1)
    cache = os.path.join("data", "tiles", style, str(z)); os.makedirs(cache, exist_ok=True)
    big = Image.new("RGB", (256 * len(tx), 256 * len(ty)))
    for i, x in enumerate(tx):
        for j, y in enumerate(ty):
            p = os.path.join(cache, f"{x}_{y}.png")
            if not os.path.exists(p):
                req = urllib.request.Request(f"https://tile.openstreetmap.org/{z}/{x}/{y}.png", headers={"User-Agent": "ksa-ml-course-slides/1.0 (educational, one-off figure)"})
                open(p, "wb").write(urllib.request.urlopen(req, timeout=30).read())
            big.paste(Image.open(p).convert("RGB"), (256 * i, 256 * j))
    from PIL import ImageOps
    from PIL import ImageEnhance; big = ImageEnhance.Color(big).enhance(0.35); big = ImageEnhance.Brightness(big).enhance(1.03)
    ax.imshow(big, extent=(tx[0] * 256, (tx[-1] + 1) * 256, (ty[-1] + 1) * 256, ty[0] * 256), zorder=0)
    ax.set_xlim(x0, x1); ax.set_ylim(y1, y0)


def v1_map_fig(lon, lat, box=D.V1_BOX, cell=D.V1_CELL, z=14):
    """V-1 실제 낙하 지점 (런던 시의회 구역 887발, Shaw 2025) 을 OpenStreetMap 위에. 주황 네모 = 12 x 9 km, 0.5 km 칸 (지도와 나란히)."""
    H, k = D.v1_cells(lon, lat, box, cell); w, h = box; c0, c1 = D.V1_CENTER
    kx, ky = 111320 * np.cos(np.radians(c1)), 110574
    ll = lambda x, y: (c0 + np.asarray(x, float) / kx, c1 + np.asarray(y, float) / ky)
    to_px = lambda x, y: _merc(*ll(x, y), z)
    fig, ax = plt.subplots(figsize=(8.6, 6.8)); fig.patch.set_facecolor("white")
    lo0, la0 = ll(-w / 2 * 1.06, -h / 2 * 1.08); lo1, la1 = ll(w / 2 * 1.06, h / 2 * 1.08)
    basemap(ax, lo0, lo1, la0, la1, z)
    for v in np.arange(-w / 2, w / 2 + 1, cell):
        px, py = to_px([v, v], [-h / 2, h / 2]); ax.plot(px, py, color="#d97706", lw=0.4, alpha=0.6, zorder=2)
    for v in np.arange(-h / 2, h / 2 + 1, cell):
        px, py = to_px([-w / 2, w / 2], [v, v]); ax.plot(px, py, color="#d97706", lw=0.4, alpha=0.6, zorder=2)
    bx, by = to_px([-w / 2, w / 2, w / 2, -w / 2, -w / 2], [-h / 2, -h / 2, h / 2, h / 2, -h / 2]); ax.plot(bx, by, color="#d97706", lw=2.5, zorder=5)
    x, y = D.v1_xy(lon, lat); px, py = _merc(lon, lat, z); inb = (np.abs(x) < w / 2) & (np.abs(y) < h / 2)
    ax.scatter(px[~inb], py[~inb], s=22, marker="x", color="#e0211b", alpha=0.3, linewidths=1.2, zorder=3)
    ax.scatter(px[inb], py[inb], s=34, marker="x", color="#e0211b", linewidths=1.8, zorder=4)
    ii = np.argwhere(H == 2); c = ii[np.argmin(((ii - np.array(H.shape) * [0.6, 0.6]) ** 2).sum(1))]
    cx, cy = -w / 2 + c[0] * cell, -h / 2 + c[1] * cell
    qx, qy = to_px([cx, cx + cell, cx + cell, cx, cx], [cy, cy, cy + cell, cy + cell, cy]); ax.plot(qx, qy, color="#2E3192", lw=4, zorder=6)
    ax.annotate("이 칸: 2발", (qx[2], qy[2]), (qx[2] + 120, qy[2] - 520), color="#2E3192", fontsize=34, fontweight="bold", zorder=7,
                bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#2E3192", lw=3),
                arrowprops=dict(arrowstyle="-|>", color="#2E3192", lw=3, mutation_scale=22))
    ax.text(bx[3] + 20, by[3] + 60, "0.5 km 칸 (0.25 km²)", color="#b45309", fontsize=14, fontweight="bold", zorder=7)
    ax.text(0.995, 0.005, "© OpenStreetMap contributors", transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color="#555555", zorder=8)
    ax.set_xticks([]); ax.set_yticks([])
    for s_ in ax.spines.values(): s_.set_visible(False)
    fig.tight_layout(pad=0.2); fig.savefig(O + "glm_v1_map.png"); plt.close(fig)
    return len(lon), k


def v1_sim_fig(obs=D.V1_BOMBS, cells=D.V1_N, k=D.V1_TOTAL, reps=10000):
    """Clarke 576 구역 실제 개수 vs 포아송 vs 537발을 576구역에 제멋대로 1만 번 (95% 범위). 오른쪽 = 분산/평균 의 시뮬레이션 분포."""
    from math import exp, factorial
    tab = np.array(obs); S = D.v1_sim(k, cells, reps); lam = k / cells; ks = np.arange(len(tab))
    lo, hi = np.percentile(S, 2.5, 0), np.percentile(S, 97.5, 0)
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.3), gridspec_kw={"width_ratios": [1.5, 1]})
    a = ax[0]
    a.bar(ks, tab, color="#e8322f", alpha=0.75, width=0.6, label="실제 (구역 수)")
    a.errorbar(ks + 0.33, (lo + hi) / 2, yerr=(hi - lo) / 2, fmt="none", ecolor=GRAY, elinewidth=6, alpha=0.7, label="제멋대로 1만 번: 95% 범위")
    a.plot(ks, D.CLARKE_EXP, "o", color="k", ms=7, label=f"포아송 λ = {lam:.2f}")
    for j in ks: a.text(j - 0.05, tab[j] + 6, str(tab[j]), ha="center", fontsize=13, color="#b01c1a", fontweight="bold")
    a.set_xticks(ks, [str(j) for j in ks[:-1]] + [f"{ks[-1]}+"]); a.set_xlabel("한 구역에 떨어진 폭탄 수"); a.set_ylabel("구역 수"); a.legend(frameon=False, fontsize=12)
    h = np.repeat(ks, tab); h[h == ks[-1]] = 7; r = h.var() / h.mean()
    rng = np.random.default_rng(1); R = []
    for _ in range(reps):
        c = np.bincount(rng.integers(0, cells, k), minlength=cells); R.append(c.var() / c.mean())
    R = np.array(R)
    b = ax[1]; b.hist(R, bins=40, color=GRAY, alpha=0.6); b.axvline(r, color="#e8322f", lw=3)
    b.text(r + 0.01, b.get_ylim()[1] * 0.85, f"실제 {r:.2f}", color="#b01c1a", fontsize=14, fontweight="bold")
    b.set_xlabel("분산 ÷ 평균 (제멋대로면 1 근처)"); b.set_yticks([]); b.set_title("제멋대로 1만 번의 분산 ÷ 평균", fontsize=14)
    fig.tight_layout(); fig.savefig(O + "glm_v1_sim.png"); plt.close(fig)
    return lo, hi, round(r, 3), np.percentile(R, [2.5, 97.5]).round(3)

if __name__ == "__main__":
    st, ch, ir = D.study(), D.chess(), D.iris()
    print("dists", dists_fig(st, ch, ir))
    vl, va = D.v1_lonlat(); bd, by, _, _ = D.bomb_cells(vl, va); k = np.polyfit(bd, by, 1)
    wp = D.fit_glm(bd, by, np.exp, lr=0.05, steps=20000, shift=6, w0=np.log(by.mean()))
    bomb_scatter_fig(bd, by); print("gd", bomb_gd_fig(bd, by)); print("link", bomb_link_fig(vl, va)); dart_fig(); bomb_line_fig(bd, by, k); bomb_pois_fig(bd, by, k, wp); bomb_map_fig(vl, va); laplace_fig(); claims_groups_fig(*D.claims()); claims_pois_fig(*D.claims()); goals_pois2_fig(*D.goals()); goals_groups_fig(*D.goals()); obs = split_cells_fig(); split_dist_fig(obs=obs, wall=False); split_dist_fig(obs=obs); print("wall", wall_push_fig()); time_split_fig()
    W = D.fit_softmax(*ir); softmax_fig(*ir, W); pois_pmf_fig()
    pois_examples_fig([("런던: 구역에 떨어진 폭탄", "0.25 km² 구역의 V-1 수", D.V1_BOMBS, D.V1_MEAN, "구역"),
                       ("기병대: 말에 차여 숨진 병사", "한 부대 · 한 해의 사망자", D.HORSE_KICKS, D.HORSE_MEAN, "부대-년")])
    print("v1 map", v1_map_fig(vl, va)); print("v1 sim", v1_sim_fig()); clarke_fig()
    pois_origin_fig(); print("scatter", scatter_cells_fig())
    print("figs ok", wp.round(4))
