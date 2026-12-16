"""蓄音キリコ：若草色のサイドポニー＋片目隠しの斜め前髪、赤褐色の瞳、エスキモー風のファー付きコート。"""

import numpy as np

from ..body import ARM_ANGLE, Character, Head, SIDES, arm_dir, finish, joints
from ..builder import Model
from ..textures import TextureSet
from ..geom import MeshData, catmull, ellipsoid, loft, norm, ring, smoothstep, torus, tube, TAU
from .. import parts, physics
from ..shoes import Last

SUIT = (0.13, 0.13, 0.16)
COAT = (0.66, 0.52, 0.38)  # 公式の絵の明るい黄土色
FUR = (0.95, 0.88, 0.74)
GLOVE = (0.42, 0.20, 0.13)
HAIR = (0.34, 0.66, 0.30)  # 公式の立ち絵の髪（色相 110° 前後・彩度 0.5 の緑。影は深緑から青緑、明るい所に黄緑の筆）
TIP = (0.30, 0.74, 0.72)
BOW = (0.42, 0.20, 0.13)  # 焦げた錆び茶（色相 12° 前後。pixiv の絵の画素は 8〜12°・明るさ 0.27〜0.36、立ち絵は 15° でやや明るい）。暗い赤だとえんじ色に見える


def _noise(x, scale, seed, octaves=3):
    """なめらかで繰り返さない凹凸（-1..1 程度）。x は長さ、scale はおおよその山の間隔。"""
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    out = np.zeros_like(x)
    for o in range(octaves):
        f = TAU / scale * (1.0 + o * 0.83) * rng.uniform(0.85, 1.15)
        out += np.sin(x * f + rng.uniform(0, TAU)) / (1 + o)
    return out / 1.8


def fur(path, r, closed=False, seed=0, n=20, rv=None, side=None):
    """ファーの縁：毛足のふくらみがやさしく揺らぐ太い管。
    rv を渡すと断面を楕円にする（side 方向が r、直交方向が rv）。"""
    path = np.asarray(path, float)
    pts = np.vstack([path, path[:1]]) if closed else path
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    t = np.concatenate([[0], np.cumsum(seg)])
    rng = np.random.default_rng(seed)
    if closed:  # 継ぎ目でずれないよう、一周でちょうど繰り返す凹凸にする
        k = max(3, int(round(t[-1] / (r * 3.0))))
        x = t[:-1] / t[-1] * TAU
        bump = 1 + 0.06 * (np.sin(x * k + rng.uniform(0, TAU)) + 0.6 * np.sin(x * (k + 3) + rng.uniform(0, TAU))
                           + 0.4 * np.sin(x * (2 * k - 1) + rng.uniform(0, TAU))) / 2.0
        taper = 1.0
    else:
        bump = 1 + 0.06 * _noise(t, r * 3.0, seed)
        taper = 0.45 + 0.55 * np.clip(np.minimum(t, t[-1] - t) / (r * 2.2), 0, 1)  # 端は自然に丸く細める
    rr = r * bump * taper
    p1, p2 = rng.uniform(0, TAU, 2)
    return tube(path, rr, None if rv is None else rr * (rv / r), n=n, side=side, cap0=not closed, cap1=not closed,
                closed=closed, rmod=lambda a: 1 + 0.03 * np.sin(a * 5 + p1) + 0.02 * np.sin(a * 8 + p2))


def _smooth(y, k=5):
    """1 次元の値をならす（端は伸ばす）。"""
    pad = np.pad(y, k, mode="edge")
    w = np.exp(-np.linspace(-2, 2, 2 * k + 1) ** 2)
    return np.convolve(pad, w / w.sum(), mode="same")[k:-k]


def a_skirt(y0, y1, r1_scale, pleats, depth, seed, n=240, steps=18, r0_scale=1.05, margin=0.012):
    """一重の A ラインプリーツスカート。中腹で棚のように膨らまない滑らかな円錐シルエット。"""
    rng = np.random.default_rng(seed)
    rx0, rz0, cz0 = parts.torso_r(y0, r0_scale)
    ys = np.linspace(y0, y1, steps)
    sx, sz, cz = [], [], []
    for y in ys:
        t = (y0 - y) / (y0 - y1)
        x0 = rx0 + (rx0 * r1_scale - rx0) * (t ** 0.92)
        z0 = rz0 + (rx0 * r1_scale * 0.88 - rz0) * (t ** 0.92)
        c = cz0 + 0.008 * t
        x1, z1 = parts.clear_legs(y, x0, z0, c, margin=margin)
        sx.append(x1); sz.append(z1); cz.append(c)

    def ease(v):
        raw = np.maximum.accumulate(np.array(v))
        sm = _smooth(raw, 4)
        return np.maximum.accumulate(raw[0] + (sm - sm[0]))
    sx, sz = ease(sx), ease(sz)
    a = np.arange(n) / n * TAU
    ph = a * pleats / 2 + 0.18 * np.sin(a * 3 + rng.uniform(0, TAU))
    amp = 1 + 0.25 * np.sin(a * 2 + rng.uniform(0, TAU)) * np.sin(a * 5 + rng.uniform(0, TAU))
    rings, centers = [], []
    for k, y in enumerate(ys):
        t = k / (steps - 1)
        r = 1 + depth * (t ** 0.82) * amp * np.abs(np.sin(ph))
        ctr = np.array([0, y, cz[k]])
        pts = ctr + np.stack([sx[k] * r * np.cos(a), np.zeros(n), sz[k] * r * np.sin(a)], 1)
        pts[:, 1] -= 0.0025 * t * np.cos(2 * a)
        rings.append(pts)
        centers.append(ctr)
    return loft(rings, cap0=True, centers=centers)


def puff_sleeve(s, t0, t1, seed, nt=72, na=72):
    """滑らかにふくらむランタン袖。ひじから下へボリュームを持たせ、手首のファー袖口へ柔らかく絞る。"""
    rng = np.random.default_rng(seed)
    j = joints(s)
    d = arm_dir(s)
    u = np.array([0, 0, 1.0])
    v = np.array([s * np.sin(ARM_ANGLE), np.cos(ARM_ANGLE), 0])
    tt = np.linspace(0, 1, nt)
    a = np.linspace(0, TAU, na, endpoint=False)
    prof = _smooth(np.interp(tt, [0, 0.12, 0.42, 0.68, 0.84, 0.94, 1.0],
                             [0.036, 0.043, 0.052, 0.058, 0.055, 0.043, 0.033]), 4)
    sag = _smooth(np.interp(tt, [0, 0.25, 0.72, 0.92, 1.0], [0.0, 0.002, 0.009, 0.006, 0.0]), 4)
    T, A = np.meshgrid(tt, a, indexing="ij")
    ph0, ph1 = rng.uniform(0, TAU, 2)
    # 袖の下側・ひじ内側にゆるやかな布のたるみを入れ、ギザギザなへこみを作らない
    fold = 0.028 * np.sin(np.pi * T) ** 1.3 * (np.sin(A * 2 + ph0) + 0.5 * np.cos(A * 3 + ph1))
    # 袖口の手前を柔らかく寄せる縦ひだ
    gather = np.clip((T - 0.78) / 0.19, 0, 1) ** 1.6 + 0.25 * np.clip((0.12 - T) / 0.12, 0, 1)
    pl = np.abs(np.sin(A * 6.0 + 0.4 * np.sin(A * 2 + ph0)))
    disp = fold + gather * (0.075 * pl - 0.035)
    rings, centers = [], []
    for i, t in enumerate(tt):
        c = j["腕"] + d * (t0 + (t1 - t0) * t) - v * sag[i]
        r = prof[i] * (1 + disp[i])
        rings.append(c + np.outer(np.cos(a) * r, u) + np.outer(np.sin(a) * r, v))
        centers.append(c)
    return loft(rings, cap0=True, cap1=True, centers=centers)


def build(out_dir):
    m = Model("蓄音キリコ", "Chikune Kiriko", "蓄音キリコ（非公式・二次創作モデル）", 158)
    c = Character(m, tex=TextureSet(out_dir), hair_color=HAIR, skin_color=(0.86, 0.58, 0.36), eye_color=(0.66, 0.24, 0.12), bust=0.95,
                  mouth=dict(rx=0.0092, ry=0.0033, smile=0.55, open_bottom=1.12),
                  eye=dict(rx=0.016, ry=0.0125, top=0.88, iris=0.70, iris_h=1.05, iris_y=-0.06, iris_in=0.05))
    m.material("suit", "インナー", SUIT, toon=0)
    m.material("coat", "コート", COAT, double=True, toon=1)
    m.material("fur", "ファー", FUR, toon=1, shadow_color=(0.90, 0.80, 0.66))  # 影も明るい生成り（既定の影色だと髪の下の襟がコートと同じ茶色に沈む）
    m.material("glove", "手袋", GLOVE, toon=0)
    m.material("skirt", "スカート", COAT, double=True, toon=1)
    m.material("sole", "靴底", (0.26, 0.17, 0.11), toon=0)
    m.material("stitch", "縫い目", (0.36, 0.25, 0.16), toon=0, edge=False)
    m.material("welt_gold", "靴の線", (0.88, 0.72, 0.26), toon=0, edge=False)
    c.hair_material("hair", "髪", HAIR, flecks=[(0.10, 0.30, 0.16), (0.12, 0.40, 0.38), (0.66, 0.90, 0.28)])
    c.hair_material("tip", "毛先", TIP)
    m.material("bow", "リボン", BOW, toon=0)

    c.build_body(torso_bands=[(1.0, "suit")], leg_bands=[(1.0, "suit")], arm_bands=[(-1.0, "suit")],
                 neck_mat="suit", hand_mat="glove")
    c.build_face(closed_mouth_color=(0.40, 0.11, 0.12), brow_color=(0.24, 0.18, 0.12),
                 brow_dy=0.02, brow_tilt=0.08, brow_thick=1.08)

    torso = c.skin_torso()
    # ---- エスキモー風ショートジャケット（公式立ち絵）：
    # ・襟元のVの開き（タートルネックがのぞく）から胸元で前が合わさり、裾へ向かってハの字に開く
    # ・見頃や裾・前合わせに原画にないわたは付けず、すっきりしたスエード生地にする ----
    rng = np.random.default_rng(5)

    def front_gap(y):
        # 上は V ネック (20°)、胸全体 y=0.76..0.71 は前が合わさり (2°..4°)、裾 y=0.645 へ向かいハの字に開く (24°)
        return np.radians(np.interp(y, [0.645, 0.690, 0.720, 0.760, 0.790, 0.818], [24.0, 12.0, 3.5, 2.2, 11.0, 20.0]))

    folds = []
    for _ in range(7):
        ak = rng.uniform(-np.radians(40), np.radians(220))
        front = np.exp(-(np.angle(np.exp(1j * (ak + np.pi / 2))) / 0.9) ** 2)
        folds.append((ak, rng.uniform(0.73, 0.79), rng.uniform(0.016, 0.030) * (1 - 0.65 * front), rng.uniform(0.18, 0.32)))

    def fold_at(a, y):
        f = np.zeros_like(a)
        for ak, ys0, dep, w in folds:
            t = smoothstep(ys0, 0.645, y)
            da = np.angle(np.exp(1j * (a - ak)))
            f += dep * t ** 1.3 * np.exp(-(da / (w * (0.45 + 0.75 * t))) ** 2)
        return f

    def coat_ring(y, n=150):
        g = float(front_gap(y))
        a = np.linspace(-np.pi / 2 + g, 1.5 * np.pi - g, n)
        off_out = 0.0095 + 0.0115 * smoothstep(0.80, 0.645, y)
        off_in = 0.0040 + 0.0055 * smoothstep(0.80, 0.645, y)
        outer = c.torso_ring_point(y, a, offset=off_out)
        inner = c.torso_ring_point(y, a, offset=off_in)
        cz = parts.torso_r(y)[2]
        radial = outer - np.array([0.0, y, cz])
        radial[:, 1] = 0.0
        rl = np.linalg.norm(radial, axis=1, keepdims=True) + 1e-8
        disp = (fold_at(a, y) - 0.006 * smoothstep(0.78, 0.65, y))[:, None] * 0.055
        outer = outer + (radial / rl) * disp
        return outer, inner, a

    def hem_lift(a):
        return -0.05 * fold_at(a, 0.645) + 0.0016 * _noise(a, 1.3, 11)

    # コートの上端は肩の上の線（0.82〜0.83）を越えて首の付け根まで覆う（肩を水平に張らせたので、0.818 で止めると肩のインナーがのぞく）
    ys = np.concatenate([np.linspace(0.829, 0.820, 6), np.linspace(0.818, 0.645, 46)])  # そこから首まではファーの襟が覆う
    rings, in_rings, ctrs = [], [], []
    for y in ys:
        r, ri, a = coat_ring(y)
        if y < 0.68:
            hl = hem_lift(a) * smoothstep(0.68, 0.645, y)
            r[:, 1] += hl
            ri[:, 1] += hl
        # 肩の上はほぼ水平なので、横へずらすだけでは肩の面から浮かない。上へも持ち上げる
        lift = smoothstep(0.808, 0.824, y)
        r[:, 1] += 0.0055 * lift
        ri[:, 1] += 0.0030 * lift
        cz = parts.torso_r(y)[2]
        rings.append(r)
        in_rings.append(ri)
        ctrs.append(np.array([0.0, y, cz]))
    m.add("coat", loft(rings, closed=False, centers=ctrs), torso)
    lining = loft(in_rings, closed=False, centers=ctrs)
    m.add("coat", MeshData(lining[0], lining[1][:, ::-1], lining.uv), torso)
    hem_ctr = np.array([0.0, ys[-1] + 0.05, ctrs[-1][2]])
    m.add("coat", loft([rings[-1], in_rings[-1]], closed=False, centers=[hem_ctr, hem_ctr]), torso)

    # 襟（公式の立ち絵）：首のまわりに立ち上がる厚いファーの襟。首の後ろから首の横を回り、コートの前の縁に沿って
    # 胸の真ん中の合わせ目まで V 字に下りる。襟は首に沿わせる（胴の輪郭に沿わせると、肩先まで広がって
    # 肩から下がる平たい折り返しに見える）。前は胸の面に乗せ、合わせ目へ向かって細くする
    half = [np.array([0.000, 0.851, 0.041]), np.array([0.020, 0.850, 0.036]), np.array([0.033, 0.848, 0.021]),
            np.array([0.0375, 0.845, 0.006]), np.array([0.0375, 0.839, -0.006])]  # 首の横から前へは丸く回す（角が立つとシャツの襟先に見える）
    for x, yc, off in [(0.0345, 0.829, 0.012), (0.029, 0.812, 0.0135), (0.021, 0.788, 0.0135), (0.011, 0.764, 0.0125),
                       (0.0035, 0.750, 0.011)]:
        half.append(c.torso_point_xy(x, yc, sg=-1, offset=off))
    v_path_pts = catmull(np.array([q * [-1, 1, 1] for q in half[:0:-1]] + half), 10)
    col_skin = m.skin_vertical("首", "上半身2", 0.835, 0.760)
    m.add("fur", fur(v_path_pts, 0.0185, rv=0.0140, side=np.array([0, 1.0, 0]), seed=1, n=24), col_skin)

    # ---- スカート（一重のプリーツスカート＋腰にファー 1 段） ----
    sk = physics.skirt(c, 0.590, 0.476, 1.66)
    m.add("skirt", a_skirt(0.588, 0.476, 1.56, pleats=20, depth=0.075, seed=12, r0_scale=1.05, margin=0.012), sk)
    wrx, wrz, wcz = parts.torso_r(0.588, 1.06)
    m.add("fur", fur(ring([0, 0.588, wcz], [1, 0, 0], [0, 0, 1], wrx + 0.005, wrz + 0.005, 120), 0.010, closed=True, seed=6),
          m.skin_fixed("下半身"))

    for jp, en, s in SIDES:
        arm = c.skin_arm(jp)
        m.add("coat", puff_sleeve(s, -0.012, 0.252, seed=21 if s > 0 else 34), arm)
        ribs = np.interp(np.linspace(0, 1, 14), [0, 0.15, 0.85, 1], [0.0128, 0.0158, 0.0140, 0.0108])
        m.add("glove", parts.sleeve(s, 0.222, 0.284, ribs, n=64, rmod=lambda a: 1 + 0.045 * np.sin(a * 18)), arm)
        cuff = [parts.arm_point(s, 0.255) + v for v in
                ring([0, 0, 0], *_perp(parts.arm_point(s, 1.0) - parts.arm_point(s, 0.0)), 0.034, 0.034, 72)]
        m.add("fur", fur(cuff, 0.014, closed=True, seed=7 if s > 0 else 8), arm)
        # ブーツ：左右のファーが中央でぶつからない太さに整え、かかとも甲へ切れ目なく接続する
        leg = c.skin_leg(jp)
        m.add("coat", parts.leg_tube(s, 0.100, 0.016, lambda t: 1.72 + 0.28 * (t ** 1.2), steps=20, n=56,
                                     rmod=lambda a: 1 + 0.014 * np.sin(a * 5), cap0=True, cap1=False), leg)
        top = parts.leg_at(0.100, s)[1]
        m.add("fur", fur(ring(top, [1, 0, 0], [0, 0, 1], 0.036, 0.036, 90), 0.012, closed=True, seed=9 if s > 0 else 10), leg)
        ank = m.skin_fixed(jp + "足首")
        L = Last(s, wide=1.36, high=1.18, long=1.14, round_toe=1.65, lift=0.0085)
        m.add("coat", L.foot(n=56), ank)
        m.add("sole", L.sole(thick=0.0085, welt=0.0030, heel=0.0), ank)
        ts = np.linspace(0.46, 0.90, 26)
        ph = 1.05 * np.sqrt(np.clip(1 - ((ts - 0.46) / 0.44) ** 2, 0, 1))
        seam = np.vstack([L.line(ts, np.pi / 2 + ph, 0.0005), L.line(ts[::-1], np.pi / 2 - ph[::-1], 0.0005)])
        m.add("stitch", tube(seam, 0.0010, n=8, cap0=True, cap1=True), ank)
        tt = np.concatenate([[0.0], np.linspace(0.02, 0.98, 40), [1.0], np.linspace(0.98, 0.02, 40)])
        aa = np.concatenate([[-0.40], np.full(40, -0.40), [np.pi + 0.40], np.full(40, np.pi + 0.40)])
        welt = L.line(tt, aa, 0.0008)
        m.add("welt_gold", tube(welt, 0.0011, n=8, closed=True), ank)

    hair(c)
    finish(m)
    return m


def _perp(d):
    """向き d に直交する 2 本の単位ベクトル。"""
    d = np.asarray(d, float) / np.linalg.norm(d)
    ref = np.array([0, 0, 1.0]) if abs(d[2]) < 0.9 else np.array([1.0, 0, 0])
    u = np.cross(d, ref)
    u /= np.linalg.norm(u)
    return u, np.cross(d, u)


def _even(path, n):
    """点列を弧長で n 点に打ち直す（束の幅や厚みを長さの割合で決めるため）。"""
    path = np.asarray(path, float)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    ts = np.linspace(0, s[-1], n)
    return np.stack([np.interp(ts, s, path[:, k]) for k in range(3)], 1)


def _skin_dist(hd, y, o, th):
    """高さ y の頭の肌の輪を、軸の点 o から水平に向き th（0 が正面、+ が左）へ測った距離。"""
    phis = np.linspace(-np.pi, np.pi, 361)
    P = hd.surface(np.full(phis.shape, (y - hd.y0) / hd.H), phis)
    ang = np.arctan2(P[:, 0] - o[0], o[2] - P[:, 2])
    k = np.argsort(ang)
    return float(np.interp(th, ang[k], np.hypot(P[:, 0] - o[0], P[:, 2] - o[2])[k], period=TAU))


# 髪の面（頭の大きさに対する倍率）。前髪・横髪・後ろ髪・地肌の面で共通。
# pixiv の絵の髪は頭のまわりにふくらんで上が丸い。頭に沿わせた細い面だと、てっぺんが尖った細い輪郭になった
HAIR_SC = (1.20, 1.05, 1.12)


def _hang(c, th, y_end, gap=0.0020, lift=1.035, slope=0.22, top=1.05, n=56, drift=0.0, emerge=None, root_th=None, drift_pow=2.0, settle=0.5):
    """前髪・横髪の芯：頭の上から髪の面（楕円体）に沿って下り、額から下はまっすぐ垂らして y_end まで下ろす。
    楕円体に沿ったまま下ろすと目より下で面が内へ回り込んで顔に刺さる。顔の面に沿わせると、眉の上で出て目のくぼみで入り、
    頬でまた出る波になって額に段ができる。そこで、下へ行くほど内へ寄れるのは slope の傾きまでとし（髪は垂れ下がる）、
    顔の面（＋ gap）より内へは入れない。根もと（仰角 top）は地肌の面の内から出し、頭頂を 1 枚のなめらかな面に残す。
    drift は垂らす所で水平の向きを毛先までにずらす量（横髪の毛先をあごへ寄せ、ボブのように顔を包む）。
    emerge を渡すと、その仰角までは地肌の面の内に沈め、そこから下で面の上へ出す（頭頂を束の畝のないなめらかな丸に残す）。
    root_th を渡すと、根もと（仰角 top）をその向きの分け目に置き、地肌の面の顔の開口の上（仰角 settle）までに th へ流す（横分けの前髪）。
    開口の上で束が th に届いていないと、分け目から扇に開ききらない束の間に、こめかみの肌がのぞく。
    そこから下は drift と同じ傾きで斜めに流し続ける（開口の上で真下へ折れると、額の所で束がくの字に曲がる）。
    drift_pow は垂らす所のずれの付き方（2 は毛先で急に曲がる、1 は全体が同じ傾きで斜めに流れる）。"""
    hc, hr = c.hair_surface(HAIR_SC)
    # 楕円体を Head.dir(th) で伸ばした点は、水平の向きが th から少しずれる。垂らす所もその向き（thp）にそろえないと、
    # つなぎ目で束が横へ跳んで額に横線が出る
    lean = 0.0 if root_th is None else 0.8 * drift  # 開口の上から赤道までに流す量
    drift = drift - lean
    th_eq = th + lean
    q = np.array([np.sin(th_eq) * hr[0], -np.cos(th_eq) * hr[2]])
    r_eq, thp = float(np.hypot(*q)), float(np.arctan2(q[0], -q[1]))
    e0 = top if emerge is None else emerge
    def ang(p):
        if root_th is None:
            return th
        x = np.clip((p - settle) / (top - settle), 0, 1)
        return th + (root_th - th) * x ** 1.3 + lean * (1 - min(p, settle) / settle)
    pts = [hc + Head.dir(ang(p), p) * hr * (0.996 + (lift - 0.996) * smoothstep(e0, 0.0, p))
           for p in np.linspace(top, 0.0, 16)]
    ys = np.linspace(hc[1], y_end, 40)
    rho = r_eq * lift
    for y0, y in zip(ys[:-1], ys[1:]):
        e = r_eq * lift * np.sqrt(max(0.0, 1 - ((y - hc[1]) / hr[1]) ** 2))
        ti = thp + drift * ((hc[1] - y) / (hc[1] - y_end)) ** drift_pow
        rho = max(e, rho - slope * (y0 - y), _skin_dist(c.head, y, hc, ti) + gap)
        pts.append(np.array([hc[0] + rho * np.sin(ti), y, hc[2] - rho * np.cos(ti)]))
    return _even(catmull(np.array(pts), 200), n), thp


def _lock(c, th, y_end, half, thick=0.0026, root_extra=0.008, close=(0.80, 0.93), corner=0.08, tip=0.40, **kw):
    """切りそろえた四角い束（熊手の歯）。根もとはとなりと重ね、毛先の 1 割ほどだけすき間を開ける。
    角だけ少し丸め、毛先は薄くする（厚いまま切ると丸い筒の端に見える）。"""
    path, thp = _hang(c, th, y_end, **kw)
    n = len(path)
    t = np.linspace(0, 1, n)
    w = half * (1 - corner * np.clip((t - 0.93) / 0.07, 0, 1) ** 1.5) + root_extra * (1 - smoothstep(close[0], close[1], t))
    # strand は毛先の厚みを 0.28 倍まで絞る。それを tip 倍で止める
    shrink = 1.0 - 0.72 * np.clip((t - 0.65) / 0.35, 0.0, 1.0) ** 1.5
    want = 1.0 - (1 - tip) * np.clip((t - 0.65) / 0.35, 0.0, 1.0) ** 1.5
    # 頭の上（地肌の面に重なる所）は薄くし、額から下の垂れる所だけ厚みを出す。上まで厚いと頭頂に束の筋が畝のように並ぶ
    want = want * (0.15 + 0.85 * smoothstep(0.30, 0.62, t))
    hc, _ = c.hair_surface(HAIR_SC)
    ang = np.arctan2(path[:, 0] - hc[0], hc[2] - path[:, 2])  # 芯の点ごとの水平の向き（drift のない束では thp のまま）
    sides = np.stack([np.cos(ang), np.zeros(n), np.sin(ang)], 1)
    c.strand(path, w, thick * want / shrink, sides, "hair", blunt=True, wrap=hc)


def _point_lock(c, th, y_end, half, thick=0.0022, root_extra=0.006, close=(0.70, 0.86), taper=0.020, tip=0.35, **kw):
    """先の尖った束（pixiv の絵の前髪）。根もとはとなりと重ね、毛先から taper の長さで細く尖らせる。
    割合でなく毛先からの長さで絞る（割合だと長い束ほど目の高さから細くなり、隠した目がすき間からのぞく）。"""
    path, thp = _hang(c, th, y_end, **kw)
    n = len(path)
    t = np.linspace(0, 1, n)
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    rem = np.concatenate([np.cumsum(seg[::-1])[::-1], [0.0]])  # 毛先までの長さ
    w = half * np.clip(rem / taper, 0, 1) ** 0.85 + root_extra * (1 - smoothstep(close[0], close[1], t))
    # 根もとも細く絞る（幅のまま地肌の面から出すと、出る所の縁が頭頂に段のぎざぎざとして並ぶ）
    w = np.maximum(w * (0.06 + 0.94 * smoothstep(0.0, 0.30, t)), 0.0003)
    shrink = 1.0 - 0.72 * np.clip((t - 0.65) / 0.35, 0.0, 1.0) ** 1.5
    want = 1.0 - (1 - tip) * np.clip((t - 0.65) / 0.35, 0.0, 1.0) ** 1.5
    want = want * (0.15 + 0.85 * smoothstep(0.30, 0.62, t))  # 頭の上は薄く（厚いと頭頂に畝が並ぶ）
    hc, _ = c.hair_surface(HAIR_SC)
    ang = np.arctan2(path[:, 0] - hc[0], hc[2] - path[:, 2])
    sides = np.stack([np.cos(ang), np.zeros(n), np.sin(ang)], 1)
    c.strand(path, w, thick * want / shrink, sides, "hair", wrap=hc)


def hair(c):
    """公式サイトの設定「ポニーテール（髪飾りはリボン）（前髪は熊手斜めぱっつん）」と公式の立ち絵に合わせる。
    ・前髪は先の尖った束が右へ流れ、左目の上は眉の高さ、右目の上は鼻から口の高さまで下りて目を隠す（pixiv の絵）
    ・顔の両脇は耳の前の横髪があごの少し上まで下がり、顔を丸く包む（外へ広げない）
    ・後ろ髪は右の耳の後ろの低い所へ集めて結び、焦げ茶のファー付きの筒を通して外へ張り出してから肩の外へ垂らす。毛先は水色
    ・大きなリボンは後頭部の真ん中に結び、輪が頭の両脇から張り出す"""
    m = c.m
    hd = m.skin_fixed("頭")
    hc, hr = c.hair_surface(HAIR_SC)

    def keep(d):
        hole = (np.abs(d[:, 0]) / 0.87) ** 4 + (np.clip(d[:, 1] + 0.40, 0, None) / 0.88) ** 4 < 1
        face = (d[:, 2] < -0.22) & hole
        # 後頭部の下は下のうなじの面に任せる（楕円体のまま下ろすと、うなじで髪の殻が首から浮き、下から中の肌が見える）
        back = (d[:, 2] > 0.30) & (d[:, 1] < -0.12)
        # 左（見える目の側）の耳のまわりは開け、耳を横髪と後ろ髪の間からのぞかせる（公式の立ち絵）
        ear = (d[:, 0] > 0.75) & (d[:, 2] > 0.0) & (d[:, 2] < 0.45) & (d[:, 1] < -0.14)
        return ~face & (d[:, 1] > -0.40) & ~back & ~ear
    c.hair_cap("hair", keep=keep, scale=HAIR_SC)
    # うなじの面：後頭部の髪の面から下へ、頭の肌に寄せながらうなじの生えぎわまで閉じる
    rings, ctrs = [], []
    ths = np.pi + np.linspace(-1.20, 1.20, 97)
    y_top = hc[1] - 0.004
    for v in np.linspace(0.0, 1.0, 26):
        ring_pts = []
        for th in ths:
            y_n = 0.874 + 0.016 * smoothstep(0.55, 1.20, abs(th - np.pi))  # 生えぎわ：真ん中が低い
            y = y_top + (y_n - y_top) * v
            r_th = 1.0 / np.sqrt((np.sin(th) / hr[0]) ** 2 + (np.cos(th) / hr[2]) ** 2)
            e = 0.997 * r_th * np.sqrt(max(0.0, 1 - ((y - hc[1]) / hr[1]) ** 2))
            f = _skin_dist(c.head, y, hc, th) + 0.0045
            w = smoothstep(0.05, 0.95, v)
            rho = max((1 - w) * e + w * f, f)
            ring_pts.append([hc[0] + rho * np.sin(th), y, hc[2] - rho * np.cos(th)])
        rings.append(np.array(ring_pts))
        ctrs.append(np.array([hc[0], rings[-1][:, 1].mean(), hc[2]]))
    m.add("hair", loft(rings, closed=False, centers=ctrs), hd)

    # 前髪（pixiv の絵）：左の上の分け目から、幅の広い先の尖った束が右（隠れた目の側）へ 30° ほど斜めに流れる。
    # (額での向き, 毛先の高さ, 半幅, 流れ, 尖らせる長さ)。見える左目の上は眉の高さで短く切り、眉間の束は目頭の高さ、
    # 右目の上の束は鼻の高さまで下りて目を隠す。右の外の束は毛先を顔の内へ寄せて頬を包む。
    # 四角い歯を並べた熊手の形にすると溝の並ぶモップ、てっぺんから真下へ垂らすと分け目のないすだれに見えた
    # 束を頭の上で地肌の面に沈めて額の上から出すと、てっぺんに縁のぎざぎざな禿げた丸が出た。根もとは頭頂から出す
    for th, y_end, half, drift, taper in [(0.74, 0.926, 0.0100, -0.06, 0.012), (0.46, 0.927, 0.0120, -0.14, 0.012),
                                          (0.16, 0.911, 0.0125, -0.30, 0.016),
                                          (-0.12, 0.886, 0.0140, -0.32, 0.015), (-0.45, 0.884, 0.0140, -0.28, 0.015),
                                          (-0.80, 0.889, 0.0125, -0.10, 0.018), (-1.05, 0.884, 0.0100, 0.10, 0.018)]:
        # 根もとは左の分け目に置くが、右の外の束ほど分け目の後ろの方から出す（横の回り込みを 0.8 までにする）。
        # みな同じ一点から出すと、右の束は頭の上を真横に渡ってから折れて下り、右の上に段の付いた折り目が出た
        _point_lock(c, th, y_end, half, thick=0.0017, drift=drift, taper=taper, root_th=min(0.75, th + 0.8), top=1.15, drift_pow=1.0)
    # 見える目の上を横切る細い束（pixiv の絵では 2〜3 本が目にかかる）。太い束の上に重ね、目尻寄りでまぶたの上まで下ろす（瞳の真ん中を切らない）
    for th, y_end, half, drift in [(0.70, 0.913, 0.0040, -0.08), (0.88, 0.917, 0.0034, -0.04)]:
        _point_lock(c, th, y_end, half, thick=0.0010, root_extra=0.0, drift=drift, taper=0.016, root_th=0.75, top=1.15,
                    drift_pow=1.0, lift=1.050)
    # 耳の前の横髪：目尻の外から頬にかかり、毛先はあごへ寄せて顔を包む（まっすぐ垂らすと外へ広がる幕に見える）。
    # 見える目の側の前の束は細く、こめかみから頬に沿ってあごまで下り、毛先は内へ尖る。その後ろの束は耳の下で切り、耳をのぞかせる
    for th, half, y_end, drift in [(0.97, 0.0105, 0.862, -0.45), (1.22, 0.0100, 0.899, -0.20),
                                   (-1.24, 0.0105, 0.868, 0.20), (-1.42, 0.0085, 0.875, 0.10)]:
        _point_lock(c, th, y_end, half, thick=0.0030, root_extra=0.007, close=(0.84, 0.95), drift=drift, slope=0.45, taper=0.022)
    # アホ毛：頭のてっぺんの少し前から立ち上がり、右へ弧を描いて毛先が下を向く（pixiv の絵）
    top = hc + np.array([0.0, hr[1], 0.0])
    ah = catmull(np.array([top + [0.002, -0.004, -0.010], top + [0.000, 0.007, -0.012], top + [-0.008, 0.016, -0.012],
                           top + [-0.020, 0.019, -0.010], top + [-0.030, 0.014, -0.008], top + [-0.035, 0.006, -0.006]]), 60)
    ah = _even(ah, 40)
    ta = np.linspace(0, 1, len(ah))
    c.strand(ah, 0.0015 * (1 - ta ** 1.4) + 0.0003, 0.0012, np.tile([0.0, 0.0, 1.0], (len(ah), 1)), "hair", skin=hd)

    # 後ろ髪：頭頂から後頭部に沿って下り、右の耳の後ろの低い所（結び目）へ集まる。
    # 上は髪の面（楕円体）を通り、下へ行くほど頭の肌に寄せる（楕円体のまま下ろすと、うなじで髪の殻が首から浮いて中の肌が見える）
    tie_th, tie_y = -2.15, 0.910  # 耳の後ろ（正面から頭に隠れる）
    tt = tie_th + TAU  # 後ろを回って右へ
    tie_r = _skin_dist(c.head, tie_y, hc, tie_th) + 0.0065
    tie = np.array([hc[0] + tie_r * np.sin(tie_th), tie_y, hc[2] - tie_r * np.cos(tie_th)])
    y_top = hc[1] + hr[1] * np.sin(1.28)
    for th0 in [1.95, 2.25, 2.55, 2.85, 3.15, 3.45, 3.78, 4.14, 4.40]:  # 左は耳の後ろから（耳を覆わない）
        y_low = 0.873 + 0.010 * abs(np.cos((th0 - np.pi) * 0.9))  # 真ん中ほど低く（うなじの生えぎわ）
        s = np.linspace(0, 1, 60)
        th = th0 + (tt - th0) * smoothstep(0.35, 1.0, s) ** 1.2
        y = np.interp(s, [0.0, 0.45, 0.80, 1.0], [y_top, hc[1] - 0.004, y_low + 0.002, tie_y])
        y = np.convolve(np.pad(y, 6, mode="edge"), np.ones(13) / 13, mode="valid")
        y[0] = y_top
        pts = []
        for si, thi, yi in zip(s, th, y):
            r_th = 1.0 / np.sqrt((np.sin(thi) / hr[0]) ** 2 + (np.cos(thi) / hr[2]) ** 2)
            e = r_th * np.sqrt(max(0.0, 1 - ((yi - hc[1]) / hr[1]) ** 2))
            e *= 0.985 + 0.030 * smoothstep(0.0, 0.35, si)  # 根もとは地肌の面の内から出す（頭頂に束の筋が並ばない）
            f = _skin_dist(c.head, yi, hc, thi)
            bl = smoothstep(0.40, 0.85, si)
            rho = max((1 - bl) * e + bl * (f + 0.0068), f + 0.0060)
            pts.append([hc[0] + rho * np.sin(thi), yi, hc[2] - rho * np.cos(thi)])
        path = _even(np.array(pts), 60)
        w = 0.0215 * (1 - 0.50 * smoothstep(0.60, 1.0, s))
        sides = np.stack([np.cos(th), np.zeros_like(th), np.sin(th)], 1)
        # 頭頂の根もとは薄く（厚いと頭の上が畝の並ぶメロンに見える）
        c.strand(path, w, 0.0046 * (0.25 + 0.75 * smoothstep(0.12, 0.45, s)), sides, "hair", skin=hd, wrap=hc)

    # 結び目：リボンと同じ茶の細い輪で結ぶ。尾は耳の後ろから首の横をなでて肩の後ろへ斜めに流れ、胸の高さで終わる。
    # 横から見て頭に近い所から外へ少しずつ離れ、毛先は外へはねる（pixiv の絵）。
    # 結び目から横へ水平に張り出すと取っ手、太く丸い管にするとソーセージに見えた。束は横に平たい帯にする。
    # （公式の立ち絵で顔の横の後ろに見えるファーの付いた茶色の筒は、コートのフードの縁。髪の結び目ではない）
    axis = catmull([tie, [-0.059, 0.880, 0.047], [-0.065, 0.846, 0.057], [-0.075, 0.813, 0.064], [-0.095, 0.781, 0.069],
                    [-0.119, 0.751, 0.073], [-0.139, 0.723, 0.075], [-0.152, 0.698, 0.075]], 160)
    axis = _even(axis, 90)
    d0 = norm(axis[3] - axis[0])
    m.add("bow", tube([tie - d0 * 0.002, tie + d0 * 0.008], [0.0074, 0.0076], n=28, cap0=True, cap1=True), hd)
    chain = c.hair_chain(axis, 0.885, 4, 0.022)
    n = len(axis)
    s = np.linspace(0, 1, n)
    tg = norm(np.gradient(axis, axis=0))
    lat = norm(np.stack([tg[:, 1], -tg[:, 0], np.zeros(n)], 1))  # 正面から見て束の幅の向き（流れに直交）
    lat *= np.sign(lat[:, :1] @ np.array([[-1.0]]))  # 外（-x）向きにそろえる
    dep = norm(np.cross(tg, lat))
    # 束の幅：結び目で細く締め、出てすぐふくらみ、肩の上から扇に開く（頭の幅の 0.5 ほど）。厚みは幅の 4 割ほど（平たい帯）
    bund = np.interp(s, [0.0, 0.06, 0.20, 0.50, 0.80, 1.0], [0.0035, 0.0075, 0.0140, 0.0200, 0.0255, 0.0275])
    rng = np.random.default_rng(31)
    # 束は 2 本ずつ 6 つの房にまとめ、房ごとに長さとはねを変える（そろえると毛先が平らな刷毛、筋が等間隔の管に見えた）
    clen = [1.0, 0.84, 0.93, 0.76, 0.96, 0.86]
    cflick = [0.020, 0.008, 0.015, -0.004, 0.024, 0.010]
    for k in range(12):
        cl, side = divmod(k, 2)
        ac = cl / 6 * TAU + 0.3 + 0.5 * s  # 房はゆるくねじれて流れる
        a = ac + (side - 0.5) * 0.36
        conv = 0.65 * smoothstep(0.68, 1.0, s)  # 毛先は房ごとに寄って尖る
        spread = 1 + 0.40 * smoothstep(0.65, 1.0, s)
        ca = np.cos(a) * (1 - conv) + np.cos(ac) * conv
        sa = np.sin(a) * (1 - conv) + np.sin(ac) * conv
        wave = 0.0028 * np.sin(TAU * (1.3 * s + cl / 6)) * smoothstep(0.15, 0.5, s)  # 房ごとにゆるく波打つ（まっすぐな筋が等間隔に並ぶと箒に見えた）
        off = (bund * spread * ca + wave)[:, None] * lat + (0.38 * bund * spread * sa)[:, None] * dep
        off += np.outer(smoothstep(0.60, 1.0, s) ** 1.6 * cflick[cl], lat[-1]) + np.outer(smoothstep(0.62, 1.0, s) * rng.uniform(-1, 1) * 0.004, dep[-1])
        path = (axis + off)[: max(8, int(n * (clen[cl] - 0.03 * side)))]
        m_ = len(path)
        w = np.interp(s[:m_], [0, 0.06, 0.20, 0.45, 0.80, 1.0], [0.0040, 0.0058, 0.0110, 0.0140, 0.0140, 0.005])
        w[-max(3, m_ // 4):] *= np.linspace(1.0, 0.12, max(3, m_ // 4))  # 毛先は尖らせる
        sides = -np.sin(a)[:m_, None] * lat[:m_] + 0.38 * np.cos(a)[:m_, None] * dep[:m_]
        sides /= np.linalg.norm(sides, axis=1, keepdims=True)
        mats = ["tip" if p[1] < 0.765 else "hair" for p in path]  # 下半分は水色（公式の立ち絵）
        c.strand(path, w, 0.0040 * np.interp(s[:m_], [0, 0.06, 0.12, 1], [0.45, 0.55, 1.0, 1.0]), sides, mats, skin=chain)

    # 大きなリボン：頭の上の後ろ（頭の中心から 35° ほど上）で結び、頭の丸みに合わせて上を前へ倒す。
    # 前から見ると、輪が頭のてっぺんの両脇から猫の耳のように立ち上がる（pixiv の絵。後頭部の真ん中に結ぶと、前から耳当てに見えた）。
    # 輪は 1 本の帯を折り返した中空の輪にする（中の詰まった板にすると、後ろから平たい板、前から耳当てやねずみの耳に見える）。
    # 結び目は帯を巻いた樽の形、その下に細い垂れを 2 本
    ky, pitch = 0.976, 0.18
    kz = hc[2] + hr[2] * np.cos(np.arcsin((ky - hc[1]) / hr[1])) + 0.021  # 輪の前の面が後ろ髪の束から離れるだけ後ろに置く（髪をふくらませた分も下げる）
    knot = np.array([0.0, ky, kz])
    for sg in (1, -1):
        m.add("bow", _bow_tail(knot, sg), hd)
        m.add("bow", _bow_loop(knot, sg, length=0.080, h_end=0.098, h_knot=0.030, depth=0.011, wrap=0.05, tilt=0.0, bend=0.006, pitch=pitch), hd)
    m.add("bow", _bow_knot(knot + [0, 0, 0.002], pitch=pitch), hd)


def _bow_frame(sg, wrap, tilt, pitch=0.0):
    """リボンの片側の向き：ax は外へ（tilt だけ上へ）、upv は帯の幅の向き（上）、f は輪の面の向き（後ろ、wrap だけ外へ、pitch だけ上へ）。"""
    f = np.array([sg * np.sin(wrap) * np.cos(pitch), np.sin(pitch), np.cos(wrap) * np.cos(pitch)])
    side = np.cross([0, 1.0, 0], f)
    side /= np.linalg.norm(side)
    up = np.cross(f, side)
    ax = side * sg * np.cos(tilt) + up * np.sin(tilt)
    return ax, np.cross(f, ax) * sg, f


def _ribbon(center, wdir, ndir, half, off, t):
    """帯の断面（薄い角の丸い長方形）の点の列。center から幅の向き wdir に ±half、面の向き ndir に off（幅の位置ごと）だけずらし、
    厚み t の表と裏を一周する。"""
    k = len(off)
    sv = np.linspace(-1, 1, k)
    outer = center + np.outer(sv * half, wdir) + np.outer(off + t / 2, ndir)
    inner = center + np.outer(sv[::-1] * half, wdir) + np.outer(off[::-1] - t / 2, ndir)
    return np.vstack([outer, inner])


def _bow_loop(knot, sg, length, h_end, h_knot, depth, wrap, tilt, t=0.0016, bend=0.024, pitch=0.0):
    """リボンの片側の輪。1 本の帯が結び目から後ろの面を外へ伸び、外の端で丸く折り返して前の面を結び目へ戻る中空の輪。
    帯の幅（縦）は結び目でつまんで細く、外へ扇に広がる。帯の真ん中は外へふくらみ（輪がふくらむ）、縁は内へ巻く。
    結び目の近くは布が寄って波打つ。上から見ると輪の口が開いている。
    輪は外ほど前へ bend だけ曲げて頭の丸みに沿わせる（平らなまま張り出すと、斜め後ろから大きな板に見える）。
    縁の線は中ほどで内へくぼませ（蝶の羽）、外の角は少し丸める（まっすぐな台形だと蝶ネクタイの板に見える）。
    輪は短く背を高くする（長いと前から耳当て、後ろから頭の倍の幅の板に見える）。"""
    ax, upv, f = _bow_frame(sg, wrap, tilt, pitch)
    # 上から見た輪の形（x は外へ、z は後ろへ）：後ろの面 → 外の端の折り返し（半円） → 前の面。前の面は頭に寄るので平たくする
    xa = length - depth
    xs = np.linspace(0.0, xa, 60)
    d = depth * (xs / xa) ** 0.75
    kf = 0.15 + 0.85 * (xs / xa) ** 2.5
    cap = np.array([[xa + depth * np.sin(q), depth * np.cos(q)] for q in np.linspace(0, np.pi, 26)[1:-1]])
    plan = np.vstack([np.stack([xs, d], 1), cap, np.stack([xs[::-1], -(d * kf)[::-1]], 1)])
    plan = _even(np.column_stack([plan, np.zeros(len(plan))]), 140)[:, :2]
    plan[:, 1] -= bend * (plan[:, 0] / length) ** 2
    tg = np.gradient(plan, axis=0)
    nrm = np.stack([-tg[:, 1], tg[:, 0]], 1)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    k = 21
    sv = np.linspace(-1, 1, k)
    rings, ctrs = [], []
    for (x, z), (nx, nz) in zip(plan, nrm):
        q = x / length
        qq = min(q, 1.0)
        half = 0.5 * (h_knot + (h_end - h_knot) * smoothstep(0.0, 0.55, qq) ** 0.8) - 0.03 * h_end * np.sin(np.pi * qq)
        half *= 1 - 0.03 * np.clip((x - xa) / depth, 0, 1) ** 2  # 外の角は少し丸める（丸めすぎると前からねずみの耳に見える。公式の輪は外の縁がまっすぐ）
        # 帯の真ん中は外へふくらみ（後ろの面で輪の高さの 2 割）、縁は内へ巻く。前の面（頭の側）は控えめ
        bulge = depth * 0.75 * smoothstep(0.05, 0.45, q) * (1 - sv ** 2) * (1.0 if nz > 0 else 0.20)
        gather = 0.0014 * np.sin(2.5 * np.pi * (sv + 1)) * (1 - smoothstep(0.0, 0.45, q))
        c = knot + x * ax + z * f
        rings.append(_ribbon(c, upv, nx * ax + nz * f, half, bulge + gather, t))
        ctrs.append(c)
    return loft(rings, closed=True, centers=ctrs)


def _bow_knot(c, w=0.013, h=0.016, d=0.014, pitch=0.0):
    """結び目：輪の根もとを巻く帯。横に丸くふくらんだ樽の形で、後ろの面に布の寄る縦の筋が 2 本（角張った箱だと貼った板に見える）。"""
    a = np.linspace(0, TAU, 56, endpoint=False)
    cy = np.sign(np.sin(a)) * np.abs(np.sin(a)) ** 0.9
    cz = np.sign(np.cos(a)) * np.abs(np.cos(a)) ** 0.9
    rings, ctrs = [], []
    for xn in np.linspace(-1, 1, 25):
        r = np.clip(1 - np.abs(xn) ** 4, 0, 1) ** 0.35 * (1 - 0.12 * xn ** 2)
        fold = 1 - 0.12 * (np.exp(-((xn - 0.35) / 0.16) ** 2) + np.exp(-((xn + 0.40) / 0.16) ** 2))
        zz = r * d * cz * np.where(cz > 0, fold, 1.0)
        yy, zr = r * h * cy, zz
        yy, zr = yy * np.cos(pitch) - zr * np.sin(pitch), yy * np.sin(pitch) + zr * np.cos(pitch)  # 頭の丸みに合わせて上を前へ倒す
        pts = c + np.column_stack([np.full(len(a), xn * w), yy, zr])
        rings.append(pts)
        ctrs.append(c + [xn * w, 0, 0])
    return loft(rings, closed=True, centers=ctrs)


def _bow_tail(knot, sg, length=0.048, w0=0.011, w1=0.019, splay=0.20, t=0.0016):
    """結び目の下から垂れる短い帯。外へ少し開いて下がり、毛先は燕尾（V 字）に切る。帯はゆるくねじれ、下ほど頭へ寄る。
    2 本は根もとから少し離して、先の間にすき間を残す（開きが大きく太いと 1 枚の三角に見え、前から顎の横にのぞく）。"""
    down = np.array([sg * np.sin(splay), -np.cos(splay), 0.0])
    wd0 = np.array([np.cos(splay), sg * np.sin(splay), 0.0])
    k = 15
    sv = np.linspace(-1, 1, k)
    cut = 1 - 0.16 * (1 - np.abs(sv))  # 燕尾：幅の真ん中ほど短い
    rings, ctrs = [], []
    for u in np.linspace(0, 1, 40):
        ul = u * cut  # 幅の位置ごとの長さの割合
        base = knot + [sg * 0.005, -0.004, 0.004]
        pos = base[None, :] + np.outer(ul * length, down) + np.outer(-0.010 * ul ** 2 + 0.003 * np.sin(np.pi * ul), [0, 0, 1.0])
        tw = 0.30 * np.sin(np.pi * u) * sg  # ゆるいねじれ
        wdir = wd0 * np.cos(tw) + np.array([0, 0, 1.0]) * np.sin(tw)
        ndir = np.cross(wdir, down) * sg
        half = 0.5 * (w0 + (w1 - w0) * smoothstep(0.0, 0.6, u))
        outer = pos + np.outer(sv * half, wdir) + ndir * t / 2
        inner = (pos + np.outer(sv * half, wdir) - ndir * t / 2)[::-1]
        rings.append(np.vstack([outer, inner]))
        ctrs.append(pos.mean(0))
    return loft(rings, closed=True, cap0=True, cap1=True, centers=ctrs)
