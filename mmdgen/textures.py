"""Pillow で描くテクスチャ：目・口・鼻・へそ・髪・トゥーン・スフィア。モデルと同じフォルダの tex/ に書き出す。"""

import os

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from . import face as _face

S = 4  # 描いてから縮小してアンチエイリアスをかける倍率


def _rgb(c, a=255):
    return tuple(int(max(0, min(1, x)) * 255) for x in c) + (int(a),)


def _mix(a, b, t):
    return tuple(np.asarray(a, float) * (1 - t) + np.asarray(b, float) * t)


# ---- 目の形：白目・瞳・まつ毛が同じ輪郭を共有する ----
# 座標 (A, B) は目の板の上の位置。A は rx 単位で目頭 -1 → 目尻 +1、B は ry 単位で上が +。
# 白目の板は A, B とも ±1、絵の輪郭はその 92%（measure.py が見える目の端をそう数える）。
# 既製モデル（Tda式ミク系・美少女モデル）の目は丸ではなく、上が広く下が狭い丸みのある台形：
# 上の縁はゆるい弧で、目尻の角は少し下がる（上がるとつり目できつく見える）。外側の縁はそこからほぼ縦に下り、
# 下の縁は丸く回って目頭へ上がる。目頭は丸く、上の縁より低い所で閉じる。
# 縦に長い目で外側の縁を斜めに長く取ると、白目も瞳もしずく形にゆがむので、外側は縦に短く丸めて下ろす。
# 横:縦はおよそ 1.2:1（rx/ry と合わせて決める）。同じ点を 2 回置いた所は角として残る（_chaikin が角を丸めきらない）。
EYE_CTRL = [(-0.95, -0.12), (-0.86, 0.38), (-0.62, 0.74), (-0.28, 0.93), (0.12, 0.99), (0.50, 0.95), (0.80, 0.80), (0.93, 0.62),
            (0.93, 0.62), (0.94, 0.20), (0.86, -0.22), (0.66, -0.56), (0.32, -0.72), (-0.08, -0.74),
            (-0.48, -0.66), (-0.76, -0.50), (-0.92, -0.32), (-0.95, -0.12)]
EYE_CORNER = (0.93, 0.62)  # 目尻の上の角（まつ毛がいちばん太い所）


def _chaikin(p, it=4):
    """端点を動かさない角切り。目頭（始点＝終点）だけ尖ったまま残る。"""
    p = np.asarray(p, float)
    for _ in range(it):
        q = np.empty((2 * len(p) - 2, 2))
        q[0::2] = 0.75 * p[:-1] + 0.25 * p[1:]
        q[1::2] = 0.25 * p[:-1] + 0.75 * p[1:]
        p = np.vstack([p[:1], q, p[-1:]])
    return p


def eye_outline():
    return _chaikin(EYE_CTRL)


def eye_top_arc(k):
    """上まつ毛の通り道：目頭の上寄りの縁から上のアーチを通り、目尻の角を少し回って自然に抜ける。
    目頭の縦の縁まで回り込ませないことで、目頭に黒い壁が出るのを防ぐ。"""
    o = eye_outline()
    # 上側の縁（目頭の下端をスキップし、上の丸みの立ち上がり付近 B>=0.16 から開始）
    top_start = int(np.argmax((o[:, 0] < -0.5) & (o[:, 1] >= 0.16)))
    end = int(np.argmax((o[:, 0] > 0.5) & (o[:, 1] <= -0.12)))  # 目尻の角を回って、外の縁を少し下りた所まで
    if end <= top_start:
        end = len(o) // 2
    arc = o[top_start:end + 1]
    return arc


def _offset(arc, th, k, smooth=0):
    """arc を外側（目の外）へ th だけずらした線。th は ry 単位、A は k=rx/ry 倍して実寸で法線を取る。
    smooth > 0 で向きを前後 smooth 点でならす（目尻の角でずらした線が折れてギザギザになるのを防ぐ）。"""
    P = arc * [k, 1.0]
    t = np.gradient(P, axis=0)
    if smooth:
        t /= np.linalg.norm(t, axis=1, keepdims=True)
        ker = np.ones(2 * smooth + 1) / (2 * smooth + 1)
        t = np.stack([np.convolve(np.pad(t[:, i], smooth, mode="edge"), ker, mode="valid") for i in (0, 1)], 1)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    nrm = np.stack([-t[:, 1], t[:, 0]], 1)
    return (P + nrm * np.asarray(th)[:, None]) / [k, 1.0]


def _to_px(ext, n):
    A0, A1, B0, B1 = ext
    return lambda pts: [((a - A0) / (A1 - A0) * (n - 1), (B1 - b) / (B1 - B0) * (n - 1)) for a, b in pts]


def _mask(poly_px, n):
    img = Image.new("L", (n, n), 0)
    ImageDraw.Draw(img).polygon(poly_px, fill=255)
    return np.asarray(img, float) / 255


class TextureSet:
    def __init__(self, out_dir):
        self.dir = os.path.join(out_dir, "tex")
        os.makedirs(self.dir, exist_ok=True)

    def save(self, img, name):
        img.save(os.path.join(self.dir, name))
        return "tex\\" + name

    # ---- トゥーン（上が光、下が影。境目をなめらかにつなぐ正方形テクスチャ） ----
    def toon(self, name, shadow):
        h = 32
        y = np.linspace(0, 1, h)
        t = np.clip((y - 0.44) / 0.16, 0, 1)
        t = t * t * (3 - 2 * t)
        col = np.outer(1 - t, [1, 1, 1]) + np.outer(t, shadow)
        img = np.repeat((col * 255).astype(np.uint8)[:, None, :], h, axis=1)
        return self.save(Image.fromarray(img, "RGB"), name)

    # ---- 塗りの帯（bake.py が UV の v で影色〜地色を選ぶ） ----
    def ramp(self, name, base, shadow=None):
        from .bake import ramp
        col = (ramp(base, shadow) * 255).astype(np.uint8)
        return self.save(Image.fromarray(np.repeat(col[:, None, :], 8, axis=1), "RGB"), name)

    # ---- 髪のつや（加算スフィア：上寄りに天使の輪） ----
    def hair_sphere(self, name="hair_sphere.png", strength=0.30):
        # つやは控えめにする。強いと明るい髪色が白く飛び、顔の横の束が肌の色に見えて目尻を切り取ったように見える
        n = 256
        y, x = np.mgrid[0:n, 0:n] / (n - 1) * 2 - 1
        r = np.sqrt(x * x + y * y)
        band = np.exp(-((r - 0.60) / 0.085) ** 2) * np.clip(-y + 0.12, 0, 1) ** 0.8
        v = (band * strength * 255).astype(np.uint8)
        return self.save(Image.fromarray(np.stack([v, v, v], -1), "RGB"), name)

    # ---- 髪（横は束に沿った繊細な筋、縦は塗りの帯：上が影、下が地色。bake.py が v を決める） ----
    def hair(self, name, base, tip=None, tip_from=0.72, flecks=None):
        from .bake import ramp
        w = 256
        rng = np.random.default_rng(len(name) + 11)
        u = np.linspace(0, 1, w)
        stripe = np.zeros(w)
        for _ in range(42):
            c, s, a = rng.uniform(0, 1), rng.uniform(0.003, 0.016), rng.uniform(-0.10, 0.13)
            stripe += a * np.exp(-((u - c) / s) ** 2)
        edge_darken = 1.0 - 0.06 * (2 * u - 1) ** 4
        base = np.asarray(base, float)
        lum = float(base @ [0.3, 0.59, 0.11])
        col = ramp(base, np.clip(base * 0.62 + (base - lum) * 0.25, 0, 1) * np.array([0.92, 0.88, 1.0]))
        img = col[:, None, :] * ((1 + stripe) * edge_darken)[None, :, None]
        if flecks:
            # 別の色の筋：束の幅のところどころに、やわらかい帯で色を混ぜる（影の所でも色みが残るよう帯の明るさを掛ける）
            # 色ごとに 1 本、太くやわらかい帯にする（v は焼き込んだ明るさなので、帯は幅の向き u だけで置く）。
            # 細く濃い筋を何本も入れると、細い束が並ぶ前髪で色の縞が等間隔に並んで見える。
            # 暗い色を太く入れると、束の片側が深緑・青緑に沈み、筆で塗った影のむらに見える
            shade = (col @ [0.3, 0.59, 0.11] / max(float(base @ [0.3, 0.59, 0.11]), 1e-6))[:, None, None]
            for k in range(len(flecks)):
                fc = np.asarray(flecks[k], float)
                c0, sw, a = rng.uniform(0.08, 0.92), rng.uniform(0.05, 0.09), rng.uniform(0.55, 0.72)
                wgt = (a * np.exp(-((u - c0) / sw) ** 2))[None, :, None]
                img = img * (1 - wgt) + fc[None, None, :] * np.clip(shade, 0.55, 1.1) * wgt
        return self.save(Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8), "RGB"), name)

    # ---- 目：白目、瞳、まつ毛の 3 枚（既製MMDモデル・立ち絵の形状・配色に準拠） ----
    def eye_white(self, ext, k, name="eye_white.png"):
        """白目：共通の輪郭を塗りつぶす。上はまつ毛の落ち影で青みの灰色、下の縁だけ淡く締める。
        内側の白目は瞳が目頭の際まで寄るので、ここでは形だけ用意すれば細い筋しか見えない。"""
        n = 256 * S
        to_px = _to_px(ext, n)
        m = _mask(to_px(eye_outline()), n)
        # 各列の白目の上端からの深さ（上まつ毛の影）と下端までの近さ
        rows = np.arange(n)[:, None]
        inside = m > 0.5
        top = np.where(inside.any(0), inside.argmax(0), n)[None, :]
        bot = np.where(inside.any(0), n - 1 - inside[::-1].argmax(0), 0)[None, :]
        px = (n - 1) / (ext[3] - ext[2])  # ry 1 つぶんの画素数
        depth, near_bot = (rows - top) / px, (bot - rows) / px
        # 真っ白にせず、上は淡い桃紫（まつ毛の影）から下へ白っぽくなるグラデーション（既製の萌えキャラの白目）
        # 既製モデルの白目は下 2/3 がほぼ真っ白で、上まつ毛の下だけに影が落ちる（全体が灰色だと目が濁って見える）
        shade = np.clip(1 - depth / 0.85, 0, 1) ** 1.3 * _face.get("white_shade")
        col = np.array([0.995, 0.985, 0.99]) * (1 - shade[..., None]) + np.array([0.80, 0.76, 0.88]) * shade[..., None]
        edge = np.clip(1 - near_bot / 0.10, 0, 1) ** 2 * 0.12
        col = col * (1 - edge[..., None]) + np.array([0.70, 0.66, 0.70]) * edge[..., None]
        img = Image.fromarray((np.dstack([np.clip(col, 0, 1), m]) * 255).astype(np.uint8), "RGBA")
        return self.save(img.resize((256, 256), Image.LANCZOS), name)

    def iris(self, name, color, ext, k):
        """瞳：既製の萌えキャラ（音街ウナ公式モデル）の塗り方。どこも真っ黒・真っ白にせず、ぼかした柔らかい塗りにする。
        外周は暗い紫寄りの太い縁、上はまぶたの影で暗く、下へ元の色から明るい色・淡い黄色へ抜ける。
        瞳孔は大きめの暗い楕円で少し上寄り。小さな光の粒を 2 つ。左上の白い光はぼかさずに上に描く。
        正面を向いたときの白目の輪郭で切り抜き、目頭の外の肌に瞳がはみ出さないようにする。"""
        n = 256 * S
        color = np.asarray(color, float)
        tint = np.array([0.27, 0.18, 0.37])                          # 影に混ぜる紫
        rim_col = np.clip(color * 0.30 * 0.5 + tint * 0.5, 0, 1)
        dark = np.clip(color * 0.45 * 0.6 + tint * 0.4, 0, 1)
        mid = np.clip(color, 0, 1)
        light = np.clip(color * 0.45 + 0.55, 0, 1)
        glow = np.array([0.98, 0.96, 0.80])                          # 下の淡い黄色
        pupil_col = np.clip(color * 0.22 * 0.5 + tint * 0.5 * 0.8, 0, 1)
        y, x = np.mgrid[0:n, 0:n] / (n - 1)
        dx, dy = (x - 0.50) / 0.47, (y - 0.50) / 0.47
        r = np.sqrt(dx * dx + dy * dy)

        def blend(col, c2, t):
            t = np.clip(t, 0, 1)[..., None]
            return col * (1 - t) + np.asarray(c2) * t
        # 縦のグラデーション：上 暗い → 真ん中 元の色 → 下 明るい
        col = blend(np.broadcast_to(dark, (n, n, 3)).copy(), mid, (dy + 0.35) / 0.55)
        col = blend(col, light, (dy - 0.05) / 0.50)
        # 下の淡い黄色の山
        g = np.sqrt((dx / 0.55) ** 2 + ((dy - 0.80) / 0.42) ** 2)
        col = blend(col, glow, (1 - g) / 0.35 * 0.9)
        # 上まぶたの影：瞳の上 1/3 を一段暗くして、目に奥行きを出す（既製モデルの瞳はここがはっきり暗い）
        col = blend(col, dark * 0.72, (-dy - 0.30) / 0.22 * 0.85)
        # 虹彩の放射の筋：瞳孔のまわりから縁へ伸びる細い明暗
        th = np.arctan2(dy, dx)
        rng = np.random.default_rng(7)
        streak = sum(a * np.cos(th * f + ph) for f, a, ph in zip((23, 37, 61), (0.5, 0.3, 0.2), rng.uniform(0, 6.28, 3)))
        band = np.clip((r - 0.30) / 0.12, 0, 1) * np.clip((0.78 - r) / 0.10, 0, 1)
        col = np.clip(col * (1 + 0.10 * streak * band)[..., None], 0, 1)
        # 下半分の三日月：瞳孔の下を回る明るい帯（光が瞳の中で跳ね返った所）
        cres = np.exp(-((r - 0.56) / 0.13) ** 2) * np.clip((dy + 0.05) / 0.45, 0, 1)
        col = blend(col, np.clip(light * 0.5 + glow * 0.5, 0, 1), cres * 0.55)
        # 瞳孔：大きめの暗い楕円、少し上寄り
        ps = _face.get("pupil")
        pr = np.sqrt((dx / (0.28 * ps)) ** 2 + ((dy + 0.12) / (0.32 * ps)) ** 2)
        col = blend(col, pupil_col, (1 - pr) / 0.25)
        # 太い縁
        col = blend(col, rim_col, (r - 0.78) / 0.12)
        # 光の粒（明るい色の小さな丸を 2 つ）
        for cx, cy, rr, c in ((-0.30, -0.05, 0.11, light), (0.10, 0.25, 0.08, np.clip(mid * 0.6 + 0.4, 0, 1))):
            dd = np.sqrt((dx - cx) ** 2 + (dy - cy) ** 2)
            col = blend(col, c, (rr - dd) / 0.04)
        img = Image.fromarray((np.clip(col, 0, 1) * 255).astype(np.uint8), "RGB")
        img = img.filter(ImageFilter.GaussianBlur(n * 0.007))        # くっきり感を残しつつ柔らかく
        alpha = np.clip((1.0 - r) * 40.0, 0.0, 1.0)
        out = _offset(eye_outline(), np.full(len(eye_outline()), 0.04), k)
        alpha = alpha * _mask(_to_px(ext, n)(out), n)
        # 白い光は瞳に描かず、別の板（ハイライト）で重ねる（消したり大きさを変えたりできるように）
        img.putalpha(Image.fromarray((alpha * 255).astype(np.uint8)))
        return self.save(img.resize((256, 256), Image.LANCZOS), name)

    def hilite(self, name="hilite.png"):
        """瞳の白い光：縁だけ少しぼかした白い丸（板の縦横比で楕円になる）。"""
        n = 96
        y, x = np.mgrid[0:n, 0:n] / (n - 1) * 2 - 1
        a = np.clip((0.94 - np.sqrt(x * x + y * y)) / 0.10, 0, 1)
        arr = np.dstack([np.full((n, n, 3), 0.99), a])
        return self.save(Image.fromarray((arr * 255).astype(np.uint8), "RGBA"), name)

    def hatch(self, name="hatch.png", color=(0.92, 0.36, 0.40)):
        """照れの斜線：頬に並ぶ短い赤い線。"""
        w, h = 256 * S, 96 * S
        img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        for i in range(5):
            x = w * (0.18 + 0.16 * i)
            d.line([(x + h * 0.10, h * 0.22), (x - h * 0.10, h * 0.78)], fill=_rgb(color, 215), width=int(h * 0.055))
        return self.save(img.resize((256, 96), Image.LANCZOS), name)

    def lip(self, name="lip.png", skin_color=(1.0, 0.86, 0.76)):
        """下唇の下の淡い影：口のすぐ下に置く三日月。唇のふくらみを出す。"""
        w, h = 256, 96
        y, x = np.mgrid[0:h, 0:w] / np.array([h - 1, w - 1])[:, None, None] * 2 - 1
        band = np.exp(-((y + 0.15 - 0.45 * x * x) / 0.30) ** 2) * np.clip(1 - x * x, 0, 1) ** 1.5
        sc = np.asarray(skin_color, float) * np.array([0.90, 0.62, 0.58])
        arr = np.dstack([np.broadcast_to(np.clip(sc, 0, 1), (h, w, 3)), band * 0.38])
        return self.save(Image.fromarray((arr * 255).astype(np.uint8), "RGBA"), name)

    def lash(self, ext, k, name="lash.png", color=(0.05, 0.04, 0.05), part="upper", tilt=0.0):
        """上まつ毛・二重・下まぶた。
        上まつ毛は目頭側で細く自然に始まり、上のアーチで厚みを持って瞳の上を優しく縁取り、
        目尻で角張らず外側〜やや下向きへすっきり抜ける。"""
        n = 512 * S
        img = Image.new("RGBA", (n, n), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        to_px = _to_px(ext, n)
        arc = eye_top_arc(k)
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(arc * [k, 1], axis=0), axis=1))])
        s /= s[-1]
        ic = int(np.argmin(np.linalg.norm(arc - EYE_CORNER, axis=1)))
        sc = float(s[ic])  # 目尻の上角
        base_th = np.interp(
            s,
            [0.00, 0.08, 0.22, 0.45, sc - 0.08, sc, sc + (1 - sc) * 0.50, 1.00],
            [0.00, 0.09, 0.20, 0.29, 0.33, 0.30, 0.11, 0.00],
        ) * _face.get("lash")
        # 内側の白目側への被せ量は目頭・目尻で 0 に絞り、アーチ中央〜外側だけで自然に瞳上部を覆う
        in_env = np.sin(np.clip(s, 0.0, 1.0) * np.pi) ** 0.75
        inner = _offset(arc, -0.14 * in_env * np.clip(base_th / 0.14, 0, 1.2), k, smooth=10)
        outer = _offset(arc, base_th, k, smooth=10)
        band = [tuple(p) for p in outer] + [tuple(p) for p in inner[::-1]]
        if part == "upper":
            d.polygon(to_px(band), fill=_rgb(color))
            # 目尻の先：不自然に上へ跳ね上げず、上まぶたのカーブに沿って外〜やや斜め下へ流れる繊細な毛先 2 本
            # 既製モデル（ミク系）の目尻：太い帯の端が外のやや上へ三角に跳ね、その下に短い毛がもう 1 本出る。
            # 細い毛先を下へ流すと、目尻が垂れて弱い目に見える
            tang_ang = 0.20 + np.clip(tilt, -0.3, 0.3) * 0.7
            # 帯の中に根もとを埋めた細い三角 1 本だけにする（太い三角だと帯の端と重なって角がいくつも出る）
            for ds, ln, ang_off, w_tip in ((-0.05, 0.30, 0.0, 0.14),):
                i0 = int(np.argmin(np.abs(s - np.clip(sc + ds, 0.05, 0.95))))
                root = outer[i0] * [k, 1.0]
                ang = tang_ang + ang_off
                dirv = np.array([np.cos(ang), np.sin(ang)])
                tip = root + dirv * ln
                side = np.array([-dirv[1], dirv[0]]) * w_tip
                back = root - dirv * 0.30 - np.array([0.0, 0.10])
                tri = [(back + side) / [k, 1.0], (back - side) / [k, 1.0], tip / [k, 1.0]]
                d.polygon(to_px([tuple(p) for p in tri]), fill=_rgb(color))
            return self.save(img.resize((n // S, n // S), Image.LANCZOS), name)

        if part == "crease":
            # 二重の線：まつ毛の上を優しくなぞる繊細なライン
            sel = (s > 0.16) & (s < sc - 0.05)  # 目尻の角の手前で止める（角を回ると先がかぎ形に折れる）
            crease = _offset(arc, base_th + 0.19, k, smooth=10)[sel]
            w = np.sin(np.linspace(0, np.pi, len(crease))) ** 0.65
            for a, b, ww in zip(crease[:-1], crease[1:], w[:-1]):
                d.line(to_px([tuple(a), tuple(b)]), fill=_rgb((0.40, 0.24, 0.22), int(165 * (0.4 + 0.6 * ww))),
                       width=max(1, int(n * 0.0055 * (0.4 + 0.6 * ww))))
            return self.save(img.resize((n // S, n // S), Image.LANCZOS), name)

        # 下まぶた：目尻寄り半分に細く優しい陰影ラインと控えめな下まつ毛
        o = eye_outline()
        lo = o[(o[:, 1] < -0.18) & (o[:, 0] > -0.45) & (o[:, 0] < 0.90)]
        lo = lo[np.argsort(-lo[:, 0])]
        t = np.linspace(0, 1, len(lo))  # 0 が目尻、1 が目頭寄り
        w = np.sin(t * np.pi) ** 0.8 * (1 - 0.5 * t)
        lo = _offset(lo, np.full(len(lo), 0.015), k)
        for a, b, ww in zip(lo[:-1], lo[1:], w[:-1]):
            d.line(to_px([tuple(a), tuple(b)]), fill=_rgb(_mix(color, (0.46, 0.26, 0.22), 0.35), int(225 * min(1, 0.25 + ww))),
                   width=max(1, int(n * 0.0095 * ww)))
        for frac, ln in ():  # 下まつ毛の毛先は描かない（小さな三角が目の下のごみに見える）
            i0 = int(frac * (len(lo) - 1))
            root = lo[i0] * [k, 1.0]
            dirv = np.array([0.40, -0.92])
            tip = root + dirv * ln
            side = np.array([-dirv[1], dirv[0]]) * 0.022
            tri = [(root + side) / [k, 1.0], (root - side) / [k, 1.0], tip / [k, 1.0]]
            d.polygon(to_px([tuple(p) for p in tri]), fill=_rgb(_mix(color, (0.46, 0.26, 0.22), 0.4), 195))
        return self.save(img.resize((n // S, n // S), Image.LANCZOS), name)

    def brow(self, name, color, tilt=0.0, thick=1.0):
        """眉：目の上の柔らかなアーチ。表情豊かに見える自然な太さと曲線で描く。"""
        w, h = 256 * S, 64 * S
        img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        ts = np.linspace(0.0, 1.0, 72)
        pts_top, pts_bot = [], []
        for t in ts:
            u = 0.06 + 0.88 * t
            y_c = 0.62 - 0.24 * np.sin(np.pi * 0.86 * t) - tilt * (t - 0.45) * 0.25
            # 既製モデルの眉は細い線（太いと顔が重く、男っぽく見える）
            base_r = (0.125 * (1 - 0.50 * t) ** 0.7 * np.sin(np.clip(t / 0.12, 0, 1) * np.pi / 2) + 0.03 * np.sin(np.pi * t))
            tip_taper = np.clip((1.0 - t) / 0.14, 0.12, 1.0) ** 0.6
            th = base_r * tip_taper * thick
            pts_top.append((u * w, (y_c - th * 0.52) * h))
            pts_bot.append((u * w, (y_c + th * 0.48) * h))
        d.polygon(pts_top + pts_bot[::-1], fill=_rgb(color, 225))
        return self.save(img.resize((256, 64), Image.LANCZOS), name)

    def nose(self, name="nose.png", skin_color=(1.0, 0.86, 0.76)):
        """鼻：既製MMDモデルのように、鼻先に淡いピンクの丸い点をぼかして置くだけ。"""
        n = 128 * S
        img = Image.new("RGBA", (n, n), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        sc = np.asarray(skin_color, float)
        d.ellipse([n * 0.36, n * 0.46, n * 0.64, n * 0.72], fill=_rgb(sc * np.array([1.0, 0.76, 0.74]), 75))
        img = img.filter(ImageFilter.GaussianBlur(n * 0.045))
        return self.save(img.resize((128, 128), Image.LANCZOS), name)

    def blush(self, name="blush.png", color=(1.0, 0.46, 0.50)):
        """ふんわりぼかしたピーチピンクのチーク。"""
        w, h = 256, 128
        y, x = np.mgrid[0:h, 0:w] / np.array([h - 1, w - 1])[:, None, None] * 2 - 1
        r2 = x * x + (y * 1.10) ** 2
        a = np.clip(1.0 - r2, 0.0, 1.0) ** 2.0 * 0.24
        col = np.broadcast_to(np.asarray(color, float), (h, w, 3)).copy()
        arr = np.dstack([np.clip(col, 0, 1), np.clip(a, 0, 1)])
        return self.save(Image.fromarray((arr * 255).astype(np.uint8), "RGBA"), name)

    def mouth_line(self, name="mouth_line.png", color=(0.48, 0.22, 0.22)):
        """閉じた微笑みの口：口角の上がった細い線 1 本。真ん中がいちばん太く、口角へ細く消える。
        既製の萌えキャラの口は小さな線で、中を赤く塗った三日月にすると口紅を引いた大人の口に見える。
        線のすぐ下に、ごく淡い桃色の下唇のつやだけ置く。"""
        w, h = 256 * S, 128 * S
        img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        c = np.asarray(color, float)
        up_o, up_i, lip_t, lip_b = [], [], [], []
        for t in np.linspace(0, 1, 96):
            u = 0.06 + 0.88 * t
            x = (t - 0.5) * 2.0
            y = 0.52 - 0.20 * x ** 2 - 0.05 * x ** 4  # 口角が上がる（端ほど強く）
            env = np.sin(np.pi * t) ** 0.7
            th = 0.012 + 0.030 * env
            up_o.append((u * w, (y - th) * h))
            up_i.append((u * w, (y + th) * h))
            g = np.clip(1 - (x / 0.55) ** 2, 0, 1)
            lip_t.append((u * w, (y + th) * h))
            lip_b.append((u * w, (y + th + 0.11 * g) * h))
        d.polygon(lip_t + lip_b[::-1], fill=_rgb(_mix(c, (1.0, 0.62, 0.62), 0.80), 70))  # 下唇の淡い桃色
        img = img.filter(ImageFilter.GaussianBlur(h * 0.02))
        d = ImageDraw.Draw(img)
        d.polygon(up_o + up_i[::-1], fill=_rgb(c * 0.85, 245))                           # 口の線
        return self.save(img.resize((256, 128), Image.LANCZOS), name)

    def mouth_interior(self, name="mouth_in.png", fang=False, part="back"):
        """開いた口の中。同じ UV の板 3 枚に分けて描く：part="back" 奥の暗い口内、"tongue" 下の丸いピンクの舌、
        "teeth" 上の白い歯並（fang で八重歯）。舌と歯は自分の形の外を透明にする。"""
        n = 256 * S
        v, u = np.mgrid[0:n, 0:n] / (n - 1)
        x = (u - 0.5) * 2.0
        top_dark = np.array([0.38, 0.12, 0.14])
        mid_cavity = np.array([0.62, 0.22, 0.25])
        tc = np.clip((v - 0.18) / 0.45, 0.0, 1.0)[..., None]
        col = top_dark * (1 - tc) + mid_cavity * tc

        tongue_top = 0.50 + 0.18 * (x ** 2)
        tt = np.clip((v - tongue_top) / 0.42, 0.0, 1.0)
        tongue_col = np.array([0.86, 0.42, 0.45]) * (1 - tt[..., None]) + np.array([0.95, 0.56, 0.58]) * tt[..., None]
        groove = np.exp(-((x / 0.12) ** 2)) * np.clip(1.0 - tt, 0.0, 1.0) * 0.12
        tongue_col = np.clip(tongue_col - groove[..., None], 0.0, 1.0)
        t_blend = np.clip((v - tongue_top) * 35.0, 0.0, 1.0)[..., None]

        teeth_bot = 0.26 + 0.04 * (x ** 2)
        if fang:
            teeth_bot = teeth_bot + 0.20 * np.maximum(0.0, 1.0 - np.abs(x + 0.36) / 0.16) ** 1.4
        t_teeth = np.clip((teeth_bot - v) * 40.0, 0.0, 1.0)[..., None]
        tooth_shade = 1.0 - 0.14 * (x ** 2)[..., None]
        tooth_col = np.array([0.98, 0.97, 0.96]) * tooth_shade
        # 歯と歯の間の細い筋
        gaps = np.clip(1 - np.abs(((x * 3.5 + 0.5) % 1.0) - 0.5) / 0.06, 0, 1)[..., None] * 0.10
        tooth_col = tooth_col * (1 - gaps)

        r_edge = np.sqrt(x * x + ((v - 0.5) * 2.0) ** 2)
        rim = np.clip((r_edge - 0.88) / 0.10, 0.0, 1.0)[..., None]
        if part == "back":
            col = col * (1 - 0.65 * rim) + np.array([0.32, 0.12, 0.13]) * (0.65 * rim)
            img = Image.fromarray((np.clip(col, 0, 1) * 255).astype(np.uint8), "RGB")
            return self.save(img.resize((256, 256), Image.LANCZOS), name)
        if part == "tongue":
            col, alpha = tongue_col * (1 - 0.35 * rim), t_blend
        else:
            col, alpha = tooth_col * np.ones_like(col), t_teeth
        img = Image.fromarray((np.clip(np.dstack([col, alpha]), 0, 1) * 255).astype(np.uint8), "RGBA")
        return self.save(img.resize((256, 256), Image.LANCZOS), name)

    def navel(self, name="navel.png", skin_color=(1.0, 0.86, 0.76)):
        """おなかの中央の縦長のおへそ（cf_m_body テクスチャと立ち絵の腹筋・へそ影に準拠）。"""
        w, h = 128 * S, 256 * S
        img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        sc = np.asarray(skin_color, float)
        d = ImageDraw.Draw(img)
        # へその上〜みぞおちへ伸びる淡い腹筋の縦影
        d.ellipse([w * 0.36, h * 0.08, w * 0.64, h * 0.78], fill=_rgb(sc * np.array([0.84, 0.68, 0.62]), 55))
        # へそ周りの柔らかな窪み影
        d.ellipse([w * 0.28, h * 0.46, w * 0.72, h * 0.78], fill=_rgb(sc * np.array([0.78, 0.58, 0.52]), 95))
        img = img.filter(ImageFilter.GaussianBlur(w * 0.08))
        d = ImageDraw.Draw(img)
        # へその中心の縦長スリット影
        d.polygon([
            (w * 0.50, h * 0.50),
            (w * 0.56, h * 0.58),
            (w * 0.54, h * 0.69),
            (w * 0.50, h * 0.74),
            (w * 0.46, h * 0.69),
            (w * 0.44, h * 0.58),
        ], fill=_rgb(sc * np.array([0.52, 0.32, 0.28]), 215))
        return self.save(img.resize((128, 256), Image.LANCZOS), name)

    def buckle(self, name="buckle.png", gold=(0.78, 0.64, 0.42), dark=(0.44, 0.34, 0.22)):
        """立ち絵（ref/_crotch.png）準拠の四角い金バックル（渦巻き雲の彫り模様入り）。"""
        w, h = 256, 192
        img = Image.new("RGBA", (w, h), _rgb(gold, 255))
        d = ImageDraw.Draw(img)
        # 外枠の彫り線
        d.rectangle([10, 10, w - 11, h - 11], outline=_rgb(dark, 255), width=8)
        d.rectangle([22, 22, w - 23, h - 23], outline=_rgb(dark, 180), width=4)
        # 中央の雲渦模様
        ts = np.linspace(0, 3.2 * np.pi, 90)
        pts = []
        for t in ts:
            r = 0.04 + 0.24 * (t / (3.2 * np.pi))
            pts.append((w * (0.54 + r * np.cos(t)), h * (0.52 + r * 1.15 * np.sin(t))))
        d.line(pts, fill=_rgb(dark, 235), width=14)
        d.ellipse([w * 0.26, h * 0.36, w * 0.52, h * 0.68], fill=_rgb(dark, 220))
        d.ellipse([w * 0.33, h * 0.43, w * 0.45, h * 0.58], fill=_rgb(gold, 255))
        return self.save(img, name)

    def solid(self, name, color, noise=0.0, pattern=None):
        """服の色。pattern(u, v) で模様（縁取りの線など）を足せる。"""
        n = 256
        v, u = np.mgrid[0:n, 0:n] / (n - 1)
        img = np.broadcast_to(np.asarray(color, float), (n, n, 3)).copy()
        if noise:
            rng = np.random.default_rng(len(name))
            g = Image.fromarray((rng.normal(0.5, 0.2, (n // 4, n // 4)).clip(0, 1) * 255).astype(np.uint8))
            g = np.asarray(g.resize((n, n), Image.BILINEAR), float) / 255 - 0.5
            img += g[:, :, None] * noise
        if pattern is not None:
            pattern(img, u, v)
        return self.save(Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8), "RGB"), name)

    def meander(self, name, bg, fg):
        """腰布の裾の白い雷文（四角い渦巻きが横に並ぶ帯）。"""
        w, h = 256, 128
        img = Image.new("RGB", (w, h), _rgb(bg)[:3])
        d = ImageDraw.Draw(img)
        c = _rgb(fg)[:3]
        lw = 10
        d.line([(0, 12), (w, 12)], fill=c, width=lw)
        d.line([(0, h - 12), (w, h - 12)], fill=c, width=lw)
        for x0 in (0, w // 2):
            pts = [(x0 + 12, h - 12), (x0 + 12, 32), (x0 + 108, 32), (x0 + 108, 96),
                   (x0 + 44, 96), (x0 + 44, 60), (x0 + 76, 60)]
            d.line(pts, fill=c, width=lw, joint="curve")
        return self.save(img, name)

    def flame(self, name, c_top, c_mid, c_tip):
        """裾の炎：上が生地赤、中がピンク、下が淡いピンクで、うねりながら炎の舌の形に透明へ抜ける。"""
        w, h = 512, 256
        v, u = np.mgrid[0:h, 0:w] / np.array([h - 1, w - 1])[:, None, None]
        # 高さに沿って横へ揺らめくS字ワープでアニメ的な鬼火のうねりを出す
        uw = u + 0.085 * np.sin(v * 5.2 + 0.6) + 0.035 * np.cos(v * 11.0 - u * 2 * np.pi)
        t1 = np.clip(v / 0.42, 0, 1)[..., None]
        t2 = np.clip((v - 0.36) / 0.56, 0, 1)[..., None]
        col = np.asarray(c_top) * (1 - t1) + np.asarray(c_mid) * t1
        col = col * (1 - t2) + np.asarray(c_tip) * t2
        wave = (0.58 + 0.22 * np.sin(uw * 2 * np.pi * 3 + np.sin(v * 5.0) * 0.9)
                + 0.12 * np.sin(uw * 2 * np.pi * 6 - 0.7) + 0.07 * np.cos(uw * 2 * np.pi * 10 + 1.2))
        alpha = np.clip((wave - v) / 0.14, 0, 1) * np.clip((1.0 - v) / 0.08, 0, 1)
        rgba = np.dstack([np.clip(col, 0, 1), alpha])
        return self.save(Image.fromarray((rgba * 255).astype(np.uint8), "RGBA"), name)

    def mark(self, name, text, color, bg=None, font="C:/Windows/Fonts/arialbd.ttf"):
        """服に貼る文字や模様（肩の OJ、胸の 炎）。bg=None なら背景は透明。"""
        n = 256
        img = Image.new("RGBA", (n, n), (0, 0, 0, 0) if bg is None else _rgb(bg))
        d = ImageDraw.Draw(img)
        f = ImageFont.truetype(font, int(n * 0.72))
        bb = d.textbbox((0, 0), text, font=f)
        d.text(((n - (bb[2] - bb[0])) / 2 - bb[0], (n - (bb[3] - bb[1])) / 2 - bb[1]),
               text, font=f, fill=_rgb(color))
        return self.save(img, name)

    def yinyang(self, name="yinyang.png", c1=(0.36, 0.78, 0.60), c2=(0.96, 0.95, 0.93)):
        """結い髪の陰陽玉（太極図のS字勾玉模様と2つの目点）。"""
        n = 256
        py, px = np.mgrid[0:n, 0:n] / (n - 1) * 2.0 - 1.0
        r_top = np.hypot(px, py + 0.5)
        r_bot = np.hypot(px, py - 0.5)
        is_c1 = np.where(r_top < 0.5, True, np.where(r_bot < 0.5, False, px < 0))
        is_c1 = np.where(r_top < 0.16, False, np.where(r_bot < 0.16, True, is_c1))
        col = np.where(is_c1[..., None], np.asarray(c1, float), np.asarray(c2, float))
        return self.save(Image.fromarray((np.clip(col, 0, 1) * 255).astype(np.uint8), "RGB"), name)
