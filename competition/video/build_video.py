"""Beat-synced project video (step 2 of the build; run analyze_beats.py first).

Every segment boundary is a tracked beat from tmp/beats.json (librosa beat
tracking, verified to sit within ~23 ms of the percussive onsets), so every cut
lands on the music. Frames are rendered with PIL/matplotlib and piped straight
into ffmpeg together with the original mp3 (trimmed + faded), so audio and
video share one timeline with no drift.

    python build_video.py                   # full render -> neuromorphic_go2_video.mp4
    python build_video.py --stills 9.0 38.0 # QA: dump PNG stills at song times
"""
import argparse, bisect, io, json, math, os, subprocess, sys
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageSequence
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
TMP = os.path.join(HERE, "tmp")
FF = r"C:\Users\hapos\miniconda3\envs\nmc\Lib\site-packages\imageio_ffmpeg\binaries\ffmpeg-win-x86_64-v7.1.exe"
SONG = os.path.join(ROOT, "The Ronettes - Be My Baby (Official Audio).mp3")
OUT = os.path.join(HERE, "neuromorphic_go2_video.mp4")

W, H, FPS = 1920, 1080, 30
BG = (12, 16, 24)
FONT_R = r"C:\Windows\Fonts\calibri.ttf"
FONT_B = r"C:\Windows\Fonts\calibrib.ttf"
COL = {"fail": (214, 69, 65), "arch": (124, 58, 237), "succ": (15, 157, 107), "res": (25, 110, 220)}
TAG = {"fail": "ΑΠΟΤΥΧΙΑ", "arch": "ΑΡΧΙΤΕΚΤΟΝΙΚΗ", "succ": "ΕΠΙΤΥΧΙΑ", "res": "ΑΠΟΤΕΛΕΣΜΑ"}

BEATS = json.load(open(os.path.join(TMP, "beats.json")))["beats"]
B_FAIL, B_TURN, B_SUCC_END, B_END = 17, 81, 209, 217   # 16 bars fail, 32 bars success, 2 bars end card
T_FAIL, T_TURN, T_SUCC_END, T_END = (BEATS[i] for i in (B_FAIL, B_TURN, B_SUCC_END, B_END))


def A(*p):
    return os.path.join(ROOT, "archive", *p)


NEW = lambda n: os.path.join(TMP, "new_clips", n)


@lru_cache(None)
def font(path, size):
    return ImageFont.truetype(path, size)


# ---------------------------------------------------------------- assets
class JpegDir:
    """Lazily-loaded frame folder (the native 1080p walker renders), so the
    compositor doesn't hold ~750 full-HD frames in RAM."""
    def __init__(self, d):
        self.files = sorted(os.path.join(d, f) for f in os.listdir(d) if f.endswith(".jpg"))

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        return _jpeg(self.files[i])


@lru_cache(maxsize=64)
def _jpeg(path):
    return Image.open(path).convert("RGB")


HI = lambda n: os.path.join(TMP, "hires", n)


@lru_cache(None)
def frames_of(src):
    if os.path.isdir(src):
        return JpegDir(src)
    if src.endswith(".npz"):
        return [Image.fromarray(a) for a in np.load(src)["frames"]]
    im = Image.open(src)
    return [f.convert("RGB") for f in ImageSequence.Iterator(im)]


@lru_cache(None)
def still(path):
    return Image.open(path).convert("RGB")


def cover_blur(img):
    iw, ih = img.size
    s = max(W / iw, H / ih)
    small = img.resize((max(1, int(iw * s / 10)), max(1, int(ih * s / 10))), Image.BILINEAR)
    small = small.filter(ImageFilter.GaussianBlur(4))
    big = small.resize((W, H), Image.BILINEAR)
    return Image.blend(big, Image.new("RGB", (W, H), BG), 0.55)


def place(canvas, img, zoom=1.0, pan=(0, 0), box=(W, H)):
    iw, ih = img.size
    s = min(box[0] / iw, box[1] / ih) * zoom
    nw, nh = max(1, int(iw * s)), max(1, int(ih * s))
    im = img.resize((nw, nh), Image.BICUBIC)
    canvas.paste(im, ((W - nw) // 2 + int(pan[0]), (H - nh) // 2 + int(pan[1])))
    return canvas


def card(img, zoom=1.0, pan=(0, 0), margin=150):
    """White-background figure as a floating card on the dark canvas."""
    c = Image.new("RGB", (W, H), BG)
    iw, ih = img.size
    s = min((W - 2 * margin) / iw, (H - 2 * margin - 120) / ih) * zoom
    nw, nh = int(iw * s), int(ih * s)
    x, y = (W - nw) // 2 + int(pan[0]), (H - nh) // 2 - 60 + int(pan[1])
    shadow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(shadow).rounded_rectangle((x - 6, y + 10, x + nw + 18, y + nh + 26), 22, fill=(0, 0, 0, 150))
    c = Image.alpha_composite(c.convert("RGBA"), shadow.filter(ImageFilter.GaussianBlur(14))).convert("RGB")
    d = ImageDraw.Draw(c)
    d.rounded_rectangle((x - 18, y - 18, x + nw + 18, y + nh + 18), 20, fill=(255, 255, 255))
    c.paste(img.resize((nw, nh), Image.BICUBIC), (x, y))
    return c


# ---------------------------------------------------------------- matplotlib anims
plt.rcParams.update({"font.size": 24, "axes.edgecolor": "#8b949e", "axes.labelcolor": "#e6edf3",
                     "xtick.color": "#8b949e", "ytick.color": "#8b949e", "axes.facecolor": "#0c1018",
                     "figure.facecolor": "#0c1018", "text.color": "#e6edf3", "axes.linewidth": 1.5})


def fig_to_img(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def new_fig():
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    return fig


@lru_cache(None)
def alif_trace():
    rng = np.random.default_rng(3)
    T = 420
    I = 0.12 + 0.03 * rng.standard_normal(T)
    I[:30] = 0.01
    v = a = 0.0
    vs, th, sp = [], [], []
    for t in range(T):
        v = 0.95 * v + I[t]
        thr = 1.0 + 0.35 * a
        s = v > thr
        vs.append(min(v, thr * 1.25) if s else v)
        th.append(thr)
        if s:
            sp.append(t)
            v -= thr
        a = 0.985 * a + s
    return np.array(vs), np.array(th), np.array(sp)


def anim_alif(p, u, dur, seg):
    vs, th, sp = alif_trace()
    n = max(2, int(len(vs) * min(1, p * 1.08)))
    fig = new_fig()
    ax = fig.add_axes([0.08, 0.30, 0.86, 0.60])
    t = np.arange(len(vs))
    ax.plot(t[:n], vs[:n], color="#4aa3ff", lw=3.5, label="δυναμικό μεμβράνης v(t)")
    ax.plot(t[:n], th[:n], color="#f0883e", lw=3.5, ls="--", label="προσαρμοζόμενο κατώφλι θ(t)")
    top = th.max() * 1.1
    for s in sp[sp < n]:
        ax.plot([s, s], [top, top * 1.12], color="white", lw=3)
    ax.set_xlim(0, len(vs)); ax.set_ylim(0, top * 1.16)
    ax.set_xlabel("χρόνος (ms)"); ax.set_ylabel("v")
    ax.legend(loc="lower right", frameon=True, facecolor="#0c1018", edgecolor="#30363d", fontsize=24)
    ax.set_yticks(np.arange(0, top * 0.95, 0.5))
    ax.text(len(vs) * 0.995, top * 1.06, "παλμοί", ha="right", va="center", fontsize=22, color="white")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    return fig_to_img(fig)


@lru_cache(None)
def raster_data(seed=5):
    rng = np.random.default_rng(seed)
    return [np.sort(rng.uniform(0, 1, rng.integers(4, 12))) for _ in range(40)]


def anim_raster(p, u, dur, seg):
    base = raster_data()
    local_beats = [(b - seg["start"]) / dur for b in BEATS if seg["start"] <= b < seg["end"]]
    fig = new_fig()
    ax = fig.add_axes([0.06, 0.28, 0.9, 0.64])
    for i, row in enumerate(base):
        xs = row[row <= p]
        ax.scatter(xs, np.full_like(xs, i), s=90, color="#58a6ff", marker="|", linewidths=3)
        for lb in local_beats:
            if lb <= p:
                ax.scatter([lb + 0.004 * (i % 5)], [i], s=160, color="#ffd33d", marker="|", linewidths=4)
    ax.set_xlim(0, 1); ax.set_ylim(-1, 40)
    ax.set_xlabel("χρόνος"); ax.set_ylabel("νευρώνας")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    return fig_to_img(fig)


def anim_encoding(p, u, dur, seg):
    d = np.array([0.6, 1.2, 2.5, 4.0, 5.5, 3.0, 1.6, 0.9])
    rate = (1 - d / 6.0)
    rng = np.random.default_rng(11)
    fig = new_fig()
    ax1 = fig.add_axes([0.12, 0.30, 0.26, 0.60])
    ax1.barh(np.arange(8), d, color="#f0883e")
    ax1.invert_xaxis(); ax1.set_yticks(range(8)); ax1.set_yticklabels([f"δέσμη {i+1}" for i in range(8)], fontsize=20)
    ax1.set_xlabel("απόσταση LiDAR (m)")
    ax2 = fig.add_axes([0.46, 0.30, 0.50, 0.60])
    for i in range(8):
        ts = np.sort(rng.uniform(0, 1, int(4 + 36 * rate[i])))
        ts = ts[ts <= p]
        ax2.scatter(ts, np.full_like(ts, i), marker="|", s=380, linewidths=3.2, color="#58a6ff")
    ax2.set_xlim(0, 1); ax2.set_ylim(-0.6, 7.6); ax2.set_yticks([]); ax2.set_xticks([])
    ax2.set_xlabel("παλμοί (rate coding): πιο κοντά → πιο συχνά")
    for ax in (ax1, ax2):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    return fig_to_img(fig)


def anim_stdp(p, u, dur, seg):
    fig = new_fig()
    ax = fig.add_axes([0.10, 0.30, 0.80, 0.60])
    x = np.linspace(0, 60, 300)
    k = max(2, int(300 * min(1, p * 1.15)))
    ax.axhline(0, color="#8b949e", lw=1.5); ax.axvline(0, color="#8b949e", lw=1.5)
    ax.plot(x[:k], np.exp(-x[:k] / 15), color="#3fb950", lw=5)
    ax.fill_between(x[:k], 0, np.exp(-x[:k] / 15), color="#3fb950", alpha=0.25)
    ax.plot(-x[:k], -0.8 * np.exp(-x[:k] / 20), color="#f85149", lw=5)
    ax.fill_between(-x[:k], 0, -0.8 * np.exp(-x[:k] / 20), color="#f85149", alpha=0.25)
    ax.set_xlim(-60, 60); ax.set_ylim(-1, 1.15)
    ax.set_xlabel("Δt = t_post − t_pre (ms)"); ax.set_ylabel("Δw")
    ax.text(25, 0.6, "LTP\npre πριν από post", color="#3fb950", fontsize=26)
    ax.text(-58, -0.55, "LTD\npost πριν από pre", color="#f85149", fontsize=26)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    return fig_to_img(fig)


@lru_cache(None)
def threefactor_data():
    T = 1000
    t = np.arange(T)
    pre = np.array([120, 300, 480, 640])
    post = pre + 18
    e = np.zeros(T)
    for tp in post:
        e[tp:] += np.exp(-(t[tp:] - tp) / 160.0)
    r = np.zeros(T); r[760:800] = 1.0
    w = 0.3 + 0.35 * np.cumsum(r * e) / np.sum(r * e)
    return t, pre, post, e, r, w


def anim_threefactor(p, u, dur, seg):
    t, pre, post, e, r, w = threefactor_data()
    n = max(2, int(len(t) * min(1, p * 1.08)))
    fig = new_fig()
    axs = [fig.add_axes([0.17, 0.76 - i * 0.155, 0.77, 0.13]) for i in range(4)]
    labels = ["pre / post", "ίχνος e(t)", "ανταμοιβή r(t)", "βάρος w"]
    for ax, lab in zip(axs, labels):
        ax.set_xlim(0, len(t)); ax.set_yticks([]); ax.set_xticks([])
        ax.set_ylabel(lab, rotation=0, ha="right", va="center", fontsize=24)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    for tp in pre[pre < n]:
        axs[0].plot([tp, tp], [0, 1], color="#58a6ff", lw=4)
    for tp in post[post < n]:
        axs[0].plot([tp, tp], [0, 1], color="#f0883e", lw=4)
    axs[0].set_ylim(0, 1.1)
    axs[1].plot(t[:n], e[:n], color="#d2a8ff", lw=4); axs[1].set_ylim(0, 2.6)
    axs[2].fill_between(t[:n], 0, r[:n], color="#3fb950"); axs[2].set_ylim(0, 1.2)
    axs[3].plot(t[:n], w[:n], color="#ffd33d", lw=5); axs[3].set_ylim(0.2, 0.75)
    fig.text(0.94, 0.12 + 0.13, "Δw = η · r(t) · e(t)", ha="right", fontsize=34, color="#ffd33d")
    return fig_to_img(fig)


def _net(ax, x0, highlight=None, cols=None):
    layers = [4, 6, 4]
    pos = []
    for li, n in enumerate(layers):
        ys = np.linspace(0.15, 0.85, n)
        pos.append([(x0 + li * 0.17, y) for y in ys])
    for li in range(2):
        for a in pos[li]:
            for b in pos[li + 1]:
                ax.plot([a[0], b[0]], [a[1], b[1]], color=(cols(li, a, b) if cols else "#30363d"), lw=1.8, zorder=1)
    for li, layer in enumerate(pos):
        for (x, y) in layer:
            ax.scatter([x], [y], s=520, color="#161b22", edgecolors="#58a6ff", linewidths=3, zorder=3)
    return pos


def anim_eprop(p, u, dur, seg):
    fig = new_fig()
    ax = fig.add_axes([0.02, 0.22, 0.96, 0.66]); ax.set_xlim(0, 1); ax.set_ylim(-0.12, 1.05); ax.axis("off")
    pulse = 0.5 + 0.5 * math.sin(2 * math.pi * p * 2)
    _net(ax, 0.07, cols=lambda li, a, b: (0.25 + 0.5 * pulse, 0.72, 0.31))
    ax.scatter([0.24], [0.98], s=1500, color="#3fb950", zorder=4)
    ax.text(0.24, 0.98, "r", ha="center", va="center", fontsize=30, color="black", zorder=5)
    for k in range(3):
        rr = ((p * 2 + k / 3) % 1) * 0.16
        ax.add_patch(plt.Circle((0.24, 0.98), rr, fill=False, color="#3fb950", alpha=1 - rr / 0.16, lw=3))
    ax.text(0.24, -0.08, "R-STDP\nένα καθολικό σήμα για όλες τις συνάψεις", ha="center", va="center", fontsize=25)
    rng = np.random.default_rng(7)
    shade = rng.uniform(0.2, 1, (2, 6, 6))
    pos = _net(ax, 0.60, cols=lambda li, a, b: plt.cm.plasma(shade[li, int(a[1] * 5) % 6, int(b[1] * 5) % 6] * min(1, p * 1.6)))
    n_show = int(6 * min(1, p * 1.4))
    for (x, y) in pos[2][:4]:
        for (hx, hy) in pos[1][:n_show]:
            ax.annotate("", xy=(hx + 0.02, hy), xytext=(x - 0.02, y),
                        arrowprops=dict(arrowstyle="->", color="#ffa657", lw=1.6, alpha=0.8, connectionstyle="arc3,rad=0.25"))
    ax.text(0.77, -0.08, "e-prop\nσήμα μάθησης ανά νευρώνα", ha="center", va="center", fontsize=25)
    return fig_to_img(fig)


@lru_cache(None)
def chart_shift():
    shifts = ["απώλεια\nLiDAR", "άμμος", "πάγος", "bias\nαισθητήρα", "εμβέλεια\nαισθητήρα", "μετατόπιση\nστόχου"]
    frozen = [21.3, 42.7, 29.0, 17.7, 32.3, 37.0]
    rstdp = [19.3, 40.3, 34.0, 21.3, 25.0, 38.3]
    fig = new_fig()
    ax = fig.add_axes([0.07, 0.30, 0.88, 0.46])
    x = np.arange(6)
    ax.bar(x - 0.2, frozen, 0.38, color="#58a6ff", label="Frozen SNN")
    ax.bar(x + 0.2, rstdp, 0.38, color="#f0883e", label="R-STDP SNN")
    for i in range(6):
        ax.text(i, max(frozen[i], rstdp[i]) + 2, "n.s.", ha="center", fontsize=22, color="#8b949e")
    ax.set_xticks(x); ax.set_xticklabels(shifts, fontsize=21)
    ax.set_ylabel("επιτυχία (%)"); ax.set_ylim(0, 55)
    ax.legend(frameon=False, loc="upper left", fontsize=22)
    fig.text(0.5, 0.84, "0 / 6", ha="center", fontsize=74, color="#f85149", weight="bold")
    fig.text(0.5, 0.80, "στατιστικά σημαντικές νίκες της R-STDP (10 seeds × 30 επεισόδια, Holm)", ha="center", fontsize=24)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    return fig_to_img(fig)


@lru_cache(None)
def chart_m5():
    # docs/index.md, core comparison at the corrected dropout=0.20 (10 seeds x 30 eps)
    names = ["Frozen\nMLP", "Online\nMLP", "Frozen\nSNN", "Pure-STDP\nSNN", "R-STDP\nSNN", "TM-NORM\nSNN"]
    m = [34.0, 24.0, 21.3, 8.7, 19.3, 1.7]
    sd = [9.5, 13.4, 7.2, 4.5, 5.3, 2.2]
    cols = ["#8b949e", "#8b949e", "#58a6ff", "#8b949e", "#f0883e", "#8b949e"]
    fig = new_fig()
    ax = fig.add_axes([0.10, 0.30, 0.82, 0.48])
    ax.bar(range(6), m, yerr=sd, color=cols, width=0.6, capsize=8, error_kw=dict(ecolor="#e6edf3", lw=2))
    ax.axhline(21.3, color="#58a6ff", ls="--", lw=2)
    for i, v in enumerate(m):
        ax.text(i, v + sd[i] + 1.2, f"{v:.1f}%", ha="center", fontsize=24)
    ax.set_xticks(range(6)); ax.set_xticklabels(names, fontsize=21)
    ax.set_ylabel("επιτυχία (%)"); ax.set_ylim(0, 50)
    fig.text(0.5, 0.86, "R-STDP 19.3%  vs  παγωμένο SNN 21.3%   ·   p = 0.70", ha="center", fontsize=38,
             color="#f0883e", weight="bold")
    fig.text(0.5, 0.815, "νεκρές δέσμες LiDAR (0.20), 10 seeds × 30 επεισόδια, διόρθωση Holm", ha="center", fontsize=24)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    return fig_to_img(fig)


@lru_cache(None)
def chart_severity():
    # docs/index.md severity sweep (5 seeds x 10 eps)
    x = [0.10, 0.15, 0.20, 0.30]
    rows = {"Frozen MLP": ([50, 34, 22, 22], "#8b949e", 2.5), "Online MLP": ([44, 32, 16, 30], "#6e7681", 2.5),
            "Frozen SNN": ([42, 30, 20, 12], "#58a6ff", 4.5), "Pure-STDP SNN": ([10, 8, 4, 2], "#484f58", 2.5),
            "R-STDP SNN": ([48, 24, 12, 12], "#f0883e", 4.5), "TM-NORM SNN": ([2, 0, 2, 2], "#30363d", 2.5)}
    fig = new_fig()
    ax = fig.add_axes([0.10, 0.30, 0.66, 0.50])
    for name, (y, c, lw) in rows.items():
        ax.plot(x, y, marker="o", ms=10, lw=lw, color=c, label=name)
    ax.set_xticks(x); ax.set_xlabel("ποσοστό νεκρών δεσμών LiDAR"); ax.set_ylabel("επιτυχία (%)")
    ax.set_ylim(0, 55)
    ax.legend(frameon=False, fontsize=22, loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.text(0.5, 0.86, "Σε καμία ένταση η R-STDP δεν ξεπερνά το παγωμένο SNN", ha="center", fontsize=38,
             color="#f0883e", weight="bold")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    return fig_to_img(fig)


@lru_cache(None)
def chart_energy_small():
    # docs/index.md energy-per-decision table (45 nm), nJ
    labels = ["MLP", "SNN (παγωμένο)", "SNN + R-STDP\n(event-driven)"]
    parts = {"συνάψεις": ([1321.7, 125.6, 125.1], "#1f6feb"), "νευρώνες": ([0, 420.0, 420.0], "#3fb950"),
             "κωδικοποιητής": ([0, 4.2, 4.2], "#8b949e"), "μάθηση": ([0, 0, 747.3], "#a371f7")}
    fig = plt.figure(figsize=(7.4, 5.2), dpi=100)
    ax = fig.add_axes([0.33, 0.20, 0.58, 0.58])
    left = np.zeros(3)
    for name, (v, c) in parts.items():
        ax.barh(range(3), v, left=left, color=c, label=name, height=0.6)
        left += np.array(v)
    for i, tot in enumerate(left):
        ax.text(tot + 25, i, f"{tot:.0f}", va="center", fontsize=20)
    ax.set_yticks(range(3)); ax.set_yticklabels(labels, fontsize=19); ax.invert_yaxis()
    ax.set_xlim(0, 1650); ax.set_xlabel("nJ ανά απόφαση (45 nm)", fontsize=19)
    ax.tick_params(labelsize=17)
    ax.legend(frameon=False, fontsize=17, ncol=2, loc="lower center", bbox_to_anchor=(0.30, 1.02))
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    return fig_to_img(fig)


@lru_cache(None)
def chart_alif():
    fig = new_fig()
    ax = fig.add_axes([0.18, 0.28, 0.64, 0.50])
    names = ["Frozen LIF", "Frozen ALIF", "R-STDP + ALIF"]
    vals = [7.0, 17.0, 12.0]
    bars = ax.bar(names, vals, color=["#8b949e", "#3fb950", "#f0883e"], width=0.6)
    for b_, v in zip(bars, vals):
        ax.text(b_.get_x() + b_.get_width() / 2, v + 0.6, f"{v:.0f}%", ha="center", fontsize=30)
    ax.set_ylabel("επιτυχία υπό απώλεια LiDAR (%)"); ax.set_ylim(0, 22)
    fig.text(0.5, 0.84, "+10 μονάδες μόνο από τον νευρώνα", ha="center", fontsize=44, color="#3fb950", weight="bold")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    return fig_to_img(fig)


# ---------------------------------------------------------------- PIL cards
def text_center(d, y, txt, f, fill=(230, 237, 243)):
    w = d.textlength(txt, font=f)
    d.text(((W - w) / 2, y), txt, font=f, fill=fill)


@lru_cache(None)
def card_energy():
    c = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(c)
    d.text((120, 200), "10.4×", font=font(FONT_B, 260), fill=COL["succ"])
    d.text((130, 490), "λιγότερες συναπτικές πράξεις", font=font(FONT_B, 58), fill=(230, 237, 243))
    d.text((130, 560), "από το MLP (SynOps)", font=font(FONT_R, 52), fill=(200, 208, 216))
    d.text((130, 660), "2.4× στην πλήρη ενεργειακή λογιστική (45 nm)", font=font(FONT_R, 40), fill=(139, 148, 158))
    fig = chart_energy_small()
    iw, ih = fig.size
    s = min(860 / iw, 620 / ih)
    nw, nh = int(iw * s), int(ih * s)
    x, y = 980, 170 + (600 - nh) // 2
    d.rounded_rectangle((x - 16, y - 16, x + nw + 16, y + nh + 16), 18, outline=(48, 54, 61), width=2)
    c.paste(fig.resize((nw, nh), Image.BICUBIC), (x, y))
    return c


@lru_cache(None)
def card_text(key):
    c = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(c)
    if key == "eprop":
        text_center(d, 170, "e-prop", font(FONT_B, 180), COL["arch"])
        text_center(d, 390, "υλοποιημένο από το μηδέν σε NumPy", font(FONT_B, 60))
        text_center(d, 490, "20 / 20 ίδιες αποφάσεις με το δίκτυο PyTorch", font(FONT_R, 52), (200, 208, 216))
        text_center(d, 560, "μέγιστη αριθμητική διαφορά: 0.0", font(FONT_R, 44), (139, 148, 158))
    elif key == "rigor":
        text_center(d, 160, "10 × 30", font(FONT_B, 190), (88, 166, 255))
        text_center(d, 385, "seeds × επεισόδια ανά σύγκριση", font(FONT_B, 58))
        text_center(d, 480, "διόρθωση Holm–Bonferroni για πολλαπλές συγκρίσεις", font(FONT_R, 50), (200, 208, 216))
        text_center(d, 560, "τα ψευδώς θετικά εντοπίστηκαν και διορθώθηκαν πριν τα πιστέψουμε", font(FONT_R, 42), (139, 148, 158))
    return c


# ---------------------------------------------------------------- overlays
@lru_cache(None)
def caption_layer(kind, text):
    lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    grad = np.zeros((300, W, 4), np.uint8)
    grad[..., 3] = (np.linspace(0, 215, 300) ** 1.2 / 215 ** 0.2).astype(np.uint8)[:, None]
    lay.paste(Image.fromarray(grad, "RGBA"), (0, H - 300))
    d = ImageDraw.Draw(lay)
    tag = TAG[kind]
    fc = font(FONT_B, 34)
    tw = d.textlength(tag, font=fc)
    y0 = H - 200 if text else H - 120
    d.rounded_rectangle((80, y0, 80 + tw + 44, y0 + 56), 28, fill=COL[kind] + (255,))
    d.text((102, y0 + 8), tag, font=fc, fill=(255, 255, 255))
    if text:
        size = 54
        while d.textlength(text, font=font(FONT_B, size)) > W - 180 and size > 30:
            size -= 2
        d.text((82, y0 + 74), text, font=font(FONT_B, size), fill=(0, 0, 0, 160))
        d.text((80, y0 + 72), text, font=font(FONT_B, size), fill=(255, 255, 255))
    return lay


@lru_cache(None)
def watermark():
    lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    txt = "Νευρομορφικός έλεγχος · Unitree Go2 · AI-Hub 2026"
    f = font(FONT_R, 28)
    tw = d.textlength(txt, font=f)
    d.rounded_rectangle((44, 32, 76 + tw, 80), 24, fill=(0, 0, 0, 110))
    d.text((60, 40), txt, font=f, fill=(255, 255, 255, 190))
    return lay


def beat_pulse(t, tau=0.09):
    i = bisect.bisect_right(BEATS, t) - 1
    return 0.0 if i < 0 else math.exp(-(t - BEATS[i]) / tau)


def overlay_common(img, t, seg, u):
    img = img.convert("RGBA")
    img = Image.alpha_composite(img, watermark())
    if seg.get("kind"):
        img = Image.alpha_composite(img, caption_layer(seg["kind"], seg.get("cap", "")))
    pl = beat_pulse(t)
    d = ImageDraw.Draw(img)
    r = 8 + 12 * pl
    d.ellipse((W - 70 - r, 58 - r, W - 70 + r, 58 + r), fill=(255, 255, 255, int(80 + 170 * pl)))
    # no full-screen white flash on cuts (harsh, and rapid full-frame flashing is a
    # photosensitivity risk); the beat is carried by the punch-in zoom instead
    return img.convert("RGB")


# ---------------------------------------------------------------- segment renderers
def render_clip(seg, u, dur, p):
    fr = frames_of(seg["src"])
    a, b = seg["range"]
    b = min(b, len(fr) - 1)
    img = fr[int(round(a + (b - a) * p))]
    # beat punch-in on the cut + a slow continuous push so held shots never look frozen
    zoom = seg.get("zoom", 1.0) * (1 + seg.get("punch", 0.05) * math.exp(-u / 0.12)) * (1 + 0.04 * p)
    return place(cover_blur(img), img, zoom=zoom)


def render_still(seg, u, dur, p):
    img = still(seg["src"])
    zoom = 1.0 + 0.06 * p + seg.get("punch", 0.04) * math.exp(-u / 0.12)
    if seg.get("as_card", True):
        return card(img, zoom=zoom, pan=(-30 * p, 0))
    return place(cover_blur(img), img, zoom=zoom)


def render_anim(seg, u, dur, p):
    img = seg["fn"](p, u, dur, seg)
    z = 1 + seg.get("punch", 0.04) * math.exp(-u / 0.12)
    if z > 1.001:
        c = Image.new("RGB", (W, H), BG)
        return place(c, img, zoom=z)
    return img


def render_static(seg, u, dur, p):
    img = seg["fn"]()
    z = 1.0 + 0.035 * p + seg.get("punch", 0.04) * math.exp(-u / 0.12)
    return place(Image.new("RGB", (W, H), BG), img, zoom=z)


def render_arch(seg, u, dur, p):
    img = still(os.path.join(TMP, "architecture_el.png"))   # Greek version (from the deck's TikZ diagram)
    return card(img, zoom=1.0 + 0.06 * p + 0.04 * math.exp(-u / 0.12), pan=(40 - 80 * p, 0), margin=110)


@lru_cache(None)
def raster_band():
    rng = np.random.default_rng(21)
    return [np.sort(rng.uniform(0, T_FAIL, rng.integers(25, 60))) for _ in range(26)]


def render_title(seg, u, dur, p):
    t = u
    c = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(c, "RGBA")
    pl = beat_pulse(t, 0.14)
    for i, row in enumerate(raster_band()):
        y = 760 + i * 11
        for s in row[(row > t - 4.0) & (row <= t)]:
            x = W - 90 - (t - s) * 430
            a = int(90 + 165 * math.exp(-(t - s) / 0.35))
            # on each drum hit the whole raster flares warm, then cools back to blue
            q = 0.45 * pl   # gentle warm tint on each drum hit, no strobing
            col = (int(88 + 167 * q), int(166 + 45 * q), int(255 - 194 * q), min(255, int(a + 40 * pl)))
            d.line((x, y, x, y + 7), fill=col, width=3)

    def appear(beat_idx):
        return max(0.0, min(1.0, (t - BEATS[beat_idx]) / 0.35)) if t >= BEATS[beat_idx] else 0.0

    lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    dl = ImageDraw.Draw(lay)
    a1, a2, a3, a4 = appear(0), appear(4), appear(8), appear(12)
    ft = font(FONT_B, 104)
    for txt, y, a in (("Νευρομορφικός Έλεγχος Ρομπότ", 190, a1), ("Εμπνευσμένος από Memristors", 310, a2)):
        w_ = dl.textlength(txt, font=ft)
        dl.text(((W - w_) / 2, y + 20 * (1 - a)), txt, font=ft, fill=(255, 255, 255, int(255 * a)))
    fs = font(FONT_R, 44)
    txt = "Spiking νευρωνικά δίκτυα και online μάθηση στο τετράποδο Unitree Go2"
    w_ = dl.textlength(txt, font=fs)
    dl.text(((W - w_) / 2, 470), txt, font=fs, fill=(88, 166, 255, int(255 * a3)))
    fn_ = font(FONT_R, 38)
    txt = "Κωνσταντίνος Κανελλόπουλος  ·  ΗΜΤΥ, Πανεπιστήμιο Πατρών  ·  Διαγωνισμός ΤΝ AI-Hub 2026"
    w_ = dl.textlength(txt, font=fn_)
    dl.text(((W - w_) / 2, 590), txt, font=fn_, fill=(200, 208, 216, int(255 * a4)))
    c = Image.alpha_composite(c.convert("RGBA"), lay).convert("RGB")
    fade_in = min(1.0, t / 0.6)
    return Image.blend(Image.new("RGB", (W, H), (0, 0, 0)), c, fade_in)


def render_fail_title(seg, u, dur, p):
    g = np.linspace(0, 1, H)[:, None]
    arr = np.zeros((H, W, 3), np.uint8)
    arr[..., 0] = (90 * (1 - g) + 12 * g).astype(np.uint8)
    arr[..., 1] = (14 * (1 - g) + 16 * g).astype(np.uint8)
    arr[..., 2] = (18 * (1 - g) + 24 * g).astype(np.uint8)
    c = Image.fromarray(arr)
    d = ImageDraw.Draw(c)
    z = 1 + 0.10 * math.exp(-u / 0.12)
    text_center(d, 330 - 20 * (z - 1) * 10, "ΑΠΟΤΥΧΙΕΣ", font(FONT_B, int(190 * z)), (255, 255, 255))
    text_center(d, 560, "& πολυπλοκότητα", font(FONT_R, 76), (255, 180, 170))
    return c


def render_end(seg, u, dur, p):
    c = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(c)
    text_center(d, 250, "Όλη η δουλειά, ανοιχτά:", font(FONT_R, 56), (200, 208, 216))
    text_center(d, 340, "kostantinoskanell.github.io/thesis", font(FONT_B, 92), (88, 166, 255))
    text_center(d, 520, "Κωνσταντίνος Κανελλόπουλος", font(FONT_B, 64), (255, 255, 255))
    text_center(d, 610, "ΗΜΤΥ, Πανεπιστήμιο Πατρών  ·  Διαγωνισμός ΤΝ AI-Hub 2026", font(FONT_R, 44), (139, 148, 158))
    fade = min(1.0, max(0.0, (dur - u) / 1.2))
    fin = min(1.0, u / 0.25)
    return Image.blend(Image.new("RGB", (W, H), (0, 0, 0)), c, fade * fin)


# ---------------------------------------------------------------- timeline
def build_timeline():
    segs = []

    def add(start_beat, n_beats, **kw):
        s = dict(kw)
        s["start"], s["end"] = BEATS[start_beat], BEATS[start_beat + n_beats]
        segs.append(s)
        return start_beat + n_beats

    segs.append(dict(start=0.0, end=T_FAIL, render=render_title))

    F = dict(flash=0.45, punch=0.07)
    b = B_FAIL
    b = add(b, 2, render=render_fail_title, **F)
    b = add(b, 4, render=render_clip, src=HI("crouch"), range=(0, 60), kind="fail",
            cap="Τοπικό βέλτιστο: αντί να περπατήσει, «σωριάζεται»", **F)
    b = add(b, 4, render=render_anim, fn=anim_alif, kind="arch", cap="Νευρώνας ALIF: το κατώφλι ανεβαίνει μετά από κάθε παλμό", **F)
    b = add(b, 2, render=render_clip, src=A("M5_full_comparison", "tm-norm_snn.gif"), range=(70, 100), kind="fail",
            cap="TM-NORM: σύγκρουση με εμπόδιο", **F)
    b = add(b, 2, render=render_anim, fn=anim_raster, kind="arch", cap="Η πληροφορία ταξιδεύει ως παλμοί (spikes)", **F)
    b = add(b, 4, render=render_anim, fn=anim_encoding, kind="arch", cap="Κωδικοποίηση LiDAR σε παλμούς", **F)
    b = add(b, 4, render=render_clip, src=A("M5_full_comparison", "r-stdp_snn.gif"), range=(70, 144), kind="fail",
            cap="R-STDP με νεκρές δέσμες LiDAR: κολλάει στον τοίχο", **F)
    b = add(b, 2, render=render_anim, fn=anim_stdp, kind="arch", cap="STDP: ο χρονισμός των παλμών αλλάζει τις συνάψεις", **F)
    b = add(b, 2, render=render_clip, src=A("M4b_terrain_walk_compare", "snn_frozen_ice.gif"), range=(20, 46), kind="fail",
            cap="Frozen SNN: αποτυχία στον πάγο", **F)
    b = add(b, 4, render=render_anim, fn=anim_threefactor, kind="arch", cap="R-STDP: ίχνος επιλεξιμότητας × ανταμοιβή", **F)
    b = add(b, 4, render=render_clip, src=NEW("purestdp_collision.npz"), range=(120, 184), kind="fail",
            cap="Pure STDP χωρίς ανταμοιβή: σύγκρουση στον τοίχο", **F)
    b = add(b, 4, render=render_arch, kind="arch", cap="Αρχιτεκτονική δύο επιπέδων σε κλειστό βρόχο", **F)
    b = add(b, 2, render=render_clip, src=A("custom_map_demo", "custom_map_frozen_mlp.gif"), range=(40, 85), kind="fail",
            cap="MLP στον χάρτη-τοίχο: σύγκρουση", **F)
    b = add(b, 4, render=render_anim, fn=anim_eprop, kind="arch", cap="e-prop: σήμα μάθησης ανά νευρώνα, όχι ένα καθολικό", **F)
    b = add(b, 4, render=render_static, fn=chart_m5, kind="fail",
            cap="Κύρια σύγκριση: η R-STDP δεν ξεπερνά το παγωμένο δίκτυο", **F)
    b = add(b, 4, render=render_static, fn=chart_severity, kind="fail",
            cap="Σάρωση σοβαρότητας: το ίδιο σε κάθε ένταση της μετατόπισης", **F)
    b = add(b, 4, render=render_static, fn=chart_shift, kind="fail",
            cap="Η τίμια απάντηση: καμία σημαντική νίκη σε 6 τύπους μετατόπισης", **F)
    montage_f = [(HI("crouch"), (40, 55)), (A("M5_full_comparison", "tm-norm_snn.gif"), (90, 100)),
                 (A("M5_full_comparison", "r-stdp_snn.gif"), (130, 144)), (A("M4b_terrain_walk_compare", "snn_frozen_ice.gif"), (40, 46)),
                 (NEW("purestdp_collision.npz"), (170, 184)), (A("custom_map_demo", "custom_map_frozen_mlp.gif"), (75, 85)),
                 (HI("crouch"), (5, 20)), (NEW("purestdp_collision.npz"), (150, 165))]
    for src, rg in montage_f:
        b = add(b, 1, render=render_clip, src=src, range=rg, kind="fail", cap="", flash=0.55, punch=0.10)
    assert b == B_TURN, b

    S = dict(flash=0.15, punch=0.035)
    b = B_TURN
    b = add(b, 8, render=render_clip, src=HI("dagger_v3"), range=(0, 93), kind="succ",
            cap="Βάδισμα του Go2 με spiking δίκτυο: το πρώτο που βρήκαμε στη βιβλιογραφία", big="ΑΠΟΤΕΛΕΣΜΑΤΑ", flash=0.5, punch=0.08)
    b = add(b, 4, render=render_clip, src=A("P1_go2_mujoco", "stand.gif"), range=(0, 29), kind="succ", zoom=1.0,
            cap="Θεμέλια: το Go2 σε πλήρη δυναμική MuJoCo", **S)
    b = add(b, 4, render=render_clip, src=A("D3a_policy_export_windows", "walk_windows.gif"), range=(20, 40), kind="succ",
            cap="Πολιτική βάδισης PPO, εκπαιδευμένη από το μηδέν", **S)
    b = add(b, 4, render=render_clip, src=A("M1b_expert", "episode.gif"), range=(0, 41), kind="succ",
            cap="Ο «δάσκαλος» A* για μάθηση με μίμηση (DAgger)", **S)
    b = add(b, 8, render=render_clip, src=A("M3_snn_pretrain_go2", "snn_episode.gif"), range=(0, 251), kind="succ",
            cap="Το spiking δίκτυο πλοηγείται μέχρι τον στόχο", **S)
    b = add(b, 8, render=render_clip, src=A("D3_go2_nav_env", "nav_episode.gif"), range=(0, 142), kind="succ",
            cap="Πλοήγηση ανάμεσα σε εμπόδια με LiDAR", **S)
    b = add(b, 8, render=render_clip, src=NEW("frozensnn_reached_hires.npz"), range=(0, 239), kind="succ",
            cap="Χάρτης-τοίχος: το SNN βρίσκει το κενό (84% επιτυχία)", **S)
    b = add(b, 4, render=render_clip, src=A("custom_map_demo", "custom_map_rstdp_snn.gif"), range=(120, 255), kind="succ",
            cap="R-STDP στον ίδιο χάρτη: φτάνει στον στόχο", **S)
    b = add(b, 8, render=render_clip, src=A("M4b_terrain_walk_compare", "snn_rstdp_sand.gif"), range=(0, 125), kind="succ",
            cap="Άμμος: το ρομπότ φτάνει στον στόχο", **S)
    b = add(b, 8, render=render_clip, src=A("M4b_terrain_walk_compare", "mlp_ice.gif"), range=(0, 87), kind="succ",
            cap="Πάγος: το ρομπότ φτάνει στον στόχο", **S)
    b = add(b, 4, render=render_clip, src=A("M4b_terrain_walk_compare", "snn_frozen_sand.gif"), range=(0, 78), kind="succ",
            cap="Frozen SNN στην άμμο: στόχος", **S)
    b = add(b, 4, render=render_clip, src=A("M4b_terrain_walk_compare", "mlp_sand.gif"), range=(0, 68), kind="succ",
            cap="MLP baseline στην άμμο: στόχος", **S)
    b = add(b, 8, render=render_static, fn=card_energy, kind="res",
            cap="Ενέργεια: 10.4× λιγότερες συναπτικές πράξεις από το MLP", **S)
    b = add(b, 8, render=render_clip, src=HI("sparse_t5_v3"), range=(0, 93), kind="succ",
            cap="Αραιό SNN βάδισης (T=5): 1.03× αποδοτικότερο από το MLP", **S)
    b = add(b, 8, render=render_static, fn=chart_alif, kind="res",
            cap="Η ανθεκτικότητα προέρχεται από τον νευρώνα ALIF", **S)
    b = add(b, 8, render=render_static, fn=lambda: card_text("eprop"), kind="res",
            cap="e-prop υλοποιημένο από το μηδέν, ελεγμένο αριθμητικά", **S)
    b = add(b, 8, render=render_static, fn=lambda: card_text("rigor"), kind="res",
            cap="Αυστηρή μεθοδολογία: κάθε ισχυρισμός ελέγχεται", **S)
    montage_s = [(HI("dagger_v3"), (100, 123)), (NEW("frozensnn_reached_hires.npz"), (216, 239)),
                 (A("M4b_terrain_walk_compare", "snn_rstdp_sand.gif"), (102, 125)), (A("D3a_policy_export_windows", "walk_windows.gif"), (60, 73)),
                 (A("D3_go2_nav_env", "nav_episode.gif"), (120, 142)), (HI("sparse_t5_v3"), (100, 123)),
                 (A("M3_snn_pretrain_go2", "snn_episode.gif"), (228, 251)), (HI("dagger_v3"), (150, 173))]
    for src, rg in montage_s:
        b = add(b, 2, render=render_clip, src=src, range=rg, kind="succ", cap="", flash=0.3, punch=0.06)
    assert b == B_SUCC_END, b

    add(B_SUCC_END, B_END - B_SUCC_END, render=render_end)
    return segs


def render_frame(segs, starts, t):
    k = max(0, bisect.bisect_right(starts, t) - 1)
    seg = segs[k]
    dur = seg["end"] - seg["start"]
    u = t - seg["start"]
    p = min(1.0, max(0.0, u / dur))
    img = seg["render"](seg, u, dur, p)
    if seg["render"] in (render_title, render_end):
        return img
    img = overlay_common(img, t, seg, u)
    if seg.get("big"):
        a = max(0.0, 1 - u / (2 * (BEATS[B_TURN + 1] - BEATS[B_TURN])))
        if a > 0:
            lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            dl = ImageDraw.Draw(lay)
            fb = font(FONT_B, 200)
            w_ = dl.textlength(seg["big"], font=fb)
            dl.text(((W - w_) / 2 + 6, 386), seg["big"], font=fb, fill=(0, 0, 0, int(160 * a)))
            dl.text(((W - w_) / 2, 380), seg["big"], font=fb, fill=(255, 255, 255, int(255 * a)))
            img = Image.alpha_composite(img.convert("RGBA"), lay).convert("RGB")
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stills", type=float, nargs="*")
    args = ap.parse_args()
    segs = build_timeline()
    starts = [s["start"] for s in segs]
    print(f"segments: {len(segs)}  fail {T_FAIL:.3f}s  turn {T_TURN:.3f}s  succ_end {T_SUCC_END:.3f}s  end {T_END:.3f}s")

    if args.stills:
        os.makedirs(os.path.join(TMP, "stills"), exist_ok=True)
        for t in args.stills:
            render_frame(segs, starts, t).save(os.path.join(TMP, "stills", f"t{t:07.3f}.png"))
        print("stills written")
        return

    n = int(math.ceil(T_END * FPS))
    fade_d = T_END - T_SUCC_END
    cmd = [FF, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
           "-t", f"{T_END:.3f}", "-i", SONG, "-map", "0:v", "-map", "1:a",
           "-af", f"afade=t=out:st={T_SUCC_END:.3f}:d={fade_d:.3f}",
           "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-shortest", OUT]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i in range(n):
        proc.stdin.write(render_frame(segs, starts, i / FPS).tobytes())
        if i % 150 == 0:
            print(f"  frame {i}/{n}", flush=True)
    proc.stdin.close()
    proc.wait()
    print(f"wrote {OUT} ({n} frames, {n / FPS:.2f}s)")


if __name__ == "__main__":
    main()
