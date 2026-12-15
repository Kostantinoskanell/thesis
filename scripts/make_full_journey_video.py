"""Full (~12 min, 1080p, H.264, 25 fps) thesis-journey video: every visual topic in the archive, with captions.

Companion of `make_short_journey_video.py` (which it imports for GIF loading only and does not change).

* Layout is written in 1280x720 *logical* coordinates and drawn K = 1.5 times larger (1920x1080) through
  the `SDraw` proxy, so text and boxes are crisp at 1080p; clips are fitted at full physical resolution.
* Every GIF plays WHOLE: an integer number of complete loops, at least MIN_READ_S on screen, never
  cut mid-clip. In two-panel scenes each panel plays an integer number of complete loops and then holds
  its last frame until the longer panel has finished (logged per scene).
* MP4 clips (`kind="video"`, the LC5 favourites in media/hq_clips/) play exactly once, start to end, at their
  own 25 fps (= the output rate, so frame for frame).
* 15 Dec update: four new chapters (FPGA F3-F5; V3.1 closed loop + I3 dead leg; T1/T1C terrain walker;
  LC5 full stack with the favourite clips) and a next-steps card (I8-I11). The three animations in
  docs/meeting_hatzilygeroudis/visuals/ were audited and NOT used (wrong numbers, see media/VIDEO_UPDATE_PROGRESS.md).
* Every scene has a title, a plain-language line ("what to look at") and one key number. Numbers come
  only from the archive READMEs, ROADMAP.md and docs/DIARY_SHORT.md (audited values win). Selected,
  single-episode, exploratory and analytic items carry a badge saying so.
* Four new explanatory animations are drawn here with PIL: project timeline, control pipeline,
  spiking-RMA pathways with the X2/X3 finding, and energy per decision.
* `--lang el` renders Greek captions (Segoe UI / Arial have Greek glyphs).
* Also writes the archive visual inventory (media/video_coverage.md and docs/VIDEO_COVERAGE.md).

Outputs are .mp4 files under media/ (git-ignored; never commit them).

Usage:
  python scripts/make_full_journey_video.py                 # English + Greek + coverage
  python scripts/make_full_journey_video.py --lang en       # one language
  python scripts/make_full_journey_video.py --plan          # scene plan + coverage only, no render
"""
from __future__ import annotations

import argparse
import math
import subprocess
import sys
import unicodedata
from datetime import date
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_short_journey_video as short  # noqa: E402  (load_frames, fit, SCENES)

W, H, FPS = 1280, 720, 25   # W, H = logical layout size
K = 1.5                      # logical -> physical scale
PW, PH = int(W * K), int(H * K)  # 1920 x 1080 output
MIN_READ_S = short.MIN_READ_S  # 7 s: minimum on-screen time per clip, reached with whole loops
BG = (16, 20, 28)
PANEL = (28, 34, 46)
FG = (235, 238, 245)
ACC = (110, 190, 255)
DIM = (150, 160, 175)
NUM = (255, 214, 102)
GOOD = (120, 210, 140)
BAD = (240, 110, 100)
GREY = (120, 128, 140)

FONT_DIR = Path("C:/Windows/Fonts")
_FONTS: dict = {}


class SFont:
    """A font addressed by its logical size; `.f` is the real font at K x that size."""

    def __init__(self, f):
        self.f = f


def F(size: int, bold: bool = False):
    key = (size, bold)
    if key not in _FONTS:
        names = ["segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"] if bold else \
                ["segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"]
        f = None
        for n in names:
            for cand in (FONT_DIR / n, n):
                try:
                    f = ImageFont.truetype(str(cand), int(round(size * K)))
                    break
                except OSError:
                    continue
            if f:
                break
        _FONTS[key] = SFont(f or ImageFont.load_default())
    return _FONTS[key]


class SDraw:
    """ImageDraw proxy: takes logical (1280x720) coordinates and draws K times larger."""

    def __init__(self, im):
        self.d = ImageDraw.Draw(im)

    @staticmethod
    def _p(xy):
        xy = list(xy)
        if xy and isinstance(xy[0], (tuple, list)):
            return [(x * K, y * K) for x, y in xy]
        return [v * K for v in xy]

    @staticmethod
    def _w(width):
        return max(1, int(round(width * K)))

    def text(self, xy, s, font, fill):
        self.d.text((xy[0] * K, xy[1] * K), s, font=font.f, fill=fill)

    def textlength(self, s, font):
        return self.d.textlength(s, font=font.f) / K

    def rectangle(self, xy, fill=None, outline=None, width=1):
        self.d.rectangle(self._p(xy), fill=fill, outline=outline, width=self._w(width))

    def rounded_rectangle(self, xy, radius=0, fill=None, outline=None, width=1):
        self.d.rounded_rectangle(self._p(xy), radius=radius * K, fill=fill, outline=outline, width=self._w(width))

    def line(self, xy, fill=None, width=1):
        self.d.line(self._p(xy), fill=fill, width=self._w(width))

    def polygon(self, xy, fill=None):
        self.d.polygon(self._p(xy), fill=fill)

    def ellipse(self, xy, fill=None, outline=None, width=1):
        self.d.ellipse(self._p(xy), fill=fill, outline=outline, width=self._w(width))


def new_canvas(w, h):
    """Physical image for a logical w x h area."""
    return Image.new("RGB", (int(round(w * K)), int(round(h * K))), BG)


def upper(text):
    """Upper-case; Greek capitals drop the tonos accent (typographic convention)."""
    return unicodedata.normalize("NFC", unicodedata.normalize("NFD", text.upper()).replace("\u0301", ""))


def L(x, lang):
    """Pick a language from a {'en','el'} dict (plain strings pass through)."""
    if isinstance(x, dict):
        return x.get(lang) or x["en"]
    return x


# --------------------------------------------------------------------------------------------
# Text
# --------------------------------------------------------------------------------------------
UI = {
    "chapter": {"en": "Chapter", "el": "Κεφάλαιο"},
}
BADGES = {
    "audited": {"en": "AUDITED", "el": "ΕΛΕΓΜΕΝΟ"},
    "selected": {"en": "SELECTED EPISODE", "el": "ΕΠΙΛΕΓΜΕΝΟ ΕΠΕΙΣΟΔΙΟ"},
    "selected_div": {"en": "SELECTED DIVERGENT EPISODE", "el": "ΕΠΙΛΕΓΜΕΝΟ ΑΠΟΚΛΙΝΟΝ ΕΠΕΙΣΟΔΙΟ"},
    "best": {"en": "SELECTED BEST CASE", "el": "ΕΠΙΛΕΓΜΕΝΗ ΚΑΛΥΤΕΡΗ ΠΕΡΙΠΤΩΣΗ"},
    "allfail": {"en": "SELECTED ALL-FAIL EPISODE", "el": "ΕΠΙΛΕΓΜΕΝΟ ΕΠΕΙΣΟΔΙΟ ΟΛΙΚΗΣ ΑΠΟΤΥΧΙΑΣ"},
    "exploratory": {"en": "EXPLORATORY · SELECTED", "el": "ΔΙΕΡΕΥΝΗΤΙΚΟ · ΕΠΙΛΕΓΜΕΝΟ"},
    "analytic": {"en": "ANALYTIC ESTIMATE", "el": "ΑΝΑΛΥΤΙΚΗ ΕΚΤΙΜΗΣΗ"},
    "csim": {"en": "C-SIMULATION, NOT SYNTHESISED", "el": "ΜΟΝΟ C-ΠΡΟΣΟΜΟΙΩΣΗ"},
    "prereg": {"en": "PRE-REGISTERED", "el": "ΠΡΟΚΑΤΑΧΩΡΗΜΕΝΟ"},
    "failure": {"en": "FAILURE · REPLAY", "el": "ΑΠΟΤΥΧΙΑ · ΑΝΑΠΑΡΑΓΩΓΗ"},
    "few": {"en": "3 TEST EPISODES", "el": "3 ΕΠΕΙΣΟΔΙΑ ΔΟΚΙΜΗΣ"},
    "single": {"en": "SINGLE VERIFICATION EPISODE", "el": "ΕΝΑ ΕΠΕΙΣΟΔΙΟ ΕΛΕΓΧΟΥ"},
    "reference": {"en": "REFERENCE", "el": "ΑΝΑΦΟΡΑ"},
    "illustration": {"en": "ILLUSTRATION", "el": "ΕΠΕΞΗΓΗΣΗ"},
    "selected_clips": {"en": "SELECTED CLIPS", "el": "ΕΠΙΛΕΓΜΕΝΑ ΚΛΙΠ"},
    "diary": {"en": "SOURCE: DIARY", "el": "ΠΗΓΗ: ΗΜΕΡΟΛΟΓΙΟ"},
    "seeds3": {"en": "3 TRAINING SEEDS", "el": "3 SEEDS ΕΚΠΑΙΔΕΥΣΗΣ"},
    "rule": {"en": "FIXED-RULE EPISODE", "el": "ΕΠΕΙΣΟΔΙΟ ΜΕ ΠΡΟΚΑΘΟΡΙΣΜΕΝΟ ΚΑΝΟΝΑ"},
    "tool": {"en": "TOOL REPORTS · NO BOARD", "el": "ΑΝΑΦΟΡΕΣ ΕΡΓΑΛΕΙΩΝ · ΧΩΡΙΣ ΠΛΑΚΕΤΑ"},
    "videogate": {"en": "PRE-SET VIDEO GATE", "el": "ΠΡΟΚΑΘΟΡΙΣΜΕΝΟΣ ΕΛΕΓΧΟΣ ΒΙΝΤΕΟ"},
    "favourite": {"en": "SELECTED · FAVOURITE CLIP", "el": "ΕΠΙΛΕΓΜΕΝΟ · ΑΓΑΠΗΜΕΝΟ ΚΛΙΠ"},
    "descriptive": {"en": "DESCRIPTIVE", "el": "ΠΕΡΙΓΡΑΦΙΚΟ"},
    "replay": {"en": "SAME EPISODE · OLD WALKER", "el": "ΙΔΙΟ ΕΠΕΙΣΟΔΙΟ · ΠΑΛΙΟΣ ΒΗΜΑΤΙΣΤΗΣ"},
}

CHAPTERS = [
    {"title": {"en": "Platform and a walking spiking Go2", "el": "Πλατφόρμα και ένα Go2 που περπατά με αιχμές"},
     "dates": {"en": "July 2026", "el": "Ιούλιος 2026"},
     "sub": {"en": "MuJoCo Go2, a conventional walker, and the first spiking gait, including the belly-flop",
             "el": "Go2 στο MuJoCo, ένας συμβατικός βηματιστής και το πρώτο βάδισμα με αιχμές, μαζί με την «κοιλιά στο πάτωμα»"}},
    {"title": {"en": "Terrain and plasticity under rigour", "el": "Έδαφος και πλαστικότητα με αυστηρότητα"},
     "dates": {"en": "July – September 2026", "el": "Ιούλιος – Σεπτέμβριος 2026"},
     "sub": {"en": "Ice, sand and online learning rules, and why 10 seeds changed the story",
             "el": "Πάγος, άμμος και κανόνες online μάθησης, και γιατί οι 10 σπόροι άλλαξαν την ιστορία"}},
    {"title": {"en": "A better teacher and SNN v2", "el": "Καλύτερος δάσκαλος και SNN v2"},
     "dates": {"en": "November 2026", "el": "Νοέμβριος 2026"},
     "sub": {"en": "Predict the movers, feed LiDAR as events, close the gap to the MLP",
             "el": "Πρόβλεψη των κινούμενων εμποδίων, LiDAR ως γεγονότα, κλείσιμο της διαφοράς από το MLP"}},
    {"title": {"en": "Navigation under shifts", "el": "Πλοήγηση υπό μετατοπίσεις"},
     "dates": {"en": "November – December 2026", "el": "Νοέμβριος – Δεκέμβριος 2026"},
     "sub": {"en": "Rotated LiDAR, trap maps, steering bias, crowds and fast movers",
             "el": "Περιστραμμένο LiDAR, χάρτες-παγίδες, πόλωση διεύθυνσης, πλήθος και γρήγορα εμπόδια"}},
    {"title": {"en": "Spiking walker: falls, weak legs, ice, pushes", "el": "Βηματιστής με αιχμές: πτώσεις, αδύναμα πόδια, πάγος, ωθήσεις"},
     "dates": {"en": "November – December 2026", "el": "Νοέμβριος – Δεκέμβριος 2026"},
     "sub": {"en": "The walker in the navigator's simulator, and what breaks it",
             "el": "Ο βηματιστής στον ίδιο προσομοιωτή με τον πλοηγό, και τι τον ρίχνει"}},
    {"title": {"en": "Full stack: navigator + walker", "el": "Πλήρης στοίβα: πλοηγός + βηματιστής"},
     "dates": {"en": "December 2026", "el": "Δεκέμβριος 2026"},
     "sub": {"en": "Both layers spiking, in closed loop", "el": "Και τα δύο επίπεδα με αιχμές, σε κλειστό βρόχο"}},
    {"title": {"en": "Memristive devices and the FPGA path", "el": "Memristors και η πορεία προς FPGA"},
     "dates": {"en": "November – December 2026", "el": "Νοέμβριος – Δεκέμβριος 2026"},
     "sub": {"en": "Learning on few-level devices; int8 and a bit-exact HLS engine",
             "el": "Μάθηση σε διατάξεις λίγων επιπέδων· int8 και μηχανή HLS ακριβής ως το bit"}},
    {"title": {"en": "Spiking RMA and the honest controls", "el": "Spiking RMA και οι έντιμοι έλεγχοι"},
     "dates": {"en": "December 2026", "el": "Δεκέμβριος 2026"},
     "sub": {"en": "Freeze the weights, estimate the shift, then test what really does the work (X2, X3)",
             "el": "Πάγωμα βαρών, εκτίμηση της μετατόπισης, και μετά έλεγχος του τι πραγματικά δουλεύει (X2, X3)"}},
    {"title": {"en": "FPGA: real synthesis, and the walker on chip", "el": "FPGA: πραγματική σύνθεση, και ο βηματιστής σε υλικό"},
     "dates": {"en": "12 – 13 December 2026", "el": "12 – 13 Δεκεμβρίου 2026"},
     "sub": {"en": "Vitis HLS + Vivado place-and-route, narrow integer types, a bit-exact walker IP. No board yet.",
             "el": "Vitis HLS + χωροθέτηση/δρομολόγηση Vivado, στενοί ακέραιοι τύποι, IP βηματιστή ακριβές ως το bit. Χωρίς πλακέτα ακόμη."}},
    {"title": {"en": "Closing the loop, and a dead leg", "el": "Κλείσιμο του βρόχου, και ένα νεκρό πόδι"},
     "dates": {"en": "13 – 14 December 2026", "el": "13 – 14 Δεκεμβρίου 2026"},
     "sub": {"en": "A gated closed-loop estimator with a safety monitor (V3.1); can anything walk on a dead leg (I3)?",
             "el": "Εκτιμητής κλειστού βρόχου με πύλες και επιτηρητή ασφαλείας (V3.1)· μπορεί κάτι να περπατήσει με νεκρό πόδι (I3);"}},
    {"title": {"en": "A spiking walker on stairs and rough ground", "el": "Βηματιστής με αιχμές σε σκάλες και ανώμαλο έδαφος"},
     "dates": {"en": "December 2026 (final evaluation 15 Dec)", "el": "Δεκέμβριος 2026 (τελική αξιολόγηση 15 Δεκ.)"},
     "sub": {"en": "Isaac Lab teacher, a DAgger-distilled spiking student S*, checked in a second simulator (T1, T1C)",
             "el": "Δάσκαλος στο Isaac Lab, μαθητής με αιχμές S* μέσω DAgger, έλεγχος σε δεύτερο προσομοιωτή (T1, T1C)"}},
    {"title": {"en": "Full stack with the terrain walker", "el": "Πλήρης στοίβα με τον βηματιστή εδάφους"},
     "dates": {"en": "15 December 2026", "el": "15 Δεκεμβρίου 2026"},
     "sub": {"en": "SNN v2 navigator + spiking walker S* in MuJoCo, among static and moving obstacles (L-C5)",
             "el": "Πλοηγός SNN v2 + βηματιστής με αιχμές S* στο MuJoCo, ανάμεσα σε σταθερά και κινούμενα εμπόδια (L-C5)"}},
]


def S(kind, **kw):
    kw["kind"] = kind
    return kw


# Scene list. ch = chapter index (None = intro / outro). src paths are relative to the repo root.
SCENES = [
    # ---------------------------------------------------------------- intro
    S("card", ch=None, secs=5,
      title={"en": "Neuromorphic control for a Go2 quadruped",
             "el": "Νευρομορφικός έλεγχος για το τετράποδο Go2"},
      lines=[{"en": "Spiking navigator + spiking walker · online adaptation · memristive devices · FPGA path",
              "el": "Πλοηγός με αιχμές + βηματιστής με αιχμές · online προσαρμογή · memristors · πορεία προς FPGA"},
             {"en": "The full thesis journey, July – December 2026",
              "el": "Όλη η διαδρομή της διπλωματικής, Ιούλιος – Δεκέμβριος 2026"},
             {"en": "Numbers come from the audited archive. Selected and exploratory clips are labelled.",
              "el": "Οι αριθμοί προέρχονται από το ελεγμένο αρχείο. Τα επιλεγμένα και διερευνητικά κλιπ σημειώνονται."}]),
    S("diagram", ch=None, secs=10, draw="timeline", date={"en": "Jul – Dec 2026", "el": "Ιούλ – Δεκ 2026"},
      title={"en": "Six months in one picture", "el": "Έξι μήνες σε μία εικόνα"},
      what={"en": "Milestones in order. August and October have no diary entries.",
            "el": "Τα ορόσημα με τη σειρά. Ο Αύγουστος και ο Οκτώβριος δεν έχουν εγγραφές στο ημερολόγιο."},
      badge="diary",
      num={"en": "Sources: docs/DIARY_SHORT.md (after the 8 Dec audit) and the archive READMEs for 12–15 Dec.",
           "el": "Πηγές: docs/DIARY_SHORT.md (μετά τον έλεγχο της 8ης Δεκ.) και τα README του αρχείου για 12–15 Δεκ."}),
    S("diagram", ch=None, secs=10, draw="pipeline", date={"en": "the system", "el": "το σύστημα"},
      title={"en": "How the robot is controlled", "el": "Πώς ελέγχεται το ρομπότ"},
      what={"en": "The navigator decides where to go 25 times a second; the walker turns each command into leg motion.",
            "el": "Ο πλοηγός αποφασίζει πού θα πάει 25 φορές το δευτερόλεπτο· ο βηματιστής κάνει κάθε εντολή κίνηση ποδιών."},
      badge="audited",
      num={"en": "SNN v2: 80.9 % success at 881 nJ per decision; spiking walker 26.3 nJ per step (analytic int8 model).",
           "el": "SNN v2: 80,9 % επιτυχία με 881 nJ ανά απόφαση· βηματιστής 26,3 nJ ανά βήμα (αναλυτικό μοντέλο int8)."}),

    # ---------------------------------------------------------------- ch 1
    S("chapter", ch=0),
    S("gif", ch=0, src="archive/D2_go2_rl_go2model/walk.gif", date={"en": "Jul 2026", "el": "Ιούλ 2026"},
      title={"en": "Platform: the Go2 in MuJoCo", "el": "Πλατφόρμα: το Go2 στο MuJoCo"},
      what={"en": "A conventional (MLP) PPO walker tracking velocity commands on the full Go2 model: the reference gait.",
            "el": "Ένας συμβατικός (MLP) βηματιστής PPO που ακολουθεί εντολές ταχύτητας στο πλήρες μοντέλο Go2: το βάδισμα αναφοράς."},
      badge="reference",
      num={"en": "PPO, 200 M steps. This is the 'horse' the navigator rides.",
           "el": "PPO, 200 εκατ. βήματα. Αυτό είναι το «άλογο» που καβαλά ο πλοηγός."}),
    S("gif", ch=0, src="archive/L4_gait_check/walk_crouch.gif", date={"en": "Jul 2026", "el": "Ιούλ 2026"},
      title={"en": "Failure: the spiking walker that did not walk", "el": "Αποτυχία: ο βηματιστής με αιχμές που δεν περπάτησε"},
      what={"en": "Direct PPO on a spiking actor: the body drops to the floor and stays there. Watch the trunk height.",
            "el": "Απευθείας PPO σε δίκτυο αιχμών: το σώμα πέφτει στο πάτωμα και μένει εκεί. Δείτε το ύψος του κορμού."},
      badge="failure",
      num={"en": "Trunk 0.40 → 0.11 m in 0.5 s; only 0.49 m travelled in 20 s. The reward looked fine; the video did not.",
           "el": "Κορμός 0,40 → 0,11 m σε 0,5 s· μόλις 0,49 m σε 20 s. Η ανταμοιβή φαινόταν καλή· το βίντεο όχι."}),
    S("gif", ch=0, src="archive/L5_energy/sparse_t5_v3_walk.gif", date={"en": "Jul 2026", "el": "Ιούλ 2026"},
      title={"en": "Success: the first walking spiking Go2", "el": "Επιτυχία: το πρώτο Go2 που περπατά με αιχμές"},
      what={"en": "Distilled from the MLP walker, then DAgger; a firing penalty and T = 5 ticks keep it sparse. Upright trot.",
            "el": "Απόσταξη από τον βηματιστή MLP και μετά DAgger· ποινή πυροδότησης και T = 5 το κρατούν αραιό. Όρθιο τροχάδην."},
      badge="few",
      num={"en": "3/3 episodes walk 20.5 m at 0.34 m height; ≈1.03× cheaper than the MLP, a thin margin.",
           "el": "3/3 επεισόδια περπατούν 20,5 m σε ύψος 0,34 m· ≈1,03× φθηνότερο από το MLP, οριακό περιθώριο."}),

    # ---------------------------------------------------------------- ch 2
    S("chapter", ch=1),
    S("pair", ch=1, src=["archive/M4b_terrain_walk_compare/snn_frozen_ice.gif",
                         "archive/M4b_terrain_walk_compare/snn_rstdp_sand.gif"],
      labels=[{"en": "ICE μ 0.08 · frozen SNN · slips and falls", "el": "ΠΑΓΟΣ μ 0,08 · παγωμένο SNN · γλιστρά και πέφτει"},
              {"en": "SAND μ 1.6 · R-STDP SNN · reaches the goal", "el": "ΑΜΜΟΣ μ 1,6 · R-STDP SNN · φτάνει στον στόχο"}],
      label_col=[BAD, GOOD], date={"en": "Jul – Sep 2026", "el": "Ιούλ – Σεπ 2026"},
      title={"en": "Ice and sand: the navigator on changed ground", "el": "Πάγος και άμμος: ο πλοηγός σε αλλαγμένο έδαφος"},
      what={"en": "Same navigation task on a slippery (blue) and a high-grip (brown) floor. Left: a fall. Right: a verified success.",
            "el": "Ίδια εργασία πλοήγησης σε ολισθηρό (μπλε) και πολύ τραχύ (καφέ) δάπεδο. Αριστερά: πτώση. Δεξιά: επιβεβαιωμένη επιτυχία."},
      badge="selected_clips",
      num={"en": "10 seeds: R-STDP vs frozen SNN on ice (μ 0.28) +5.0, on sand (μ 1.6) +4.3 pts, neither significant. The sand clip is the 6th try.",
           "el": "10 seeds: R-STDP έναντι παγωμένου SNN στον πάγο (μ 0,28) +5,0, στην άμμο (μ 1,6) +4,3 μον., κανένα σημαντικό. Το κλιπ άμμου είναι η 6η προσπάθεια."}),
    S("gif", ch=1, src="archive/P1_powered_retest/learning_curves_sensor_0.2_P1core.gif",
      date={"en": "Sep – Nov 2026", "el": "Σεπ – Νοέ 2026"},
      title={"en": "Plasticity under rigour", "el": "Πλαστικότητα με αυστηρότητα"},
      what={"en": "Success per adaptation episode under 20 % LiDAR dropout: online learning rules against the frozen net.",
            "el": "Επιτυχία ανά επεισόδιο προσαρμογής με 20 % απώλεια LiDAR: κανόνες online μάθησης απέναντι στο παγωμένο δίκτυο."},
      badge="audited",
      num={"en": "10 seeds: R-STDP never beats the frozen SNN (0 of 6 shifts). e-prop +10.1 pts on the older nets, mostly fewer deadlock timeouts.",
           "el": "10 seeds: το R-STDP δεν ξεπερνά ποτέ το παγωμένο SNN (0 από 6). e-prop +10,1 μον. στα παλιά δίκτυα, κυρίως λιγότερα αδιέξοδα."}),

    # ---------------------------------------------------------------- ch 3
    S("chapter", ch=2),
    S("gif", ch=2, src="archive/T1_teacher_v2/compare_seed1013.gif", date={"en": "Nov 2026", "el": "Νοέ 2026"},
      title={"en": "A better teacher: sampling MPC", "el": "Καλύτερος δάσκαλος: MPC με δειγματοληψία"},
      what={"en": "Left: the old A* teacher brakes in a mover's path and is hit at 6.6 s. Right: the MPC predicts the mover and reaches the goal.",
            "el": "Αριστερά: ο παλιός δάσκαλος A* φρενάρει στη διαδρομή εμποδίου και χτυπιέται στα 6,6 s. Δεξιά: το MPC το προβλέπει και φτάνει."},
      badge="selected",
      num={"en": "Velocity-aware MPC teacher: 98/100 successes. It becomes the teacher of the next spiking student.",
           "el": "Δάσκαλος MPC με γνώση ταχυτήτων: 98/100 επιτυχίες. Γίνεται ο δάσκαλος του επόμενου μαθητή με αιχμές."}),
    S("gif", ch=2, src="archive/T2_student_v2/s3_events/s3_events.gif", date={"en": "Nov 2026", "el": "Νοέ 2026"},
      title={"en": "LiDAR as events", "el": "Το LiDAR ως γεγονότα"},
      what={"en": "Rays light up only when nearness changes (red = approaching). The net gets sparse sigma-delta events, not dense frames.",
            "el": "Οι ακτίνες ανάβουν μόνο όταν αλλάζει η εγγύτητα (κόκκινο = πλησιάζει). Το δίκτυο παίρνει αραιά γεγονότα sigma-delta."},
      badge="seeds3",
      num={"en": "Sigma-delta events: 78.2 % vs 73.6 % without motion input (+4.7 pts), 11.8 input events per decision.",
           "el": "Γεγονότα sigma-delta: 78,2 % έναντι 73,6 % χωρίς είσοδο κίνησης (+4,7 μον.), 11,8 γεγονότα ανά απόφαση."}),
    S("gif", ch=2, src="archive/T2_student_v2/s5_dagger/s5_dagger.gif", date={"en": "Nov 2026", "el": "Νοέ 2026"},
      title={"en": "SNN v2: the gap closed", "el": "SNN v2: η διαφορά έκλεισε"},
      what={"en": "Rounds in which the spiking net itself drives and the MPC teacher labels its mistakes (DAgger).",
            "el": "Γύροι όπου οδηγεί το ίδιο το δίκτυο αιχμών και ο δάσκαλος MPC διορθώνει τα λάθη του (DAgger)."},
      badge="audited",
      num={"en": "SNN v2: 80.9 % success (MLP 81.3 %) at 881 nJ per decision.",
           "el": "SNN v2: 80,9 % επιτυχία (MLP 81,3 %) με 881 nJ ανά απόφαση."}),
    S("diagram", ch=2, secs=10, draw="energy", date={"en": "Nov – Dec 2026", "el": "Νοέ – Δεκ 2026"},
      title={"en": "Energy per decision", "el": "Ενέργεια ανά απόφαση"},
      what={"en": "Compute energy of the spiking controllers vs conventional networks (int8, 45 nm analytic model).",
            "el": "Ενέργεια υπολογισμού των ελεγκτών με αιχμές έναντι συμβατικών δικτύων (int8, αναλυτικό μοντέλο 45 nm)."},
      badge="analytic",
      num={"en": "Navigator 2.7× below a dense int8 MLP, but its own sparse 3-bit twin is cheaper still (0.83×).",
           "el": "Ο πλοηγός είναι 2,7× κάτω από πυκνό int8 MLP, αλλά το δικό του αραιό δίδυμο 3-bit είναι ακόμη φθηνότερο (0,83×)."}),

    # ---------------------------------------------------------------- ch 4
    S("chapter", ch=3),
    S("gif", ch=3, src="archive/R4_shifts/gif_e3_lidar_yaw.gif", date={"en": "Nov 2026", "el": "Νοέ 2026"},
      title={"en": "What a LiDAR yaw shift looks like", "el": "Πώς φαίνεται μια στροφή του LiDAR"},
      what={"en": "The sensor is knocked 30° on its mount: the red outline (what the net is told) no longer matches the grey true scan.",
            "el": "Ο αισθητήρας στρίβει 30° στη βάση του: το κόκκινο περίγραμμα (αυτό που «βλέπει» το δίκτυο) δεν ταιριάζει με το γκρι αληθινό."},
      badge="illustration",
      num={"en": "Frozen SNN v2 succeeds 45.4 % under +30° yaw; with the adaptation pathways ≈ 66–68 % (X3).",
           "el": "Το παγωμένο SNN v2 πετυχαίνει 45,4 % με στροφή +30°· με τα μονοπάτια προσαρμογής ≈ 66–68 % (X3)."}),
    S("gif", ch=3, src="archive/P3_adaptation/gif_e1_ep1_vs_ep30_31003_net2.gif", date={"en": "Nov 2026", "el": "Νοέ 2026"},
      title={"en": "Trap maps: learning to escape?", "el": "Χάρτες-παγίδες: μαθαίνει να ξεφεύγει;"},
      what={"en": "A U-shaped trap. Top: frozen net, episodes 1 and 30, both fail. Bottom: threshold adaptation reaches the goal by episode 30.",
            "el": "Παγίδα σε σχήμα U. Πάνω: παγωμένο δίκτυο, επεισόδια 1 και 30, αποτυγχάνει. Κάτω: η προσαρμογή κατωφλίων φτάνει στο 30."},
      badge="best",
      num={"en": "Threshold adaptation: traps +19.9 pts, but about 60 % of that is plain deadlock escape (BL control).",
           "el": "Προσαρμογή κατωφλίων: παγίδες +19,9 μον., αλλά περίπου το 60 % είναι απλή διαφυγή από αδιέξοδο (έλεγχος BL)."}),
    S("gif", ch=3, src="archive/AU_experiment_audit/gifs/P3_adaptation/steer_bias_pc2_net1_seed8005_ep0.gif",
      grid=(3, 2, 2), date={"en": "Nov – Dec 2026", "el": "Νοέ – Δεκ 2026"},
      title={"en": "Steering bias: adaptation can hurt", "el": "Πόλωση διεύθυνσης: η προσαρμογή μπορεί να βλάψει"},
      what={"en": "Steering bias 0.7 rad/s. Frozen (top left) and gated (bottom) weave through; plain threshold adaptation (top right) curves into an obstacle.",
            "el": "Πόλωση 0,7 rad/s. Το παγωμένο (πάνω αριστερά) και το gated (κάτω) περνούν· η απλή προσαρμογή (πάνω δεξιά) πέφτει σε εμπόδιο."},
      badge="audited",
      num={"en": "Plain threshold adaptation: steer bias −25.8 pts. The S4′ gate removes the harm; the S5 integral threshold gains +12.9.",
           "el": "Απλή προσαρμογή κατωφλίων: −25,8 μον. Η πύλη S4′ αφαιρεί τη ζημιά· το ολοκληρωτικό κατώφλι S5 κερδίζει +12,9."}),
    S("gif", ch=3, src="archive/AV_avoidability/gifs/crowd_G1_seed53000_ep0.gif", date={"en": "Dec 2026", "el": "Δεκ 2026"},
      title={"en": "Crowds: timing beats routing", "el": "Πλήθος: ο χρονισμός μετρά περισσότερο από τη διαδρομή"},
      what={"en": "12 movers. All four controllers take almost the same line; only the MPC that sees mover velocities times its last metre and arrives.",
            "el": "12 κινούμενα εμπόδια. Όλοι παίρνουν σχεδόν την ίδια γραμμή· μόνο το MPC που βλέπει ταχύτητες χρονίζει το τελευταίο μέτρο και φτάνει."},
      badge="selected",
      num={"en": "72–96 % of SNN v2's moving collisions are avoidable: an imitation gap between student and teacher.",
           "el": "Το 72–96 % των συγκρούσεων του SNN v2 με κινούμενα εμπόδια αποφεύγεται: κενό μίμησης μαθητή–δασκάλου."}),
    S("gif", ch=3, src="archive/E4_world_shifts/gifs/fast_movers_A_net0_seed53000_ep13.gif", date={"en": "Dec 2026", "el": "Δεκ 2026"},
      title={"en": "Fast movers: nobody adapts", "el": "Γρήγορα εμπόδια: κανείς δεν προσαρμόζεται"},
      what={"en": "Obstacles 5× faster. Five arms take the same path; ThreshAdapt is caught by a sweeping mover, which is timing luck, not avoidance.",
            "el": "Εμπόδια 5× ταχύτερα. Πέντε ελεγκτές παίρνουν την ίδια διαδρομή· το ThreshAdapt πιάνεται από ένα εμπόδιο, θέμα τύχης στον χρονισμό."},
      badge="selected_div",
      num={"en": "Moving collisions 15.5 % → 55.9 %; 10 of 12 plastic cells are equivalent to frozen (±5 pts).",
           "el": "Συγκρούσεις με κινούμενα 15,5 % → 55,9 %· 10 από 12 πλαστικά κελιά ισοδύναμα με το παγωμένο (±5 μον.)."}),

    # ---------------------------------------------------------------- ch 5
    S("chapter", ch=4),
    S("gif", ch=4, src="archive/L9_mujoco_spiking_walker/figures/ho_fwd0.6.gif", date={"en": "Nov 2026", "el": "Νοέ 2026"},
      title={"en": "A sparse spiking walker", "el": "Ένας αραιός βηματιστής με αιχμές"},
      what={"en": "Held-out forward command 0.6 m/s: MLP teacher, spiking walker (T = 2, state carried), CPG variant.",
            "el": "Εντολή εμπρός 0,6 m/s εκτός εκπαίδευσης: δάσκαλος MLP, βηματιστής με αιχμές (T = 2, μεταφορά κατάστασης), παραλλαγή CPG."},
      badge="audited",
      num={"en": "Spiking walker: 0/420 held-out falls at 26.3 nJ per step, 4.8× below the int8 MLP student.",
           "el": "Βηματιστής με αιχμές: 0/420 πτώσεις εκτός εκπαίδευσης με 26,3 nJ ανά βήμα, 4,8× κάτω από τον int8 MLP μαθητή."}),
    S("pair", ch=4, src=["archive/AU_experiment_audit/gifs/L9_mujoco_spiking_walker/l9_float_s0_seed9000_fwd03.gif",
                         "archive/AU_experiment_audit/gifs/L9_mujoco_spiking_walker/l9_dev_L16_fall_s0_seed9000_fwd03.gif"],
      labels=[{"en": "float weights · trots upright", "el": "βάρη float · τροχάδην όρθιο"},
              {"en": "16-level device weights · rolls over", "el": "βάρη σε διάταξη 16 επιπέδων · ανατρέπεται"}],
      label_col=[GOOD, BAD], date={"en": "Nov – Dec 2026", "el": "Νοέ – Δεκ 2026"},
      title={"en": "Failure: the same walker on 16-level devices", "el": "Αποτυχία: ο ίδιος βηματιστής σε διατάξεις 16 επιπέδων"},
      what={"en": "Same episode, same 0.3 m/s command. Only the weights differ: programmed onto 16 conductance levels, it rolls over in 1.3 s.",
            "el": "Ίδιο επεισόδιο, ίδια εντολή 0,3 m/s. Μόνο τα βάρη διαφέρουν: σε 16 επίπεδα αγωγιμότητας ανατρέπεται σε 1,3 s."},
      badge="audited",
      num={"en": "Fix (L9c): train with a simulated noisy 16-level chip in the loop; falls on such chips 15.9 % → 3.0 %.",
           "el": "Λύση (L9c): εκπαίδευση με προσομοιωμένο θορυβώδες τσιπ 16 επιπέδων στον βρόχο· πτώσεις 15,9 % → 3,0 %."}),
    S("gif", ch=4, src="archive/LB_weak_leg/gifs/rl06_latL_all_fall_s0_b0_e16.gif", grid=(4, 2, 2),
      date={"en": "Dec 2026", "el": "Δεκ 2026"},
      title={"en": "Weak leg: every arm falls", "el": "Αδύναμο πόδι: όλοι πέφτουν"},
      what={"en": "Rear-left leg at 60 % strength, step left at 0.4 m/s. All four arms lean onto the weak side and roll over (2.6–4.6 s).",
            "el": "Πίσω αριστερό πόδι στο 60 %, βήμα αριστερά 0,4 m/s. Και οι τέσσερις γέρνουν προς την αδύναμη πλευρά και ανατρέπονται (2,6–4,6 s)."},
      badge="allfail",
      num={"en": "No online rule adapts the walker (reward-modulated: +29.4 pts failure, harm). Only a DR-trained walker helps: −15.8.",
           "el": "Κανένας online κανόνας δεν προσαρμόζει τον βηματιστή (+29,4 μον. αποτυχίες, βλάβη). Βοηθά μόνο ο εκπαιδευμένος με DR: −15,8."}),
    S("gif", ch=4, src="archive/E2b_body_shifts/gifs/terrain_A_net0_seed9200_ep0.gif", date={"en": "Dec 2026", "el": "Δεκ 2026"},
      title={"en": "Ice under the navigator", "el": "Πάγος κάτω από τον πλοηγό"},
      what={"en": "Friction 0.2 from 3 s. Frozen (left) slips and falls at 11.0 s; the threshold-adaptation arms share one path and reach the goal.",
            "el": "Τριβή 0,2 από τα 3 s. Το παγωμένο (αριστερά) γλιστρά και πέφτει στα 11,0 s· οι ελεγκτές κατωφλίων φτάνουν στον στόχο."},
      badge="selected",
      num={"en": "Over all episodes no arm helps on ice (E2b: ThreshAdapt +0.3, D34 −0.8 pts, not significant).",
           "el": "Σε όλα τα επεισόδια κανένας ελεγκτής δεν βοηθά στον πάγο (E2b: ThreshAdapt +0,3, D34 −0,8 μον., μη σημαντικά)."}),
    S("gif", ch=4, src="archive/LRTMA_locomotion/gifs/gif_05_ice015_and_int8.gif", date={"en": "Dec 2026", "el": "Δεκ 2026"},
      title={"en": "Ice under the walker", "el": "Πάγος κάτω από τον βηματιστή"},
      what={"en": "Friction 0.15. L-RSTDP slips out at 5.0 s, Frozen at 8.5 s; the estimator arms walk 6 m straight. Bottom: ice estimate and spikes.",
            "el": "Τριβή 0,15. Το L-RSTDP γλιστρά στα 5,0 s, το παγωμένο στα 8,5 s· οι ελεγκτές με εκτιμητή περπατούν 6 m ευθεία."},
      badge="selected",
      num={"en": "The gain acts through a hand-designed compensator (X2). On ice the one-line heuristic hurts (+3.3 pts failure).",
           "el": "Το κέρδος περνά από χειροποίητο αντισταθμιστή (X2). Στον πάγο η ευρετική μίας γραμμής βλάπτει (+3,3 μον. αποτυχίες)."}),
    S("gif", ch=4, src="archive/LRTMA_locomotion/push_recovery/gif_push_01_walk_kick_150N.gif",
      date={"en": "Dec 2026", "el": "Δεκ 2026"},
      title={"en": "Pushes: a 150 N kick", "el": "Ωθήσεις: κλοτσιά 150 N"},
      what={"en": "Lateral kick while walking. Frozen and L-ReS-RMA flip over (~4.1 s); the arms with the spiking push reflex (VSR) keep walking.",
            "el": "Πλευρική κλοτσιά ενώ περπατά. Το παγωμένο και το L-ReS-RMA ανατρέπονται (~4,1 s)· όσοι έχουν το αντανακλαστικό VSR συνεχίζουν."},
      badge="exploratory",
      num={"en": "Overall survival: VSR 44.1 % vs MLP teacher 48.7 %. The reflex was designed after seeing the data.",
           "el": "Συνολική επιβίωση: VSR 44,1 % έναντι 48,7 % του δασκάλου MLP. Το αντανακλαστικό σχεδιάστηκε αφού είδαμε τα δεδομένα."}),
    S("gif", ch=4, src="archive/X2_pathwayA_controls/gifs/weak_FR_0.5_rescue.gif", grid=(4, 2, 2),
      date={"en": "8 Dec 2026", "el": "8 Δεκ 2026"},
      title={"en": "X2: weak leg, checked honestly", "el": "X2: αδύναμο πόδι, έντιμος έλεγχος"},
      what={"en": "Front-right leg at 50 % (red), turn in place. Frozen (top left) falls at 13.9 s; heuristic, constant boost and oracle stay up.",
            "el": "Μπροστινό δεξί πόδι στο 50 % (κόκκινο), στροφή επί τόπου. Το παγωμένο (πάνω αριστερά) πέφτει στα 13,9 s· οι υπόλοιποι μένουν όρθιοι."},
      badge="prereg",
      num={"en": "One-line heuristic: −18.6 pts task failure = 77 % of the oracle gain. A fixed stiffness boost alone: 64 %.",
           "el": "Ευρετική μίας γραμμής: −18,6 μον. αποτυχίες = 77 % του κέρδους του oracle. Μια σταθερή ενίσχυση ακαμψίας μόνη της: 64 %."}),

    # ---------------------------------------------------------------- ch 6
    S("chapter", ch=5),
    S("gif", ch=5, src="archive/LC_full_stack/figures/lc_fullstack_net0_seed14000.gif", date={"en": "Dec 2026", "el": "Δεκ 2026"},
      title={"en": "Full spiking stack", "el": "Πλήρης στοίβα με αιχμές"},
      what={"en": "The SNN v2 navigator commanding the spiking walker. Left: top-down view; right: chase camera.",
            "el": "Ο πλοηγός SNN v2 δίνει εντολές στον βηματιστή με αιχμές. Αριστερά: κάτοψη· δεξιά: κάμερα που ακολουθεί."},
      badge="audited",
      num={"en": "−65 % compute energy per metre (59.2 vs 170.2 µJ/m), but −5.9 pts success vs the MLP teacher walker.",
           "el": "−65 % ενέργεια υπολογισμού ανά μέτρο (59,2 έναντι 170,2 µJ/m), αλλά −5,9 μον. επιτυχία έναντι του βηματιστή MLP."}),
    S("gif", ch=5, src="archive/AU_experiment_audit/gifs/LC_full_stack/lc_snn_fall_net0_seed14101.gif",
      date={"en": "Dec 2026", "el": "Δεκ 2026"},
      title={"en": "Failure: falling in the first turn", "el": "Αποτυχία: πτώση στην πρώτη στροφή"},
      what={"en": "Same task, another seed. Left: the teacher walker reaches the goal. Right: the spiking walker collapses in its first turn at 2.24 s.",
            "el": "Ίδια εργασία, άλλος σπόρος. Αριστερά: ο βηματιστής-δάσκαλος φτάνει. Δεξιά: ο βηματιστής με αιχμές καταρρέει στην πρώτη στροφή (2,24 s)."},
      badge="audited",
      num={"en": "Falls like this are part of the −5.9-pt gap of the all-spiking stack (L-C).",
           "el": "Τέτοιες πτώσεις είναι μέρος της διαφοράς −5,9 μον. της στοίβας μόνο με αιχμές (L-C)."}),

    # ---------------------------------------------------------------- ch 7
    S("chapter", ch=6),
    S("gif", ch=6, src="archive/DA_device_plasticity/grid_t1/retention.gif", date={"en": "Nov 2026", "el": "Νοέ 2026"},
      title={"en": "Learning on memristive devices", "el": "Μάθηση σε memristors"},
      what={"en": "e-prop on simulated memristive synapses: how much of the ideal learning gain survives at 8 to 64 conductance levels.",
            "el": "e-prop σε προσομοιωμένες memristive συνάψεις: πόσο από το ιδανικό κέρδος μάθησης μένει με 8 έως 64 επίπεδα αγωγιμότητας."},
      badge="audited",
      num={"en": "32 levels keep ~91 % of the e-prop gain; 16 levels only ~24 %.",
           "el": "Τα 32 επίπεδα κρατούν ~91 % του κέρδους του e-prop· τα 16 μόνο ~24 %."}),
    S("gif", ch=6, src="archive/DA2_accumulate_write/retention_da2.gif", date={"en": "Dec 2026", "el": "Δεκ 2026"},
      title={"en": "Accumulate, then write", "el": "Συσσώρευση, μετά εγγραφή"},
      what={"en": "Instead of writing every tiny update, a per-synapse accumulator writes only when the change is worth one device level.",
            "el": "Αντί να γράφεται κάθε μικρή ενημέρωση, ένας συσσωρευτής ανά σύναψη γράφει μόνο όταν η αλλαγή αξίζει ένα επίπεδο."},
      badge="audited",
      num={"en": "16-level devices with accumulate-then-write keep ~95 % [70, 125] of the ideal e-prop gain.",
           "el": "Διατάξεις 16 επιπέδων με συσσώρευση-και-εγγραφή κρατούν ~95 % [70, 125] του ιδανικού κέρδους."}),
    S("img", ch=6, src="archive/F2_plasticity_engine/fig_datapath.png", secs=12,
      zoom=[(0.00, (0, 0, 1, 1)), (0.22, (0, 0, 1, 1)), (0.40, (0.0, 0.05, 0.55, 0.97)),
            (0.62, (0.0, 0.05, 0.55, 0.97)), (0.78, (0.56, 0.08, 1.0, 0.97)), (1.00, (0.56, 0.08, 1.0, 0.97))],
      white=True, date={"en": "Dec 2026", "el": "Δεκ 2026"},
      title={"en": "Towards the FPGA: the datapath", "el": "Προς το FPGA: η διαδρομή δεδομένων"},
      what={"en": "ARM host talks to MuJoCo; the int8 SNN core (~14k cycles per decision) and the plasticity engine share one BRAM.",
            "el": "Ο επεξεργαστής ARM μιλά με το MuJoCo· ο πυρήνας SNN int8 (~14k κύκλοι/απόφαση) και η μηχανή πλαστικότητας μοιράζονται μία BRAM."},
      badge="csim",
      num={"en": "int8 SNN v2 = float in closed loop (−0.4 pts); HLS engine bit-exact over 12,781 decisions. Synthesis followed on 12–13 Dec (ch. 9).",
           "el": "int8 SNN v2 = float σε κλειστό βρόχο (−0,4 μον.)· μηχανή HLS ακριβής ως το bit σε 12.781 αποφάσεις. Η σύνθεση ακολούθησε στις 12–13 Δεκ. (κεφ. 9)."}),

    # ---------------------------------------------------------------- ch 8
    S("chapter", ch=7),
    S("diagram", ch=7, secs=15, draw="rma", date={"en": "4 – 10 Dec 2026", "el": "4 – 10 Δεκ 2026"},
      title={"en": "How the spiking RMA adapts, and what X3 found", "el": "Πώς προσαρμόζεται το spiking RMA, και τι βρήκε το X3"},
      what={"en": "All SNN v2 weights stay frozen. An estimator reads the shift; hand-designed pathways and a learned manifold act on it.",
            "el": "Όλα τα βάρη του SNN v2 μένουν παγωμένα. Ένας εκτιμητής διαβάζει τη μετατόπιση· χειροποίητα μονοπάτια και μια μαθημένη πολλαπλότητα δρουν."},
      badge="prereg",
      num={"en": "X3: training-free heuristic +14.6 vs spiking ReS-RMA-v2 +15.5 pts (equivalent within ±5). The pathways carry the gain.",
           "el": "X3: ευρετική χωρίς εκπαίδευση +14,6 έναντι +15,5 μον. του spiking ReS-RMA-v2 (ισοδύναμα εντός ±5). Τα μονοπάτια κάνουν τη δουλειά."}),
    S("gif", ch=7, src="archive/X3_nav_heuristic_control/gifs/x3_lidar_yaw_pos_net0_seed63000_ep0.gif",
      date={"en": "10 Dec 2026", "el": "10 Δεκ 2026"},
      title={"en": "X3: LiDAR yaw +30°", "el": "X3: στροφή LiDAR +30°"},
      what={"en": "Frozen / spiking ReS-RMA-v2 / training-free heuristic on the same seed. Here only the heuristic reaches the goal.",
            "el": "Παγωμένο / spiking ReS-RMA-v2 / ευρετική χωρίς εκπαίδευση στον ίδιο σπόρο. Εδώ μόνο η ευρετική φτάνει στον στόχο."},
      badge="selected_div",
      num={"en": "Not typical: over all 240 episodes ReS-RMA-v2 67.9 % vs heuristic 65.8 %.",
           "el": "Όχι τυπικό: σε όλα τα 240 επεισόδια ReS-RMA-v2 67,9 % έναντι 65,8 % της ευρετικής."}),
    S("gif", ch=7, src="archive/X3_nav_heuristic_control/gifs/x3_steer_pos_net0_seed63000_ep0.gif",
      date={"en": "10 Dec 2026", "el": "10 Δεκ 2026"},
      title={"en": "X3: steering bias +0.7 rad/s", "el": "X3: πόλωση διεύθυνσης +0,7 rad/s"},
      what={"en": "Frozen curls left and is hit by a mover; both estimators reach the goal at 19.6 s on nearly the same path.",
            "el": "Το παγωμένο στρίβει αριστερά και χτυπιέται· και οι δύο εκτιμητές φτάνουν στα 19,6 s σε σχεδόν ίδια διαδρομή."},
      badge="selected_div",
      num={"en": "Weak spot: the heuristic's false steer estimate before onset; nominal −2.9 pts, not shown equivalent.",
           "el": "Αδυναμία: λάθος εκτίμηση της ευρετικής πριν τη μετατόπιση· χωρίς μετατόπιση −2,9 μον., χωρίς απόδειξη ισοδυναμίας."}),
    S("gif", ch=7, src="archive/X3_nav_heuristic_control/gifs/x3_forest_animated.gif",
      date={"en": "10 Dec 2026", "el": "10 Δεκ 2026"},
      title={"en": "X3 verdict, shift by shift", "el": "Το πόρισμα του X3, ανά μετατόπιση"},
      what={"en": "Change in success vs frozen, per shift, as each arm is added. Overlapping bars mean no detectable difference.",
            "el": "Μεταβολή επιτυχίας έναντι του παγωμένου, ανά μετατόπιση, καθώς προστίθεται κάθε ελεγκτής. Επικάλυψη = καμία διαφορά."},
      badge="prereg",
      num={"en": "Difference +1.0 [−2.4, +4.3] pts; oracle through the pathways alone +19.0; learned z alone, pathways off, +2.1.",
           "el": "Διαφορά +1,0 [−2,4, +4,3] μον.· oracle μόνο μέσω μονοπατιών +19,0· μόνο το μαθημένο z, χωρίς μονοπάτια, +2,1."}),

    # ---------------------------------------------------------------- ch 9: FPGA (F3, F4, F5)
    S("chapter", ch=8),
    S("img", ch=8, src="archive/F4_narrow_types/fig_utilisation.png", secs=12,
      zoom=[(0.00, (0, 0, 1, 1)), (0.30, (0, 0, 1, 1)), (0.55, (0.0, 0.05, 0.36, 1.0)), (1.00, (0.0, 0.05, 0.36, 1.0))],
      white=True, date={"en": "12 – 13 Dec 2026", "el": "12 – 13 Δεκ 2026"},
      title={"en": "F3 + F4: real synthesis numbers", "el": "F3 + F4: πραγματικοί αριθμοί σύνθεσης"},
      what={"en": "HLS estimates per board, % of the chip. Hatched: F3 (wide C types). Solid: F4 (narrow ap_int types, still bit-exact).",
            "el": "Εκτιμήσεις HLS ανά πλακέτα, % του chip. Γραμμοσκιασμένα: F3 (πλατιοί τύποι C). Συμπαγή: F4 (στενοί τύποι ap_int, πάλι ακριβείς ως το bit)."},
      badge="tool",
      num={"en": "Zynq-7020 post-route: navigator 94 BRAM36, 25 DSP, 7.1k LUT, 151 µs/step; with on-chip learning 92 % BRAM, 100 MHz met.",
           "el": "Zynq-7020 μετά τη δρομολόγηση: πλοηγός 94 BRAM36, 25 DSP, 7,1k LUT, 151 µs/βήμα· με μάθηση στο chip 92 % BRAM, 100 MHz εντάξει."}),
    S("gif", ch=8, src="archive/F5_walker_fpga/f5_walk_switch_s0_seed95150.gif", date={"en": "13 Dec 2026", "el": "13 Δεκ 2026"},
      title={"en": "F5: the spiking walker as an FPGA block", "el": "F5: ο βηματιστής με αιχμές ως μπλοκ FPGA"},
      what={"en": "Left: float walker. Right: the integer walker that the IP walker_infer computes. Same seed, a held-out schedule of commands. Neither falls.",
            "el": "Αριστερά: βηματιστής float. Δεξιά: ο ακέραιος βηματιστής που υπολογίζει το IP walker_infer. Ίδιος σπόρος, άγνωστο πρόγραμμα εντολών. Κανείς δεν πέφτει."},
      badge="rule",
      num={"en": "Falls 3/216 (integer) vs 4/216 (float), equivalent; bit-exact on 15,400 frames; 4,965 LUT, 2 DSP, ≈42 µs per 20 ms step.",
           "el": "Πτώσεις 3/216 (ακέραιος) έναντι 4/216 (float), ισοδύναμα· ακριβές ως το bit σε 15.400 καρέ· 4.965 LUT, 2 DSP, ≈42 µs ανά βήμα 20 ms."}),
    S("gif", ch=8, src="archive/F5_walker_fpga/f5_adapter_weakRL_fwd06_s0_seed95400.gif", date={"en": "13 Dec 2026", "el": "13 Δεκ 2026"},
      title={"en": "F5: the adapter on chip too", "el": "F5: και ο προσαρμογέας σε υλικό"},
      what={"en": "Rear-left leg at 60 % strength. Left: integer walker alone drifts off its heading. Right: with the integer L-ReS-RMA adapter it keeps it.",
            "el": "Πίσω αριστερό πόδι στο 60 %. Αριστερά: ο ακέραιος βηματιστής μόνος ξεφεύγει από την πορεία. Δεξιά: με τον ακέραιο προσαρμογέα L-ReS-RMA την κρατά."},
      badge="rule",
      num={"en": "Front-right leg at 50 %: integer adapter cuts falls 62/96 → 15/96 (float: 65 → 12). 3 DSP, 6,449 LUT, bit-exact.",
           "el": "Μπροστινό δεξί στο 50 %: ο ακέραιος προσαρμογέας μειώνει τις πτώσεις 62/96 → 15/96 (float: 65 → 12). 3 DSP, 6.449 LUT, ακριβές ως το bit."}),
    S("img", ch=8, src="archive/F5_walker_fpga/fig_utilisation.png", secs=12,
      zoom=[(0.00, (0, 0, 1, 0.94)), (1.00, (0, 0, 1, 0.94))],
      white=True, date={"en": "13 Dec 2026", "el": "13 Δεκ 2026"},
      title={"en": "Does the whole spiking stack fit?", "el": "Χωράει όλη η στοίβα με αιχμές;"},
      what={"en": "Navigator + walker + adapter (+ the F2 learning engine) per chip. Dashed line = 100 % of the chip.",
            "el": "Πλοηγός + βηματιστής + προσαρμογέας (+ η μηχανή μάθησης F2) ανά chip. Διακεκομμένη γραμμή = 100 % του chip."},
      badge="tool",
      num={"en": "7020: inference 139/140 BRAM36 on paper (no room for DMA); with learning 124 %, no. KV260: both fit (walker/adapter rows HLS only).",
           "el": "7020: συμπερασμός 139/140 BRAM36 στα χαρτιά (χωρίς χώρο για DMA)· με μάθηση 124 %, όχι. KV260: χωρούν και τα δύο (βηματιστής/προσαρμογέας μόνο HLS)."}),

    # ---------------------------------------------------------------- ch 10: V3.1 + I3
    S("chapter", ch=9),
    S("gif", ch=9, src="archive/V3_1_gated_closed_loop/gifs/v31_yaw_p60_net0_seed66100_ep1.gif",
      date={"en": "13 Dec 2026", "el": "13 Δεκ 2026"},
      title={"en": "V3.1: closing the estimator loop", "el": "V3.1: κλείσιμο του βρόχου του εκτιμητή"},
      what={"en": "LiDAR mount turned +60°, beyond the trained range. Open-loop estimator: hits a static obstacle at 7.3 s. Both closed loops (V3, gated V3.1) reach the goal.",
            "el": "Το LiDAR στρίβει +60°, έξω από το εύρος εκπαίδευσης. Εκτιμητής ανοιχτού βρόχου: χτυπά σταθερό εμπόδιο στα 7,3 s. Και οι δύο κλειστοί βρόχοι (V3, V3.1 με πύλες) φτάνουν."},
      badge="selected_div",
      num={"en": "Out-of-range yaw: gated spiking loop +15.2 pts [+11.1, +19.5] over open loop. Without any shift it still loses 3.8 pts vs Frozen.",
           "el": "Στροφές εκτός εύρους: ο βρόχος με αιχμές και πύλες +15,2 μον. [+11,1, +19,5] έναντι ανοιχτού. Χωρίς μετατόπιση χάνει ακόμη 3,8 μον. έναντι του παγωμένου."}),
    S("img", ch=9, src="archive/V3_1_gated_closed_loop/gifs/v31_yaw_p60_net0_seed66100_ep1_strip.png", secs=12,
      zoom=[(0.00, (0, 0, 1, 1)), (0.25, (0, 0, 1, 1)), (0.50, (0.0, 0.73, 1.0, 1.0)), (1.00, (0.0, 0.73, 1.0, 1.0))],
      white=True, date={"en": "13 Dec 2026", "el": "13 Δεκ 2026"},
      title={"en": "What the closed loop really does", "el": "Τι κάνει πραγματικά ο κλειστός βρόχος"},
      what={"en": "Same episode. Bottom: correction applied vs the true 60° (dashed). Open loop stalls near 30°; the closed loops overshoot to 80–90° and swing back.",
            "el": "Ίδιο επεισόδιο. Κάτω: η διόρθωση που εφαρμόζεται έναντι των πραγματικών 60° (διακεκομμένη). Ο ανοιχτός μένει κοντά στις 30°· οι κλειστοί ξεπερνούν τις 80–90° και επιστρέφουν."},
      badge="selected_div",
      num={"en": "Safety monitor v2 (stops on faults it cannot fix): AUROC 0.920 heuristic, 0.852 spiking (misses its pre-set 0.85 bar).",
           "el": "Επιτηρητής ασφαλείας v2 (σταματά σε βλάβες που δεν διορθώνονται): AUROC 0,920 ευρετική, 0,852 με αιχμές (χάνει τον προκαθορισμένο στόχο 0,85)."}),
    S("gif", ch=9, src="archive/I3_dead_leg/gifs/gate_c1_RL_0.35.gif", grid=(4, 2, 2),
      date={"en": "13 – 14 Dec 2026", "el": "13 – 14 Δεκ 2026"},
      title={"en": "I3: a dead leg. Standing is not walking", "el": "I3: νεκρό πόδι. Το να στέκεσαι δεν είναι περπάτημα"},
      what={"en": "Rear-left leg at 35 % (red), walk 0.3 m/s. Frozen, heuristic and oracle fall. The cross-leg posture shift (bottom right) stands, steps, and covers 0.78 m in 20 s.",
            "el": "Πίσω αριστερό πόδι στο 35 % (κόκκινο), εντολή 0,3 m/s. Παγωμένο, ευρετική και oracle πέφτουν. Η αλλαγή στάσης (κάτω δεξιά) στέκεται, βηματίζει, και κάνει 0,78 m σε 20 s."},
      badge="videogate",
      num={"en": "The metric said 55.5 % 'success'; the pre-set video gate voided it. Nothing walked at ≤ 35 % strength (walk success 3–8 %).",
           "el": "Η μετρική έδειχνε 55,5 % «επιτυχία»· ο προκαθορισμένος έλεγχος βίντεο την ακύρωσε. Τίποτα δεν περπάτησε με ≤ 35 % δύναμη (3–8 %)."}),
    S("gif", ch=9, src="archive/I3_dead_leg/gifs/dead_RL0_fwd0.6_compare.gif", grid=(4, 2, 2),
      date={"en": "14 Dec 2026", "el": "14 Δεκ 2026"},
      title={"en": "Failure: RL fine-tuning learned to stand still", "el": "Αποτυχία: η εκπαίδευση RL έμαθε να μένει ακίνητη"},
      what={"en": "Rear-left leg dead, forward 0.6 m/s. Frozen falls at 1.5 s, heuristic at 1.3 s. Posture shift stands. PPO-fine-tuned walker (bottom right) stands, leg dangling.",
            "el": "Νεκρό πίσω αριστερό πόδι, εμπρός 0,6 m/s. Το παγωμένο πέφτει στα 1,5 s, η ευρετική στα 1,3 s. Η αλλαγή στάσης στέκεται. Ο βηματιστής με PPO (κάτω δεξιά) στέκεται."},
      badge="rule",
      num={"en": "PPO found the stand-still loophole: fine-tuned walkers do not move even when healthy (46.6 % vs 98.2 % success).",
           "el": "Το PPO βρήκε το «παράθυρο» της ακινησίας: οι βηματιστές δεν κινούνται ούτε όταν είναι υγιείς (46,6 % έναντι 98,2 % επιτυχίας)."}),

    # ---------------------------------------------------------------- ch 11: T1 / T1C terrain walker
    S("chapter", ch=10),
    S("gif", ch=10, src="archive/T1_terrain_walker/t1s/final_gifs/sbs_teacher_vs_Sstar_stairs_up_10.gif",
      date={"en": "15 Dec 2026", "el": "15 Δεκ 2026"},
      title={"en": "Stairs: the spiking walker S* climbs 10 cm steps", "el": "Σκάλες: ο βηματιστής με αιχμές S* ανεβαίνει σκαλιά 10 cm"},
      what={"en": "Isaac Lab episode replayed in MuJoCo. Left: MLP teacher. Right: spiking student S*, same episode. Both climb tread by tread (S* 7.2 s, teacher 6.8 s).",
            "el": "Επεισόδιο Isaac Lab σε αναπαραγωγή στο MuJoCo. Αριστερά: δάσκαλος MLP. Δεξιά: μαθητής με αιχμές S*. Ανεβαίνουν σκαλί-σκαλί (S* 7,2 s, δάσκαλος 6,8 s)."},
      badge="rule",
      num={"en": "10 cm stairs: 96/96 episodes. Rough ground to 8 cm, slopes to 40°, 15 cm boxes and obstacles: about as well as the teacher.",
           "el": "Σκάλες 10 cm: 96/96 επεισόδια. Ανώμαλο έδαφος ως 8 cm, κλίσεις ως 40°, κουτιά και εμπόδια 15 cm: περίπου όσο καλά με τον δάσκαλο."}),
    S("gif", ch=10, src="archive/T1_terrain_walker/t1s/final_gifs/sbs_teacher_vs_Sstar_stairs_down_20.gif",
      date={"en": "15 Dec 2026", "el": "15 Δεκ 2026"},
      title={"en": "Stairs down 20 cm", "el": "Κατάβαση σκάλας 20 cm"},
      what={"en": "Left: teacher. Right: S*. Both walk down step by step; S* crosses at 7.5 s, the teacher at 8.2 s.",
            "el": "Αριστερά: δάσκαλος. Δεξιά: S*. Κατεβαίνουν σκαλί-σκαλί· το S* περνά στα 7,5 s, ο δάσκαλος στα 8,2 s."},
      badge="rule",
      num={"en": "25 cm stairs down: 82 % (teacher 83 %). Energy 329 nJ per step vs 2,052 nJ for the teacher MLP (analytic, int8).",
           "el": "Κατάβαση 25 cm: 82 % (δάσκαλος 83 %). Ενέργεια 329 nJ ανά βήμα έναντι 2.052 nJ του δασκάλου MLP (αναλυτικά, int8)."}),
    S("pair", ch=10, src=["archive/T1_terrain_walker/t1s/final_gifs/fail_S_star_gap_30.gif",
                          "archive/T1_terrain_walker/t1s/final_gifs/fail_blind_s1_stairs_down_25.gif"],
      labels=[{"en": "GAP 30 cm · S* drops into the gap", "el": "ΚΕΝΟ 30 cm · το S* πέφτει μέσα"},
              {"en": "STAIRS DOWN 25 cm · blind SNN pitches over", "el": "ΚΑΤΑΒΑΣΗ 25 cm · τυφλό SNN ανατρέπεται"}],
      label_col=[BAD, BAD], date={"en": "15 Dec 2026", "el": "15 Δεκ 2026"},
      title={"en": "Failures: gaps, high stairs, a blind walker", "el": "Αποτυχίες: κενά, ψηλά σκαλιά, ένας τυφλός βηματιστής"},
      what={"en": "Left: front legs drop into a 30 cm gap (the teacher fails here too). Right: a spiking walker without the height scan walks off the edge (3.4 s).",
            "el": "Αριστερά: τα μπροστινά πόδια πέφτουν σε κενό 30 cm (και ο δάσκαλος αποτυγχάνει). Δεξιά: βηματιστής χωρίς σάρωση ύψους πέφτει από την άκρη (3,4 s)."},
      badge="failure",
      num={"en": "Stairs up 20–25 cm: 0 % for every arm, teacher included. 15 cm: S* 39 %, teacher 24 %. A blind walker cannot see the drop.",
           "el": "Ανάβαση 20–25 cm: 0 % για όλους, και για τον δάσκαλο. 15 cm: S* 39 %, δάσκαλος 24 %. Ένας τυφλός βηματιστής δεν βλέπει το σκαλί."}),
    S("gif", ch=10, src="archive/T1_terrain_walker/t1s/final_gifs/sim2sim_Sstar_isaac_vs_mujoco_stairs_up_10.gif",
      date={"en": "15 Dec 2026", "el": "15 Δεκ 2026"},
      title={"en": "Same walker, second simulator", "el": "Ίδιος βηματιστής, δεύτερος προσομοιωτής"},
      what={"en": "S* on 10 cm stairs. Left: Isaac Lab (where it was trained). Right: MuJoCo, no retuning. It climbs in both.",
            "el": "Το S* σε σκάλες 10 cm. Αριστερά: Isaac Lab (όπου εκπαιδεύτηκε). Δεξιά: MuJoCo, χωρίς ρυθμίσεις. Ανεβαίνει και στα δύο."},
      badge="rule",
      num={"en": "Transfers on flat, rough, slopes, 10 cm stairs, stairs down, boxes. Not on 15 cm stairs: 0/10 in MuJoCo vs 39 % in Isaac.",
           "el": "Μεταφέρεται σε επίπεδο, ανώμαλο, κλίσεις, σκάλες 10 cm, κατάβαση, κουτιά. Όχι στα 15 cm: 0/10 στο MuJoCo έναντι 39 % στο Isaac."}),
    S("pair", ch=10, src=["archive/T1C_walker_checks/clips/c1_7101_teacher_flat__yawp10.gif",
                          "archive/T1C_walker_checks/clips/c1_7101_S_star_flat__yawp10.gif"],
      labels=[{"en": "MLP teacher · turns at 1.03 rad/s", "el": "δάσκαλος MLP · στρίβει με 1,03 rad/s"},
              {"en": "S* · turns at 0.87 rad/s", "el": "S* · στρίβει με 0,87 rad/s"}],
      label_col=[FG, NUM], date={"en": "15 Dec 2026", "el": "15 Δεκ 2026"},
      title={"en": "T1C check: yaw is S*'s weak spot", "el": "Έλεγχος T1C: η στροφή είναι το αδύνατο σημείο του S*"},
      what={"en": "Command: turn in place at 1.0 rad/s. Both shuffle with low steps (inherited from the teacher); S* turns slower. No falls.",
            "el": "Εντολή: στροφή επί τόπου με 1,0 rad/s. Και οι δύο σέρνουν τα πόδια (το κληρονόμησε από τον δάσκαλο)· το S* στρίβει πιο αργά. Καμία πτώση."},
      badge="prereg",
      num={"en": "Tracking bar FAILED (5/26 cells): yaw wobble ≈0.06 rad/s with no turn commanded, 2× the teacher. 2 falls in 2,080 episodes.",
           "el": "Ο στόχος παρακολούθησης ΑΠΕΤΥΧΕ (5/26 κελιά): ταλάντωση στροφής ≈0,06 rad/s χωρίς εντολή, 2× του δασκάλου. 2 πτώσεις σε 2.080 επεισόδια."}),
    S("card", ch=None, secs=10,
      title={"en": "T1: what did not work", "el": "T1: τι δεν δούλεψε"},
      lines=[{"en": "The credit goes to the architecture change + DAgger, not to reinforcement learning.",
              "el": "Η επιτυχία οφείλεται στην αλλαγή αρχιτεκτονικής + DAgger, όχι στην ενισχυτική μάθηση."},
             {"en": "First spiking students (the flat-walker recipe): crouched, fell at the first step, twice.",
              "el": "Οι πρώτοι μαθητές με αιχμές (η συνταγή του επίπεδου βηματιστή): σκυμμένοι, έπεσαν στο πρώτο σκαλί, δύο φορές."},
             {"en": "PPO fine-tuning made S* worse: 15 cm stairs 39 % → 10 %, 40° slope 100 % → 69 %.",
              "el": "Η εκπαίδευση PPO χειροτέρεψε το S*: σκάλες 15 cm 39 % → 10 %, κλίση 40° 100 % → 69 %."},
             {"en": "Spiking RMA: the latent collapsed, no estimator was learned (−0.8 pts vs no adapter).",
              "el": "Spiking RMA: η λανθάνουσα μεταβλητή κατέρρευσε, δεν μάθηκε εκτιμητής (−0,8 μον. έναντι χωρίς προσαρμογέα)."},
             {"en": "int8: equal to float except on 15 cm stairs (−2 / −3 episodes, misses the 5-pt bar).",
              "el": "int8: ίδιο με το float εκτός από τις σκάλες 15 cm (−2 / −3 επεισόδια, χάνει τον στόχο των 5 μον.)."}]),

    # ---------------------------------------------------------------- ch 12: LC5 full stack + favourites
    S("chapter", ch=11),
    S("video", ch=11, src="media/hq_clips/fav1_dodge_sstar_s170010.mp4", date={"en": "15 Dec 2026", "el": "15 Δεκ 2026"},
      title={"en": "Both layers spiking: the navigator dodges a crossing mover", "el": "Και τα δύο επίπεδα με αιχμές: ο πλοηγός αποφεύγει ένα κινούμενο εμπόδιο"},
      what={"en": "SNN v2 picks forward/turn commands 25×/s; the spiking walker S* turns them into steps. At ~4 s a mover (orange ring) crosses: the navigator turns away and arcs to the goal.",
            "el": "Το SNN v2 διαλέγει εντολές εμπρός/στροφής 25 φορές/s· ο βηματιστής S* τις κάνει βήματα. Στα ~4 s ένα εμπόδιο (πορτοκαλί) περνά: ο πλοηγός στρίβει και κάνει κύκλο ως τον στόχο."},
      badge="favourite",
      num={"en": "Goal at 18.92 s. Over 3,000 episodes: 80.8 % success, 0.1 % falls, level with the MLP teacher walker (−1.0 [−2.7, +0.6] pts).",
           "el": "Στόχος στα 18,92 s. Σε 3.000 επεισόδια: 80,8 % επιτυχία, 0,1 % πτώσεις, όσο ο βηματιστής-δάσκαλος MLP (−1,0 [−2,7, +0,6] μον.)."}),
    S("video", ch=11, src="media/hq_clips/fav2_pass_sstar_s170039.mp4", date={"en": "15 Dec 2026", "el": "15 Δεκ 2026"},
      title={"en": "Slipping past a mover", "el": "Περνώντας δίπλα από ένα κινούμενο εμπόδιο"},
      what={"en": "A mover drifts into the corridor to the goal. The navigator holds its line to the goal; S* is fast enough to squeeze past with a small left jog (~7.9 s), almost brushing it: timing, not a clear dodge.",
            "el": "Ένα εμπόδιο μπαίνει στον διάδρομο προς τον στόχο. Ο πλοηγός κρατά την πορεία του· το S* είναι αρκετά γρήγορο και περνά με ένα μικρό βήμα αριστερά (~7,9 s), σχεδόν ακουμπώντας το: χρονισμός, όχι καθαρή αποφυγή."},
      badge="favourite",
      num={"en": "Goal at 8.44 s. S* walks faster than the flat L9-recipe walker (0.48 vs 0.37 m/s), so it gets through gaps before they close.",
           "el": "Στόχος στα 8,44 s. Το S* περπατά ταχύτερα από τον επίπεδο βηματιστή L9 (0,48 έναντι 0,37 m/s), άρα περνά τα κενά πριν κλείσουν."}),
    S("video", ch=11, src="media/hq_clips/fav2b_hit_l9_s170039.mp4", date={"en": "15 Dec 2026", "el": "15 Δεκ 2026"},
      title={"en": "Same episode, old walker: hit by the mover", "el": "Ίδιο επεισόδιο, παλιός βηματιστής: χτυπιέται από το εμπόδιο"},
      what={"en": "Same navigator and seed, with the flat-ground L9-recipe spiking walker underneath. It is slower, arrives when the mover fills the gap, and is hit.",
            "el": "Ίδιος πλοηγός και σπόρος, με τον βηματιστή με αιχμές L9 (επίπεδο έδαφος) από κάτω. Είναι πιο αργός, φτάνει όταν το εμπόδιο κλείνει το κενό, και χτυπιέται."},
      badge="replay",
      num={"en": "Hit at 7.68 s. Moving-obstacle collisions: S* 14.5 % vs L9 19.7 %. The navigator's own mover weakness (imitation gap) is unchanged.",
           "el": "Σύγκρουση στα 7,68 s. Συγκρούσεις με κινούμενα: S* 14,5 % έναντι 19,7 % του L9. Η αδυναμία του ίδιου του πλοηγού (κενό μίμησης) μένει."}),
    S("img", ch=11, src="archive/LC5_terrain_walker_stack/figures/fig_outcomes.png", secs=10,
      white=True, date={"en": "15 Dec 2026", "el": "15 Δεκ 2026"},
      title={"en": "L-C5 in numbers", "el": "Το L-C5 σε αριθμούς"},
      what={"en": "Success, collisions and falls for 3,000 paired episodes per stack, same SNN v2 navigator, different walkers underneath.",
            "el": "Επιτυχία, συγκρούσεις και πτώσεις σε 3.000 ζευγαρωμένα επεισόδια ανά στοίβα, ίδιος πλοηγός SNN v2, διαφορετικοί βηματιστές από κάτω."},
      badge="prereg",
      num={"en": "+19.9 pts over the L9-recipe walker, a weak baseline (16.9 % falls). Price: 81.9 µJ/m vs 67.8, still 0.48× the teacher stack.",
           "el": "+19,9 μον. έναντι του βηματιστή L9, αδύναμη βάση σύγκρισης (16,9 % πτώσεις). Κόστος: 81,9 µJ/m έναντι 67,8, ακόμη 0,48× της στοίβας-δασκάλου."}),
    S("pair", ch=11, src=["archive/LC5_terrain_walker_stack/gifs/ice_c_sstar_ice_n0_s170000.gif",
                          "archive/LC5_terrain_walker_stack/gifs/ice_sameseed_b_l9_ice_n0_s170000.gif"],
      labels=[{"en": "S* · feet slide out, falls at 1.68 s", "el": "S* · γλιστρούν τα πόδια, πέφτει στα 1,68 s"},
              {"en": "L9 walker · skates ~2.5 m, falls at 11.76 s", "el": "βηματιστής L9 · γλιστρά ~2,5 m, πέφτει στα 11,76 s"}],
      label_col=[BAD, BAD], date={"en": "15 Dec 2026", "el": "15 Δεκ 2026"},
      title={"en": "Failure: ice (μ 0.15) breaks both walkers", "el": "Αποτυχία: ο πάγος (μ 0,15) ρίχνει και τους δύο βηματιστές"},
      what={"en": "Same seed on ice. S* falls in its first in-place turn; the L9 walker skates further, then falls in a left turn.",
            "el": "Ίδιος σπόρος σε πάγο. Το S* πέφτει στην πρώτη στροφή επί τόπου· ο L9 γλιστρά πιο μακριά και πέφτει σε αριστερή στροφή."},
      badge="failure",
      num={"en": "Success S* 11.3 % vs L9 2.0 %; falls 82.7 % vs 89.0 %. S* never trained below μ 0.3.",
           "el": "Επιτυχία S* 11,3 % έναντι 2,0 % του L9· πτώσεις 82,7 % έναντι 89,0 %. Το S* δεν εκπαιδεύτηκε ποτέ κάτω από μ 0,3."}),
    S("pair", ch=11, src=["archive/LC5_terrain_walker_stack/gifs/weak_c_sstar_weak_n0_s170000.gif",
                          "archive/LC5_terrain_walker_stack/gifs/weak_sameseed_b_l9_weak_n0_s170000.gif"],
      labels=[{"en": "S* · no visible limp, goal at 10.56 s", "el": "S* · χωρίς ορατό κούτσαμα, στόχος στα 10,56 s"},
              {"en": "L9 walker · limps, zig-zags, 17.88 s", "el": "βηματιστής L9 · κουτσαίνει, ζιγκ-ζαγκ, 17,88 s"}],
      label_col=[GOOD, NUM], date={"en": "15 Dec 2026", "el": "15 Δεκ 2026"},
      title={"en": "Weak rear-left leg (×0.6)", "el": "Αδύναμο πίσω αριστερό πόδι (×0,6)"},
      what={"en": "Same seed, rear-left leg gains and torque limit × 0.6. S* walks as in the nominal run; the L9 walker limps and arrives 7 s later.",
            "el": "Ίδιος σπόρος, κέρδη και όριο ροπής του πίσω αριστερού × 0,6. Το S* περπατά σαν κανονικά· ο L9 κουτσαίνει και φτάνει 7 s αργότερα."},
      badge="descriptive",
      num={"en": "S* 80.7 % vs L9 22.0 % success. Not adaptation: S*'s actuator model has torque headroom, so the same fault bites less.",
           "el": "Επιτυχία S* 80,7 % έναντι 22,0 % του L9. Δεν είναι προσαρμογή: το μοντέλο κινητήρων του S* έχει περιθώριο ροπής, άρα η βλάβη επηρεάζει λιγότερο."}),

    # ---------------------------------------------------------------- outro
    S("card", ch=None, secs=12,
      title={"en": "Next steps (in progress)", "el": "Επόμενα βήματα (σε εξέλιξη)"},
      lines=[{"en": "From the 15 Dec literature scan (docs/references/leads_2026-12-15.md):",
              "el": "Από τη βιβλιογραφική σάρωση της 15ης Δεκ. (docs/references/leads_2026-12-15.md):"},
             {"en": "I8 · Movers: can an MPC teacher that only sees the LiDAR scan still avoid them?",
              "el": "I8 · Κινούμενα εμπόδια: τα αποφεύγει ένας δάσκαλος MPC που βλέπει μόνο τη σάρωση LiDAR;"},
             {"en": "I11 · A spiking range forecaster vs persistence / Kalman baselines (0.5–2 s ahead)",
              "el": "I11 · Πρόβλεψη αποστάσεων με αιχμές έναντι σταθερής τιμής / Kalman (0,5–2 s μπροστά)"},
             {"en": "I9 · S*'s yaw wobble: classical fixes (output filter, yaw PI loop) vs a learned readout",
              "el": "I9 · Η ταλάντωση στροφής του S*: κλασικές λύσεις (φίλτρο, βρόχος PI) έναντι μαθημένης εξόδου"},
             {"en": "I10 · Activity-based FPGA power: does the 3.1× sparsity saving survive the hardware flow?",
              "el": "I10 · Ισχύς FPGA με πραγματική δραστηριότητα: αντέχει η εξοικονόμηση 3,1× της αραιότητας;"}]),
    S("card", ch=None, secs=12,
      title={"en": "Where it stands", "el": "Πού βρισκόμαστε"},
      lines=[{"en": "Both layers spiking: SNN v2 + S* reach 80.8 %, level with the MLP teacher walker (−1.0 pts).",
              "el": "Και τα δύο επίπεδα με αιχμές: SNN v2 + S* φτάνουν 80,8 %, όσο ο βηματιστής-δάσκαλος MLP (−1,0 μον.)."},
             {"en": "Cheap in compute: navigator 881 nJ/decision, terrain walker 329 nJ/step (analytic, int8).",
              "el": "Φθηνό σε υπολογισμό: πλοηγός 881 nJ/απόφαση, βηματιστής εδάφους 329 nJ/βήμα (αναλυτικά, int8)."},
             {"en": "Online plasticity does not help a strong net; adaptation gains come mostly from designed compensators.",
              "el": "Η online πλαστικότητα δεν βοηθά ισχυρό δίκτυο· η προσαρμογή οφείλεται κυρίως σε σχεδιασμένους αντισταθμιστές."},
             {"en": "FPGA: navigator, walker and adapter synthesise bit-exact; a 7020 has no BRAM left for the whole stack.",
              "el": "FPGA: πλοηγός, βηματιστής και προσαρμογέας συντίθενται ακριβώς ως το bit· στο 7020 δεν περισσεύει BRAM για όλα."},
             {"en": "Open: moving obstacles (imitation gap), yaw tracking, ice, real-hardware power.",
              "el": "Ανοιχτά: κινούμενα εμπόδια (κενό μίμησης), παρακολούθηση στροφής, πάγος, ισχύς σε πραγματικό υλικό."}]),
    S("card", ch=None, secs=8,
      title={"en": "Not shown, not done", "el": "Τι δεν φαίνεται, τι δεν έγινε"},
      lines=[{"en": "No board and no real robot yet: FPGA numbers are tool reports, power is a vectorless estimate.",
              "el": "Ακόμη ούτε πλακέτα ούτε πραγματικό ρομπότ: οι αριθμοί FPGA είναι αναφορές εργαλείων, η ισχύς εκτίμηση."},
             {"en": "Sand was never run for the walker. Terrain = Isaac Lab tiles, replayed / re-checked in MuJoCo.",
              "el": "Η άμμος δεν δοκιμάστηκε ποτέ για τον βηματιστή. Έδαφος = πλακίδια Isaac Lab, με έλεγχο στο MuJoCo."},
             {"en": "Payload, torque loss and many more clips exist but were left out: docs/VIDEO_COVERAGE.md.",
              "el": "Φορτίο, απώλεια ροπής και πολλά ακόμη κλιπ υπάρχουν αλλά παραλείφθηκαν: docs/VIDEO_COVERAGE.md."}]),
]


# --------------------------------------------------------------------------------------------
# Drawing helpers
# --------------------------------------------------------------------------------------------
def wrap(d, text, font, maxw):
    text = text.replace(" %", "\u00a0%").replace(" nJ", "\u00a0nJ")  # never break before a unit
    words, lines, cur = text.split(" "), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if d.textlength(t, font=font) <= maxw or not cur:
            cur = t
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


OVERFLOW: list = []  # texts that did not fit in max_lines even at min_size (checked in --plan / --check)


def fit_lines(d, text, maxw, size, bold=False, max_lines=2, min_size=15):
    while True:
        f = F(size, bold)
        lines = wrap(d, text, f, maxw)
        if len(lines) <= max_lines or size <= min_size:
            if len(lines) > max_lines or any(d.textlength(ln, font=f) > maxw + 0.5 for ln in lines):
                OVERFLOW.append(text)
            return lines, f, size
        size -= 1


def rbox(d, xy, fill=None, outline=None, width=2, r=14):
    d.rounded_rectangle(xy, radius=r, fill=fill, outline=outline, width=width)


def arrow(d, p0, p1, col, width=4, head=14):
    d.line([p0, p1], fill=col, width=width)
    ang = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
    a1, a2 = ang + math.radians(150), ang - math.radians(150)
    d.polygon([p1, (p1[0] + head * math.cos(a1), p1[1] + head * math.sin(a1)),
               (p1[0] + head * math.cos(a2), p1[1] + head * math.sin(a2))], fill=col)


def ctext(d, cx, y, text, font, fill):
    d.text((cx - d.textlength(text, font=font) / 2, y), text, font=font, fill=fill)


def boxed_text(d, xy, head, body, lang, hl=False, maxw_pad=16, head_size=22, body_size=17, col=ACC):
    x0, y0, x1, y1 = xy
    rbox(d, xy, fill=(40, 56, 80) if hl else PANEL, outline=col if hl else (70, 82, 100), width=3 if hl else 2)
    fh = F(head_size, True)
    hl_lines = wrap(d, L(head, lang), fh, x1 - x0 - 2 * maxw_pad)
    y = y0 + 12
    for ln in hl_lines:
        ctext(d, (x0 + x1) / 2, y, ln, fh, FG)
        y += head_size + 6
    if body:
        fb = F(body_size)
        for ln in wrap(d, L(body, lang), fb, x1 - x0 - 2 * maxw_pad):
            ctext(d, (x0 + x1) / 2, y + 2, ln, fb, DIM if not hl else (210, 220, 235))
            y += body_size + 5


def ease(x):
    x = min(max(x, 0.0), 1.0)
    return 1 - (1 - x) ** 3


# --------------------------------------------------------------------------------------------
# New explanatory diagrams (PIL, animated). Each returns a content image for time t (s).
# --------------------------------------------------------------------------------------------
MONTHS = {"en": ["Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], "el": ["Ιούλ", "Αύγ", "Σεπ", "Οκτ", "Νοέ", "Δεκ"]}
TIMELINE = [  # (date, label) from docs/DIARY_SHORT.md
    (date(2026, 7, 17), {"en": "Go2 in MuJoCo, PPO walker, MLP navigator", "el": "Go2 στο MuJoCo, βηματιστής PPO, πλοηγός MLP"}),
    (date(2026, 7, 18), {"en": "First ALIF spiking navigator: 41 %", "el": "Πρώτος πλοηγός ALIF με αιχμές: 41 %"}),
    (date(2026, 7, 22), {"en": "First walking spiking Go2 (belly-flop caught by eye)", "el": "Πρώτο Go2 που περπατά με αιχμές (η «κοιλιά» φάνηκε στο βίντεο)"}),
    (date(2026, 9, 15), {"en": "10-seed rigour: R-STDP gains on 0 of 6 shifts", "el": "Αυστηρότητα 10 seeds: R-STDP κερδίζει σε 0 από 6"}),
    (date(2026, 11, 25), {"en": "MPC teacher: 98/100", "el": "Δάσκαλος MPC: 98/100"}),
    (date(2026, 11, 26), {"en": "SNN v2: 80.9 % at 881 nJ", "el": "SNN v2: 80,9 % με 881 nJ"}),
    (date(2026, 11, 28), {"en": "Memristive devices; MuJoCo spiking walker, 0/420 falls", "el": "Memristors· βηματιστής με αιχμές, 0/420 πτώσεις"}),
    (date(2026, 12, 3), {"en": "Full spiking stack, HLS engine, full audit", "el": "Πλήρης στοίβα, μηχανή HLS, πλήρης έλεγχος"}),
    (date(2026, 12, 4), {"en": "Track 3: spiking RMA, +15.5 pts over 13 shifts", "el": "Track 3: spiking RMA, +15,5 μον. σε 13 μετατοπίσεις"}),
    (date(2026, 12, 10), {"en": "X2 / X3: hand-designed pathways carry the gain", "el": "X2 / X3: τα χειροποίητα μονοπάτια φέρνουν το κέρδος"}),
    (date(2026, 12, 12), {"en": "FPGA: navigator, walker, adapter synthesised, bit-exact", "el": "FPGA: πλοηγός, βηματιστής, προσαρμογέας, ακριβή ως το bit"}),
    (date(2026, 12, 13), {"en": "V3.1 closed loop +15.2 pts; I3: nothing walks on a dead leg", "el": "V3.1 κλειστός βρόχος +15,2 μον.· I3: νεκρό πόδι, καμία βάδιση"}),
    (date(2026, 12, 15), {"en": "Spiking walker on stairs (96/96); full stack 80.8 %", "el": "Βηματιστής με αιχμές σε σκάλες (96/96)· στοίβα 80,8 %"}),
]


def draw_timeline(t, secs, w, h, lang):
    im = new_canvas(w, h)
    d = SDraw(im)
    x0, x1, ay = 50, w - 50, h // 2
    start, span = date(2026, 7, 1), (date(2026, 12, 31) - date(2026, 7, 1)).days
    X = lambda dt: x0 + (dt - start).days / span * (x1 - x0)  # noqa: E731
    month_starts = [date(2026, m, 1) for m in range(7, 13)] + [date(2026, 12, 31)]
    for i in range(6):
        a, b = X(month_starts[i]), X(month_starts[i + 1])
        quiet = i in (1, 3)
        d.rectangle([a + 2, ay - 6, b - 2, ay + 6], fill=(48, 56, 70) if quiet else (60, 110, 170))
        ctext(d, (a + b) / 2, ay + 12, MONTHS[lang][i], F(20, True), DIM if quiet else FG)
        if quiet:
            ctext(d, (a + b) / 2, ay + 38, "—", F(16), GREY)
    n = len(TIMELINE)
    reveal = 0.75 * secs
    per_row = (n + 1) // 2
    bw = (x1 - x0) / per_row
    for i, (dt, lab) in enumerate(TIMELINE):
        appear = 0.4 + i * (reveal - 0.4) / n
        a = ease((t - appear) / 0.5)
        if a <= 0:
            continue
        top = (i % 2 == 0)
        k = i // 2
        cx = x0 + bw * (k + 0.5)
        bx0, bx1 = cx - bw / 2 + 8, cx + bw / 2 - 8
        if top:
            by0, by1 = 10, ay - 90
        else:
            by0, by1 = ay + 80, h - 10
        col = tuple(int(BG[j] + (ACC[j] - BG[j]) * a) for j in range(3))
        dx = X(dt)
        d.ellipse([dx - 7, ay - 7, dx + 7, ay + 7], fill=NUM if a > 0.99 else col)
        ey = by1 if top else by0
        d.line([(dx, ay - 8 if top else ay + 8), (cx, ey)], fill=col, width=2)
        rbox(d, (bx0, by0, bx1, by1), fill=PANEL, outline=col, width=2, r=10)
        dlab = f"{dt.day} {MONTHS[lang][dt.month - 7]}" if dt != date(2026, 9, 15) else \
            {"en": "Sep", "el": "Σεπ"}[lang]
        fcol = tuple(int(BG[j] + (FG[j] - BG[j]) * a) for j in range(3))
        ncol = tuple(int(BG[j] + (NUM[j] - BG[j]) * a) for j in range(3))
        d.text((bx0 + 10, by0 + 6), dlab, font=F(17, True), fill=ncol)
        lines, f, sz = fit_lines(d, L(lab, lang), bx1 - bx0 - 20, 18, max_lines=4, min_size=13)
        y = by0 + 32
        for ln in lines:
            d.text((bx0 + 10, y), ln, font=f, fill=fcol)
            y += sz + 4
    # "now" marker sweeping the axis
    frac = min(t / reveal, 1.0)
    nx = x0 + frac * (x1 - x0)
    d.polygon([(nx, ay - 12), (nx - 7, ay - 24), (nx + 7, ay - 24)], fill=NUM)
    return im


PIPE_BOXES = [
    ({"en": "2-D LiDAR", "el": "LiDAR 2-D"},
     {"en": "32 rays, plus goal direction and own motion", "el": "32 ακτίνες, μαζί με κατεύθυνση στόχου και ίδια κίνηση"}),
    ({"en": "Sigma-delta events", "el": "Γεγονότα sigma-delta"},
     {"en": "a spike only when a ray's nearness changes (ON / OFF)", "el": "αιχμή μόνο όταν αλλάζει η εγγύτητα μιας ακτίνας (ON / OFF)"}),
    ({"en": "SNN v2 navigator", "el": "Πλοηγός SNN v2"},
     {"en": "105 → ALIF 512 → ALIF 512 → 4, T = 5 ticks per decision", "el": "105 → ALIF 512 → ALIF 512 → 4, T = 5 βήματα ανά απόφαση"}),
    ({"en": "4 commands at 25 Hz", "el": "4 εντολές στα 25 Hz"},
     {"en": "forward · left · right · brake", "el": "εμπρός · αριστερά · δεξιά · φρένο"}),
    ({"en": "Spiking walker at 50 Hz", "el": "Βηματιστής με αιχμές στα 50 Hz"},
     {"en": "T = 2 with state carry → 12 joint targets", "el": "T = 2 με μεταφορά κατάστασης → 12 στόχοι αρθρώσεων"}),
    ({"en": "Go2 in MuJoCo", "el": "Go2 στο MuJoCo"},
     {"en": "PD motors, physics at 250 Hz: falls are real", "el": "κινητήρες PD, φυσική στα 250 Hz: οι πτώσεις είναι πραγματικές"}),
]


def draw_pipeline(t, secs, w, h, lang):
    im = new_canvas(w, h)
    d = SDraw(im)
    bw, bh, gap = 330, 140, (w - 3 * 330) // 4
    xs = [gap + i * (bw + gap) for i in range(3)]
    y_top, y_bot = 30, h - 30 - bh
    pos = [(xs[0], y_top), (xs[1], y_top), (xs[2], y_top), (xs[2], y_bot), (xs[1], y_bot), (xs[0], y_bot)]
    period = 6 * 0.7
    step = int((t % period) / 0.7)
    # arrows (drawn first)
    centers = [(x + bw / 2, y + bh / 2) for x, y in pos]
    links = []
    for i in range(6):
        a, b = pos[i], pos[(i + 1) % 6]
        if i in (0, 1):
            p0, p1 = (a[0] + bw + 4, a[1] + bh / 2), (b[0] - 6, b[1] + bh / 2)
        elif i == 2:
            p0, p1 = (a[0] + bw / 2, a[1] + bh + 4), (b[0] + bw / 2, b[1] - 6)
        elif i in (3, 4):
            p0, p1 = (a[0] - 4, a[1] + bh / 2), (b[0] + bw + 6, b[1] + bh / 2)
        else:
            p0, p1 = (a[0] + bw / 2, a[1] - 4), (b[0] + bw / 2, b[1] + bh + 6)
        links.append((p0, p1))
        arrow(d, p0, p1, (90, 110, 140) if i != step else NUM, width=4)
    lp0, lp1 = links[5]
    loop_lab = {"en": ["robot moves", "→ new scan"], "el": ["το ρομπότ κινείται", "→ νέα σάρωση"]}[lang]
    for q, ln in enumerate(loop_lab):
        d.text((lp0[0] + 14, (lp0[1] + lp1[1]) / 2 - 24 + q * 22), ln, font=F(17), fill=DIM)
    for i, ((head, body), (x, y)) in enumerate(zip(PIPE_BOXES, pos)):
        boxed_text(d, (x, y, x + bw, y + bh), head, body, lang, hl=(i == step))
    # energy tags
    tag = F(18, True)
    d.text((xs[2] + 8, y_top + bh + 8), {"en": "881 nJ / decision", "el": "881 nJ / απόφαση"}[lang], font=tag, fill=NUM)
    d.text((xs[1] + 8, y_bot - 30), {"en": "26.3 nJ / step", "el": "26,3 nJ / βήμα"}[lang], font=tag, fill=NUM)
    # moving pulse along the active link
    p0, p1 = links[step]
    fr = ((t % period) % 0.7) / 0.7
    px, py = p0[0] + (p1[0] - p0[0]) * fr, p0[1] + (p1[1] - p0[1]) * fr
    d.ellipse([px - 9, py - 9, px + 9, py + 9], fill=NUM)
    # side note: where adaptation and training enter
    note = {"en": "Training: MPC teacher + DAgger. Adaptation (ch. 8): frozen weights, estimator + pathways.",
            "el": "Εκπαίδευση: δάσκαλος MPC + DAgger. Προσαρμογή (κεφ. 8): παγωμένα βάρη, εκτιμητής + μονοπάτια."}[lang]
    ncx = (xs[1] + xs[2] + bw) / 2 - 40
    nl = wrap(d, note, F(17), 560)
    for q, ln in enumerate(nl):
        ctext(d, ncx, (y_top + bh + y_bot) / 2 - 11 * len(nl) + q * 22, ln, F(17), DIM)
    return im


RMA_BARS = [  # X3 README, mean of 13 navigation shifts, Δ success vs Frozen (pts)
    ({"en": "Oracle shift → pathways only", "el": "Oracle μετατόπιση → μόνο μονοπάτια"}, 19.0, GREY),
    ({"en": "Spiking ReS-RMA-v2 (trained)", "el": "Spiking ReS-RMA-v2 (εκπαιδευμένο)"}, 15.5, ACC),
    ({"en": "One-line heuristic (no training)", "el": "Ευρετική μίας γραμμής (χωρίς εκπαίδευση)"}, 14.6, NUM),
    ({"en": "Learned z only, pathways OFF", "el": "Μόνο μαθημένο z, μονοπάτια OFF"}, 2.1, BAD),
]


def draw_rma(t, secs, w, h, lang):
    t_switch = 0.45 * secs
    if t < t_switch + 0.8:
        a = _rma_diagram(t, w, h, lang)
        if t < t_switch:
            return a
        b = _rma_bars(0.0, w, h, lang)
        return Image.blend(a, b, (t - t_switch) / 0.8)
    return _rma_bars(t - t_switch - 0.8, w, h, lang)


def _rma_diagram(t, w, h, lang):
    im = new_canvas(w, h)
    d = SDraw(im)
    stage = int(t / 1.1)
    bh = 170
    left = (0, h / 2 - bh / 2, 220, h / 2 + bh / 2)
    est = (265, h / 2 - bh / 2 - 10, 505, h / 2 + bh / 2 + 10)
    pw, ph, px = 380, 118, 555
    top0 = (h - (3 * ph + 28)) / 2
    paths = [(px, top0 + q * (ph + 14), px + pw, top0 + q * (ph + 14) + ph) for q in range(3)]
    snn = (w - 205, h / 2 - 70, w, h / 2 + 70)
    boxed_text(d, left, {"en": "Reafference", "el": "Reafference"},
               {"en": "what the robot commanded vs what it then sensed",
                "el": "τι διέταξε το ρομπότ έναντι του τι αισθάνθηκε μετά"}, lang, hl=stage == 0)
    boxed_text(d, est, {"en": "Estimator", "el": "Εκτιμητής"},
               {"en": "spiking ReS-RMA-v2 (trained) OR a one-line heuristic (no training)",
                "el": "spiking ReS-RMA-v2 (εκπαιδευμένο) Ή ευρετική μίας γραμμής (χωρίς εκπαίδευση)"},
               lang, hl=stage == 1)
    arrow(d, (left[2] + 4, (left[1] + left[3]) / 2), (est[0] - 6, (est[1] + est[3]) / 2), (90, 110, 140))
    heads = [({"en": "Pathway A (hand-designed)", "el": "Μονοπάτι A (χειροποίητο)"},
              {"en": "yaw estimate → un-rotate the LiDAR scan", "el": "εκτίμηση στροφής → αντιστροφή της σάρωσης LiDAR"}, NUM),
             ({"en": "Pathway B (hand-designed)", "el": "Μονοπάτι B (χειροποίητο)"},
              {"en": "steer-bias estimate → trim neuron thresholds", "el": "εκτίμηση πόλωσης → διόρθωση κατωφλίων νευρώνων"}, NUM),
             ({"en": "Threshold manifold (learned)", "el": "Πολλαπλότητα κατωφλίων (μαθημένη)"},
              {"en": "latent z → per-neuron threshold shifts", "el": "λανθάνον z → μετατόπιση κατωφλίου ανά νευρώνα"}, ACC)]
    for i, ((hd, bd, col), pb) in enumerate(zip(heads, paths)):
        boxed_text(d, pb, hd, bd, lang, hl=stage == 2 + i, head_size=19, body_size=16, col=col)
        arrow(d, (est[2] + 4, (est[1] + est[3]) / 2), (pb[0] - 6, (pb[1] + pb[3]) / 2), (90, 110, 140), width=3)
        arrow(d, (pb[2] + 4, (pb[1] + pb[3]) / 2), (snn[0] - 6, (snn[1] + snn[3]) / 2), (90, 110, 140), width=3)
    boxed_text(d, snn, {"en": "Frozen SNN v2", "el": "Παγωμένο SNN v2"},
               {"en": "no weight writes", "el": "καμία εγγραφή βαρών"}, lang, hl=stage >= 5)
    return im


def _rma_bars(t, w, h, lang):
    im = new_canvas(w, h)
    d = SDraw(im)
    ctext(d, w / 2, 4, {"en": "Navigation (X3): Δ success vs frozen, mean of 13 shifts (pts)",
                        "el": "Πλοήγηση (X3): Δ επιτυχίας έναντι παγωμένου, μέσος όρος 13 μετατοπίσεων (μον.)"}[lang],
          F(22, True), FG)
    lx, bx0, bx1 = 40, 450, w - 360
    vmax = 20.0
    g = ease(t / 1.6)
    for i, (lab, v, col) in enumerate(RMA_BARS):
        y = 52 + i * 62
        d.text((lx, y + 8), L(lab, lang), font=F(20), fill=FG)
        d.rectangle([bx0, y, bx1, y + 40], fill=(30, 36, 48))
        xe = bx0 + (bx1 - bx0) * v / vmax * g
        d.rectangle([bx0, y, xe, y + 40], fill=col)
        d.text((xe + 10, y + 6), f"+{v:.1f}".replace(".", "," if lang == "el" else "."), font=F(22, True), fill=col)
    # equivalence bracket between the spiking and heuristic bars
    if t > 1.8:
        y1, y2 = 52 + 62 + 20, 52 + 2 * 62 + 20
        xb = bx0 + (bx1 - bx0) * 15.5 / vmax + 75
        d.line([(xb, y1), (xb + 14, y1), (xb + 14, y2), (xb, y2)], fill=GOOD, width=3)
        d.text((xb + 22, (y1 + y2) / 2 - 12), {"en": "+1.0 [−2.4, +4.3]: equivalent", "el": "+1,0 [−2,4, +4,3]: ισοδύναμα"}[lang],
               font=F(17, True), fill=GOOD)
    if t > 2.6:
        y = 52 + 4 * 62 + 6
        d.line([(lx, y), (w - lx, y)], fill=(60, 70, 85), width=2)
        txt = {"en": "Locomotion (X2): one-line heuristic 77 % of the oracle gain · fixed stiffness boost 64 % · spiking estimator 65 % (indirect)",
               "el": "Βάδιση (X2): ευρετική μίας γραμμής 77 % του κέρδους oracle · σταθερή ενίσχυση ακαμψίας 64 % · spiking εκτιμητής 65 % (έμμεσα)"}[lang]
        lines, f, sz = fit_lines(d, txt, w - 2 * lx, 20, max_lines=2)
        for k, ln in enumerate(lines):
            d.text((lx, y + 12 + k * (sz + 6)), ln, font=f, fill=NUM)
    return im


ENERGY = [
    ({"en": "Navigator, nJ per decision", "el": "Πλοηγός, nJ ανά απόφαση"}, [
        ({"en": "dense int8 MLP", "el": "πυκνό int8 MLP"}, 2376, GREY, None),
        ({"en": "sparse int8 MLP", "el": "αραιό int8 MLP"}, 1204, GREY, None),
        ({"en": "SNN v2", "el": "SNN v2"}, 881, ACC, None),
        ({"en": "own 3-bit twin", "el": "δίδυμο 3-bit"}, 735, GOOD, "709–762"),
    ]),
    ({"en": "Walker, nJ per step", "el": "Βηματιστής, nJ ανά βήμα"}, [
        ({"en": "int8 MLP", "el": "int8 MLP"}, 127.4, GREY, None),
        ({"en": "spiking walker", "el": "με αιχμές"}, 26.3, ACC, None),
    ]),
    ({"en": "Full stack, µJ per metre", "el": "Πλήρης στοίβα, µJ ανά μέτρο"}, [
        ({"en": "SNN v2 + MLP walker", "el": "SNN v2 + MLP βηματ."}, 170.2, GREY, None),
        ({"en": "all spiking", "el": "όλα με αιχμές"}, 59.2, ACC, None),
    ]),
]


def draw_energy(t, secs, w, h, lang):
    im = new_canvas(w, h)
    d = SDraw(im)
    widths = [0.44, 0.26, 0.30]
    x = 10
    for p, (title, bars) in enumerate(ENERGY):
        pw = int((w - 20) * widths[p])
        rbox(d, (x + 6, 0, x + pw - 6, h - 4), fill=(22, 27, 37), outline=(50, 60, 76), r=12)
        ctext(d, x + pw / 2, 10, L(title, lang), F(21, True), FG)
        vmax = max(b[1] for b in bars) * 1.12
        n = len(bars)
        base_y, top_y = h - 70, 105
        slot = (pw - 30) / n
        g = ease((t - 0.3 - 0.5 * p) / 1.5)
        for i, (lab, v, col, rng) in enumerate(bars):
            cx = x + 15 + slot * (i + 0.5)
            bwid = min(70, slot * 0.55)
            yh = base_y - (base_y - top_y) * v / vmax * g
            d.rectangle([cx - bwid / 2, yh, cx + bwid / 2, base_y], fill=col)
            if g > 0.98:
                vs = rng if rng else (f"{v:g}" if v >= 100 else f"{v:.1f}")
                if lang == "el":
                    vs = vs.replace(".", ",")
                ctext(d, cx, yh - 28, vs, F(19, True), col)
            for k, ln in enumerate(wrap(d, L(lab, lang), F(16), slot - 6)[:2]):
                ctext(d, cx, base_y + 8 + k * 20, ln, F(16), DIM)
        x += pw
    if t > 3.2:
        note = {"en": "Full stack: −65 % energy per metre, but −5.9 pts success.",
                "el": "Πλήρης στοίβα: −65 % ενέργεια ανά μέτρο, αλλά −5,9 μον. επιτυχία."}[lang]
        x3 = 10 + int((w - 20) * 0.70)
        for k, ln in enumerate(wrap(d, note, F(16, True), int((w - 20) * 0.30) - 30)):
            d.text((x3 + 24, 44 + k * 21), ln, font=F(16, True), fill=NUM)
    return im


DIAGRAMS = {"timeline": draw_timeline, "pipeline": draw_pipeline, "rma": draw_rma, "energy": draw_energy}


# --------------------------------------------------------------------------------------------
# Scene planning (durations, loops) and rendering
# --------------------------------------------------------------------------------------------
CARD_SECS = 3.5


def nframes(secs):
    """Frames for a scene: rounded UP, so the last loop of a clip is never shortened by rounding."""
    return int(math.ceil(secs * FPS - 1e-6))


def gif_total(path):
    frames, durs = short.load_frames(ROOT / path)
    return frames, durs, sum(durs) / 1000.0


def video_info(path):
    """(n_frames, seconds, fps, (w, h)) of an mp4."""
    rd = imageio_ffmpeg.read_frames(str(ROOT / path))
    meta = next(rd)
    rd.close()
    n, secs = imageio_ffmpeg.count_frames_and_secs(str(ROOT / path))
    return n, secs, meta["fps"], tuple(meta["size"])


def plan_scene(sc):
    """Fill sc['secs'] and sc['panels'] (per-panel loops / hold) according to the whole-clip rule."""
    if sc["kind"] in ("card", "diagram", "img"):
        sc.setdefault("secs", CARD_SECS)
        sc["panels"] = []
        return sc
    if sc["kind"] == "chapter":
        sc["secs"] = CARD_SECS
        sc["panels"] = []
        return sc
    if sc["kind"] == "video":
        n, secs, vfps, size = video_info(sc["src"])
        sc["secs"] = n / vfps  # played once, whole
        sc["panels"] = [{"path": sc["src"], "T": n / vfps, "frames": n, "loops": 1, "play": n / vfps,
                         "hold": 0.0, "fps": vfps, "size": size}]
        return sc
    srcs = sc["src"] if isinstance(sc["src"], list) else [sc["src"]]
    infos = []
    for p in srcs:
        im = Image.open(ROOT / p)
        n = getattr(im, "n_frames", 1)
        tot = 0
        for k in range(n):
            im.seek(k)
            tot += max(int(im.info.get("duration", 100) or 100), 20)
        T = tot / 1000.0
        loops = max(1, math.ceil(MIN_READ_S / T - 1e-9))
        infos.append({"path": p, "T": T, "frames": n, "loops": loops})
    S_ = max(i["loops"] * i["T"] for i in infos)
    for i in infos:
        i["loops"] = max(i["loops"], int(math.floor(S_ / i["T"] + 1e-9)))
        i["play"] = i["loops"] * i["T"]
        i["hold"] = S_ - i["play"]
    sc["secs"] = S_
    sc["panels"] = infos
    return sc


def regrid(img, spec):
    src_cols, rows, cols = spec
    pw = img.width // src_cols
    out = Image.new("RGB", (pw * cols, img.height * rows), BG)
    for k in range(src_cols):
        r, c = divmod(k, cols)
        out.paste(img.crop((k * pw, 0, (k + 1) * pw, img.height)), (c * pw, r * img.height))
    return out


def P(v):
    """Logical -> physical pixel."""
    return int(round(v * K))


class Frame:
    """Static canvas (header + footer) for one scene, plus the content box (logical coordinates)."""

    def __init__(self, sc, lang, chapter_idx):
        self.c = Image.new("RGB", (PW, PH), BG)
        d = SDraw(self.c)
        if sc["kind"] in ("card", "chapter"):
            self.box = None
            self._card(d, sc, lang)
            return
        if chapter_idx is not None:
            tag = f"{chapter_idx + 1} · {upper(L(CHAPTERS[chapter_idx]['title'], lang))}"
        else:
            tag = {"en": "OVERVIEW", "el": "ΕΠΙΣΚΟΠΗΣΗ"}[lang]
        dt = L(sc.get("date", ""), lang)
        dtw = d.textlength(dt, font=F(18, True)) if dt else 0
        tg, tgf, _ = fit_lines(d, tag, W - 100 - dtw, 17, True, max_lines=1, min_size=13)
        d.text((40, 12), tg[0], font=tgf, fill=ACC)
        if dt:
            d.text((W - 40 - dtw, 12), dt, font=F(18, True), fill=NUM)
        tl, tf, _ = fit_lines(d, L(sc["title"], lang), W - 80, 34, True, max_lines=1, min_size=24)
        d.text((40, 36), tl[0], font=tf, fill=FG)
        # footer
        maxw = W - 80
        what_lines, wf, ws = fit_lines(d, L(sc["what"], lang), maxw, 23, max_lines=2, min_size=18)
        badge = L(BADGES[sc["badge"]], lang) if sc.get("badge") else ""
        bf = F(15, True)
        bwid = d.textlength(badge, font=bf) + 20 if badge else 0
        num_lines, nf, ns = fit_lines(d, L(sc["num"], lang), maxw - bwid - 12, 21, True, max_lines=2, min_size=16)
        foot_h = 14 + len(what_lines) * (ws + 8) + 6 + len(num_lines) * (ns + 7) + 16
        y = H - foot_h
        d.rectangle([0, y - 6, W, H], fill=(22, 27, 37))
        d.line([(0, y - 6), (W, y - 6)], fill=(50, 60, 76), width=2)
        y += 6
        for ln in what_lines:
            d.text((40, y), ln, font=wf, fill=FG)
            y += ws + 8
        y += 4
        if badge:
            rbox(d, (40, y + 2, 40 + bwid, y + ns + 6), fill=(60, 70, 90), outline=NUM, width=1, r=8)
            d.text((50, y + (ns + 8 - 15) / 2 - 1), badge, font=bf, fill=NUM)
        nx = 40 + bwid + 12
        for ln in num_lines:
            d.text((nx, y), ln, font=nf, fill=NUM)
            y += ns + 7
        top = 86 if sc["kind"] != "video" else 80
        side = 40 if sc["kind"] != "video" else 16
        self.box = (side, top, W - side, H - foot_h - 12)

    def _card(self, d, sc, lang):
        if sc["kind"] == "chapter":
            ch = CHAPTERS[sc["ch"]]
            lab = f"{L(UI['chapter'], lang)} {sc['ch'] + 1} / {len(CHAPTERS)}"
            ctext(d, W / 2, 190, lab, F(26, True), ACC)
            tl, tf, _ = fit_lines(d, L(ch["title"], lang), W - 120, 54, True, max_lines=1, min_size=30)
            ctext(d, W / 2, 240, tl[0], tf, FG)
            ctext(d, W / 2, 330, L(ch["dates"], lang), F(26, True), NUM)
            lines, f, s = fit_lines(d, L(ch["sub"], lang), W - 200, 26, max_lines=2)
            y = 390
            for ln in lines:
                ctext(d, W / 2, y, ln, f, DIM)
                y += s + 10
            return
        tl, tf, _ = fit_lines(d, L(sc["title"], lang), W - 120, 50, True, max_lines=1, min_size=34)
        lines = [L(x, lang) for x in sc["lines"]]
        gap = 44 if len(lines) <= 4 else 40
        y = 330 - gap // 2 * len(lines)
        ctext(d, W / 2, y - 80, tl[0], tf, FG)
        for i, ln in enumerate(lines):
            ll, f, s = fit_lines(d, ln, W - 100, 25, max_lines=1, min_size=17)
            ctext(d, W / 2, y, ll[0], f, ACC if i == 0 else DIM)
            y += gap


def scene_frames(sc, lang):
    """Yield (frame ndarray, PH x PW x 3) for one planned scene."""
    chapter_idx = sc.get("ch")
    fr = Frame(sc, lang, chapter_idx)
    n_out = nframes(sc["secs"])
    if fr.box is None:
        arr = np.asarray(fr.c)
        for _ in range(n_out):
            yield arr
        return
    x0, y0, x1, y1 = fr.box
    bw, bh = x1 - x0, y1 - y0
    X0, Y0, BW, BH = P(x0), P(y0), P(bw), P(bh)  # physical content box
    k = sc["kind"]
    if k == "diagram":
        fn = DIAGRAMS[sc["draw"]]
        for i in range(n_out):
            c = fr.c.copy()
            c.paste(fn(i / FPS, sc["secs"], bw, bh, lang), (X0, Y0))
            yield np.asarray(c)
        return
    if k == "img":
        src = Image.open(ROOT / sc["src"]).convert("RGB")
        keys = sc.get("zoom") or [(0, (0, 0, 1, 1)), (1, (0, 0, 1, 1))]
        last = None
        for i in range(n_out):
            u = i / max(1, n_out - 1)
            j = max(q for q in range(len(keys)) if keys[q][0] <= u + 1e-9)
            j2 = min(j + 1, len(keys) - 1)
            ua, ra = keys[j]
            ub, rb = keys[j2]
            s = 0 if j2 == j or ub == ua else ease((u - ua) / (ub - ua))
            r = tuple(round(ra[m] + (rb[m] - ra[m]) * s, 4) for m in range(4))
            if last is None or last[0] != r:
                crop = src.crop((int(r[0] * src.width), int(r[1] * src.height),
                                 int(r[2] * src.width), int(r[3] * src.height)))
                g = short.fit(crop, BW, BH)
                c = fr.c.copy()
                c.paste(g, (X0 + (BW - g.width) // 2, Y0 + (BH - g.height) // 2))
                last = (r, np.asarray(c))
            yield last[1]
        return
    if k == "video":
        p = sc["panels"][0]
        vw, vh = p["size"]
        rd = imageio_ffmpeg.read_frames(str(ROOT / p["path"]))
        next(rd)
        cur_idx, cur = -1, None
        try:
            for i in range(n_out):
                want = min(int(i / FPS * p["fps"] + 1e-6), p["frames"] - 1)
                while cur_idx < want:
                    cur = next(rd)
                    cur_idx += 1
                    img = None
                if img is None:
                    img = Image.frombuffer("RGB", (vw, vh), cur, "raw", "RGB", 0, 1)
                    g = short.fit(img, BW, BH)
                    c = fr.c.copy()
                    c.paste(g, (X0 + (BW - g.width) // 2, Y0 + (BH - g.height) // 2))
                    arr = np.asarray(c)
                yield arr
        finally:
            rd.close()
        return
    # gif / pair: frames are fitted on demand (memory), the last fitted frame is cached per panel
    panels = sc["panels"]
    npan = len(panels)
    label_h = 30 if npan > 1 else 0
    gapx = 24
    pw = (bw - gapx * (npan - 1)) // npan
    PWP, PLH, PGAP = P(pw), P(label_h), P(gapx)
    d = SDraw(fr.c)
    data = []
    for pi, p in enumerate(panels):
        frames, durs = short.load_frames(ROOT / p["path"])
        px = x0 + pi * (pw + gapx)
        if npan > 1:
            lab = L(sc["labels"][pi], lang)
            col = sc.get("label_col", [FG] * npan)[pi]
            ll, lf, _ = fit_lines(d, lab, pw, 21, True, max_lines=1, min_size=14)
            ctext(d, px + pw / 2, y0, ll[0], lf, col)
        data.append({"frames": frames, "t_cum": np.cumsum(durs) / 1000.0, "PX": X0 + pi * (PWP + PGAP),
                     "cache": (-1, None)})
    grid = sc.get("grid")
    for i in range(n_out):
        t = i / FPS
        c = fr.c.copy()
        for dd, p in zip(data, panels):
            t_cum = dd["t_cum"]
            T = t_cum[-1]
            if t < p["play"] - 1e-9:
                idx = int(np.searchsorted(t_cum, t % T, side="right"))
            else:
                idx = len(dd["frames"]) - 1  # finished its whole loops: hold the last frame
            idx = min(idx, len(dd["frames"]) - 1)
            if dd["cache"][0] != idx:
                f = dd["frames"][idx]
                if grid:
                    f = regrid(f, grid)
                dd["cache"] = (idx, short.fit(f, PWP, BH - PLH))
            g = dd["cache"][1]
            c.paste(g, (dd["PX"] + (PWP - g.width) // 2, Y0 + PLH + (BH - PLH - g.height) // 2))
        yield np.asarray(c)


def chapter_of(sc):
    return sc.get("ch")


def render(lang, out: Path, scenes, log, threads=8):
    out.parent.mkdir(parents=True, exist_ok=True)
    total_frames = sum(nframes(sc["secs"]) for sc in scenes)
    # chapter tick positions on the global progress bar
    ticks, acc = [], 0
    for sc in scenes:
        if sc["kind"] == "chapter":
            ticks.append(int(acc / total_frames * PW))
        acc += nframes(sc["secs"])
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{PW}x{PH}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium",
           "-crf", "22", "-tune", "animation", "-threads", str(threads), "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(out)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    k = 0
    bar = P(5)
    for si, sc in enumerate(scenes):
        for fr in scene_frames(sc, lang):
            a = np.array(fr, copy=True)
            a[PH - bar:PH, :] = (40, 46, 58)
            a[PH - bar:PH, :int((k + 1) / total_frames * PW)] = ACC
            for tx in ticks:
                a[PH - P(9):PH, max(0, tx - 1):tx + 2] = NUM
            p.stdin.write(a.tobytes())
            k += 1
        print(f"  [{lang}] scene {si + 1}/{len(scenes)} done ({k}/{total_frames} frames)", flush=True)
    p.stdin.close()
    p.wait()
    msg = f"wrote {out} ({k / FPS:.1f} s, {out.stat().st_size / 1e6:.1f} MB)"
    print(msg)
    log.append(msg)


def plan_log(scenes):
    rows, t = [], 0.0
    for i, sc in enumerate(scenes):
        name = sc.get("draw") or (sc["src"] if isinstance(sc.get("src"), str) else None)
        title = L(sc.get("title", ""), "en") if sc["kind"] != "chapter" else \
            "CHAPTER: " + L(CHAPTERS[sc["ch"]]["title"], "en")
        rows.append(f"{i:02d}  t={t:6.1f}s  dur={sc['secs']:5.1f}s  {sc['kind']:7s}  {title}")
        for p in sc["panels"]:
            kind = "mp4" if sc["kind"] == "video" else "gif"
            rows.append(f"      {kind} {p['path']}: T={p['T']:.2f}s x {p['loops']} whole loop(s) = "
                        f"{p['play']:.2f}s played, hold last frame {p['hold']:.2f}s")
            assert p["loops"] >= 1 and abs(p["play"] - p["loops"] * p["T"]) < 1e-6
            assert p["hold"] >= -1e-9
        if sc["kind"] == "img":
            rows.append(f"      png {sc['src']} (static, pan/zoom)")
        t += sc["secs"]
    n = sum(nframes(sc["secs"]) for sc in scenes)
    rows.append(f"TOTAL {n} frames = {n / FPS:.1f} s ({n / FPS / 60:.2f} min) at {FPS} fps, {len(scenes)} scenes")
    return rows


# --------------------------------------------------------------------------------------------
# Coverage inventory
# --------------------------------------------------------------------------------------------
TOPIC_RULES = [  # (substring in path, topic) — first match wins
    ("docs/explainer", "diagram / explainer"), ("docs/assets", "diagram / explainer"),
    ("F2_plasticity_engine/fig_datapath", "FPGA / diagram"),
    ("F3_hls_synthesis", "FPGA / synthesis (F3-F5)"), ("F4_narrow_types", "FPGA / synthesis (F3-F5)"),
    ("F5_walker_fpga", "FPGA / synthesis (F3-F5)"),
    ("V3_1_gated", "closed-loop RMA + safety (V3, V3.1)"), ("V3_closed_loop", "closed-loop RMA + safety (V3, V3.1)"),
    ("I3_dead_leg", "dead leg (I3, locomotion)"),
    ("T1C_walker_checks", "terrain walker checks (T1C)"),
    ("T1_terrain_walker", "terrain walker: stairs / slopes / rough / gaps (T1)"),
    ("LC5_terrain_walker_stack", "full stack with terrain walker (L-C5)"), ("media/hq_clips", "full stack with terrain walker (L-C5)"),
    ("docs/meeting_hatzilygeroudis", "meeting animations (other session; audited, not used)"),
    ("M4b_terrain_walk_compare", "terrain: ice / sand (navigation)"),
    ("E2b_body_shifts/gifs/terrain", "terrain: ice (navigation, body shift)"),
    ("LRTMA_locomotion/gifs/gif_05_ice", "terrain: ice (locomotion)"),
    ("push_recovery", "push / kick (locomotion)"),
    ("X3_nav_heuristic_control", "X3 navigation heuristic control (audit)"),
    ("X2_pathwayA_controls", "X2 locomotion heuristic control (audit)"),
    ("X1_d34_rebaseline", "X1 re-baseline (audit)"),
    ("walk_crouch", "locomotion FAILURE / fall"), ("_fall", "locomotion FAILURE / fall"),
    ("fail_", "locomotion FAILURE / fall"), ("all_fall", "locomotion FAILURE / fall"),
    ("LC_full_stack", "full stack (navigator + walker)"), ("LC2_", "full stack (navigator + walker)"),
    ("LC3_", "full stack (navigator + walker)"), ("LC4_", "full stack (navigator + walker)"),
    ("gif_06_fullstack", "full stack (navigator + walker)"),
    ("LB_weak_leg", "weak leg (locomotion)"), ("LRTMA_locomotion/gifs", "weak leg / injury (Track 3 L-RTMA)"),
    ("LRTMA_locomotion", "Track 3 L-RTMA (locomotion)"),
    ("E2b_body_shifts", "body shift: weak actuator / payload / torque loss (navigation)"),
    ("S4b_gate_heldout", "body shift: actuator asymmetry (navigation)"),
    ("RTMA_v2_heavy/gifs/gif_08", "FPGA / int8 parity (simulated)"),
    ("/RTMA_", "Track 3 spiking RMA (navigation)"), ("X3_nav", "Track 3 spiking RMA (navigation)"),
    ("weak_", "weak leg (locomotion)"), ("_ice", "terrain: ice / sand (all)"), ("_sand", "terrain: ice / sand (all)"),
    ("terrain_", "terrain: ice / sand (all)"),
    ("DA2_accumulate_write", "devices (memristive)"), ("DA_device_plasticity", "devices (memristive)"),
    ("L9c_device_walker", "devices (walker)"), ("l9_dev", "devices (walker)"),
    ("F1_fixed_point", "FPGA / fixed point"), ("F2_plasticity_engine", "FPGA"),
    ("E1_energy", "energy"), ("M6_energy", "energy"), ("L8_temporal_shrink/energy", "energy"),
    ("learning_curves", "plasticity / learning curves"), ("P1_powered", "plasticity / learning curves"),
    ("P2_snn_v2", "plasticity / learning curves"), ("M11_", "plasticity / learning curves"),
    ("M13_", "plasticity / learning curves"), ("M14_", "plasticity mechanism"),
    ("M0_scaffold", "plasticity mechanism"), ("D4_popenc", "plasticity / learning curves"),
    ("AV_avoidability", "navigation: moving obstacles / crowd / pursuer"),
    ("E4_world_shifts", "navigation: moving obstacles / crowd / pursuer"),
    ("M12", "navigation: moving obstacles (imitation gap)"),
    ("lidar_yaw", "navigation: LiDAR yaw shift"), ("steer", "navigation: steering bias"),
    ("e1_", "navigation: trap maps"), ("traps", "navigation: trap maps"), ("BL_deadlock", "navigation: deadlock controls"),
    ("P3_adaptation", "navigation: shifts + adaptation"), ("P4_dr_ceiling", "navigation: shifts + adaptation"),
    ("S4_homeostatic", "navigation: shifts + adaptation"), ("S5_integral", "navigation: shifts + adaptation"),
    ("E56_", "navigation: shifts + adaptation"), ("E7_", "navigation: shifts + adaptation"),
    ("R4_shifts", "navigation: shift catalogue"), ("AU_experiment_audit", "audit replays"),
    ("HR_headroom", "audit / headroom"),
    ("T1_teacher", "navigation: teacher (MPC)"), ("T2_student", "navigation: SNN v2 student"),
    ("R3_", "navigation: SNN v2 student"),
    ("D3_go2_nav_env", "navigation: environment"), ("M1b_expert", "navigation: teacher (A*)"),
    ("M1_env", "navigation: environment"), ("M2_mlp", "navigation: MLP baseline"), ("M3_snn", "navigation: first SNN"),
    ("M4_pilot", "plasticity pilot (R-STDP)"), ("M4b_extras", "plasticity pilot (R-STDP)"),
    ("M5_full", "plasticity / navigation (M5)"), ("custom_map_demo", "navigation: demo map"),
    ("ceiling_test", "plasticity / learning curves"),
    ("L9_mujoco", "locomotion SUCCESS (spiking walker)"), ("L9b_", "locomotion SUCCESS (spiking walker)"),
    ("L4_gait_check", "locomotion SUCCESS (spiking walker)"), ("L5_energy", "locomotion SUCCESS (spiking walker)"),
    ("L8_temporal", "locomotion SUCCESS (spiking walker)"), ("LA_cpg", "locomotion SUCCESS (CPG walker)"),
    ("D2_", "locomotion SUCCESS (MLP walker / platform)"), ("D3a_", "locomotion SUCCESS (MLP walker / platform)"),
    ("P1_quadruped", "locomotion SUCCESS (MLP walker / platform)"), ("P1_go2_mujoco", "platform (standing)"),
    ("R1_", "review / planning"), ("R2_", "review / planning"),
]


def topics_of(rel):
    """All matching topics, in rule order; the first one is the primary topic."""
    out = []
    for key, topic in TOPIC_RULES:
        if key in rel and topic not in out:
            out.append(topic)
    return out or ["other"]


def short_rows():
    """Scene list of the short video (same whole-loop rule; durations computed, not read from the mp4)."""
    rows, t = [], 0.0
    for i, sc in enumerate(short.SCENES):
        n = short.scene_len(sc[0], sc[1], sc[5])
        rows.append(f"| {i} | {t:.1f} s | {n / short.FPS:.2f} s | {sc[0]} | {sc[3]} | {sc[1] or 'text card'} |")
        t += n / short.FPS
    return ["", f"## Scene list of the short video (`media/thesis_journey_short.mp4`, 1920x1080, H.264, {short.FPS} fps, {t:.1f} s)",
            "", "| # | start | duration | kind | scene | source |", "|---|---|---|---|---|---|"] + rows


def write_coverage(scenes, paths):
    used = {}
    for sc in scenes:
        srcs = sc.get("src")
        for s in ([srcs] if isinstance(srcs, str) else (srcs or [])):
            used[s] = sc
    short_used = {sc[1] for sc in short.SCENES if sc[1]}
    gifs = sorted([p.relative_to(ROOT).as_posix() for p in ROOT.glob("archive/**/*.gif")] +
                  [p.relative_to(ROOT).as_posix() for p in ROOT.glob("docs/explainer/*.gif")] +
                  [p.relative_to(ROOT).as_posix() for p in ROOT.glob("docs/meeting_hatzilygeroudis/visuals/*.gif")])
    mp4s = sorted(p.relative_to(ROOT).as_posix() for p in ROOT.glob("media/hq_clips/*.mp4"))
    pngs_all = sorted(p.relative_to(ROOT).as_posix() for p in ROOT.glob("archive/**/*.png"))
    pngs = [p for p in pngs_all if "/frames/" not in p and not p.endswith("_strip.png") and "/gifs/" not in p]
    pngs += sorted(p.relative_to(ROOT).as_posix() for p in ROOT.glob("docs/explainer/*.png"))
    pngs += ["docs/assets/img/architecture.svg"]
    by_topic: dict = {}
    any_topic: dict = {}
    for kind, lst in (("GIF", gifs), ("MP4", mp4s), ("PNG", pngs)):
        for rel in lst:
            tps = topics_of(rel)
            by_topic.setdefault(tps[0], []).append((kind, rel, tps[1:]))
            for tp in tps:
                any_topic.setdefault(tp, []).append(rel)
    # scene list with sources and durations (both languages have identical timing)
    scene_rows, t = [], 0.0
    for i, sc in enumerate(scenes):
        if sc["kind"] == "chapter":
            title = f"**Chapter {sc['ch'] + 1}: {L(CHAPTERS[sc['ch']]['title'], 'en')}**"
        else:
            title = L(sc.get("title", ""), "en")
        srcs = sc.get("src")
        srcs = [srcs] if isinstance(srcs, str) else (srcs or [])
        if sc["kind"] == "diagram":
            src_txt = f"new diagram `{sc['draw']}`"
        elif srcs:
            src_txt = "<br>".join(f"`{x}`" for x in srcs)
        else:
            src_txt = "text card"
        how = ""
        if sc["panels"]:
            how = "; ".join(f"{q['loops']}× {q['T']:.2f} s" + (f" + hold {q['hold']:.2f} s" if q["hold"] > 1e-6 else "")
                            for q in sc["panels"])
        elif sc["kind"] == "img":
            how = "still, pan/zoom"
        scene_rows.append(f"| {i:02d} | {int(t // 60)}:{t % 60:04.1f} | {sc['secs']:.1f} s | {sc['kind']} | {title} | {src_txt} | {how} |")
        t += sc["secs"]
    n_tot = sum(nframes(sc["secs"]) for sc in scenes)
    lines = [
        "# Video coverage: every visual in the archive vs the journey videos",
        "",
        f"Generated by `scripts/make_full_journey_video.py` on {date.today().isoformat()} (rerun it to refresh). Videos (not in git, `media/`):",
        "`media/thesis_journey_full.mp4` (English), `media/thesis_journey_full_el.mp4` (Greek), both "
        f"{PW}x{PH}, H.264, {FPS} fps, {n_tot / FPS:.1f} s ({n_tot / FPS / 60:.1f} min), and the short "
        "`media/thesis_journey_short.mp4` (`scripts/make_short_journey_video.py`). The 12 Dec versions are kept in "
        "`media/archive_2026-12-12/`.",
        "",
        "## Scene list of the full video (start time, duration, source)",
        "",
        "Every GIF plays an integer number of whole loops (column 'whole loops'); in two-panel scenes the shorter panel",
        "holds its last frame. MP4 clips play once, start to end, frame for frame (25 fps).",
        "",
        "| # | start | duration | kind | scene | source | whole loops |",
        "|---|---|---|---|---|---|---|",
    ] + scene_rows + short_rows() + [
        "",
        "## Animations from the other session (docs/meeting_hatzilygeroudis/visuals): audited 15 Dec, NOT used",
        "",
        "All three were checked frame by frame (the `_p25/_p55/_p88` stills and the generator's strings) against the",
        "archive READMEs. Each shows at least one number that the READMEs do not support, so none is in the video",
        "(the files were not edited):",
        "",
        "* `anim_snn_architecture.gif`: \"63% energy saved by 187->64 scan compression\" (T1 README §4.3: compression is",
        "  63 % *of the saving* vs the MLP student, 126 of 199 nJ, i.e. about 24 % of its 528 nJ); \"sparse ~12%\" on both",
        "  SNN v2 ALIF layers (P2_snn_v2 README: L1 6.1–6.6 %, L2 2.6–3.3 % per neuron-tick); \"12.6k\" ReS-RMA weights",
        "  (in no README; the v1 ReS-RMA has 6,336 parameters).",
        "* `anim_fpga_architecture.gif`: \"173 us\" on the F4 navigator core (173 µs is the F3 latency; F4 is 151 µs median,",
        "  165 µs max per frozen STEP); the KV260 panel is titled \"post-route\" but the walker / adapter K26 rows are HLS",
        "  only (F5 §7); \"FITS (139/140)\" omits F5's caveat that the 1-BRAM margin is not usable with an AXI-DMA.",
        "* `anim_closed_loop_v31.gif`: \"Open-loop v2 (saturates ~34 deg)\" (V3 README: 36–39°); the traces are synthetic",
        "  but not labelled as such (the real trace, V3.1 `fig_psi_traces` / GIF strip, oscillates 40–80°); \"Unfixable",
        "  freeze\" is not one of the tested OOM5 faults; \"GATE: CLOSED (zero drift)\" overstates the leak.",
        "",
        "* **in full video?** = used in the full video; **in short?** = used in the short video.",
        f"* Inventory: {len(gifs)} GIFs (all of `archive/**`, `docs/explainer`, the meeting animations), {len(mp4s)} MP4 clips"
        f" (`media/hq_clips`) and {len(pngs)} key figures.",
        f"  Excluded from the PNG list: {len(pngs_all) - len(pngs) + 0} GIF stills, `_strip.png` companions and",
        "  `frames/` sequences (each belongs to a GIF listed here).",
        "* Topic = first matching rule in `TOPIC_RULES` (primary); other matching topics are listed as 'also'.",
        "",
        "## Coverage summary (a file counts for every topic it matches)",
        "",
        "| topic | files | GIFs | in full video | in short video |",
        "|---|---|---|---|---|",
    ] + [
        f"| {tp} | {len(fs)} | {sum(f.endswith('.gif') for f in fs)} | {sum(f in used for f in fs)} | "
        f"{sum(f in short_used for f in fs)} |" for tp, fs in sorted(any_topic.items())
    ] + [
        "",
        "## New explanatory animations made for the full video (no archive file)",
        "",
        "| diagram | what it shows | numbers from |",
        "|---|---|---|",
        "| timeline | project milestones, Jul – Dec 2026 (Aug / Oct: no diary entries), up to 15 Dec | docs/DIARY_SHORT.md, F3–F5, V3.1, I3, T1, LC5 READMEs |",
        "| pipeline | LiDAR → sigma-delta events → SNN v2 → 4 commands (25 Hz) → spiking walker (50 Hz) → Go2 / MuJoCo (250 Hz) | P2_snn_v2, L9, LC_full_stack READMEs |",
        "| rma | estimator → Pathway A (LiDAR un-rotation), Pathway B (threshold trim), threshold manifold → frozen SNN v2; X3 bars +19.0 / +15.5 / +14.6 / +2.1; X2 77 % / 64 % / 65 % | X3, X2 READMEs |",
        "| energy | navigator nJ/decision (2376 / 1204 / 881 / 709–762), walker nJ/step (127.4 / 26.3), full stack µJ/m (170.2 / 59.2) | P2_snn_v2, L9, LC_full_stack READMEs |",
        "",
        "## Topics that do not exist (or were left out)",
        "",
        "* **Stairs, slopes, rough ground, boxes, gaps now exist** (T1, Isaac Lab, re-checked in MuJoCo; 15 Dec) and are in",
        "  chapter 11. The 12 Dec video's card 'no stairs were ever simulated' was correct then and has been replaced.",
        "* **Sand was never run for the walker** (E2b README §7: 'the terrain shift is ice only'; LC5 ran ice μ 0.15 only).",
        "* **No board / no real robot:** every FPGA number is a Vitis/Vivado report; power is vectorless.",
        "* `docs/assets/img/architecture.svg` (system architecture) is an SVG and could not be rasterised here",
        "  (no SVG renderer installed); the new `pipeline` animation covers the same content.",
        "* Caveats on archive GIFs: `M4b_terrain_walk_compare/mlp_sand.gif` and `snn_frozen_sand.gif` record episode 0",
        "  unconditionally and their outcome is not audited (README), so the video uses the verified `snn_rstdp_sand.gif`.",
        "",
        "## Inventory by topic",
        "",
    ]
    for topic in sorted(by_topic):
        items = by_topic[topic]
        n_in = sum(1 for _, r, _a in items if r in used)
        lines += [f"### {topic} ({len(items)} files, {n_in} in the full video)", "",
                  "| file | type | in full video? | in short? | also | scene |", "|---|---|---|---|---|---|"]
        for kind, rel, also in items:
            sc = used.get(rel)
            scn = L(sc["title"], "en") if sc else ""
            lines.append(f"| `{rel}` | {kind} | {'**yes**' if sc else 'no'} | {'yes' if rel in short_used else 'no'} "
                         f"| {'; '.join(also)} | {scn} |")
        lines.append("")
    txt = "\n".join(lines) + "\n"
    for p in paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(txt, encoding="utf-8")
        print(f"wrote {p}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", choices=["en", "el", "both"], default="both")
    ap.add_argument("--out-en", default="media/thesis_journey_full.mp4")
    ap.add_argument("--out-el", default="media/thesis_journey_full_el.mp4")
    ap.add_argument("--plan", action="store_true", help="plan + coverage only, no rendering")
    ap.add_argument("--no-coverage", action="store_true")
    ap.add_argument("--preview", default=None, help="write still frames of every scene to this folder, no video")
    ap.add_argument("--only", default=None, help="preview: comma-separated scene indices")
    ap.add_argument("--threads", type=int, default=8, help="x264 threads")
    args = ap.parse_args()
    scenes = [plan_scene(dict(sc)) for sc in SCENES]
    log = plan_log(scenes)
    print("\n".join(log))
    (ROOT / "media").mkdir(exist_ok=True)
    if not args.no_coverage:
        write_coverage(scenes, [ROOT / "media/video_coverage.md", ROOT / "docs/VIDEO_COVERAGE.md"])
    if args.plan:
        for lang in ("en", "el"):
            for sc in scenes:
                Frame(sc, lang, sc.get("ch"))
        print(f"text overflow check: {len(OVERFLOW)} problem(s)")
        for t_ in OVERFLOW:
            print("  OVERFLOW:", t_)
        return
    if args.preview:
        pdir = Path(args.preview)
        pdir.mkdir(parents=True, exist_ok=True)
        for lang in (["en", "el"] if args.lang == "both" else [args.lang]):
            only = {int(x) for x in args.only.split(",")} if args.only else None
            for i, sc in enumerate(scenes):
                if only is not None and i not in only:
                    continue
                n = nframes(sc["secs"])
                want = {int(n * f) for f in ((0.3, 0.95) if sc["kind"] in ("diagram", "img", "video") else (0.5,))}
                for k, fr in enumerate(scene_frames(sc, lang)):
                    if k in want:
                        Image.fromarray(fr).save(pdir / f"{lang}_{i:02d}_{k:04d}.png")
        print(f"text overflow check: {len(OVERFLOW)} problem(s)")
        for t_ in OVERFLOW:
            print("  OVERFLOW:", t_)
        return
    langs = ["en", "el"] if args.lang == "both" else [args.lang]
    for lang in langs:
        render(lang, ROOT / (args.out_en if lang == "en" else args.out_el), scenes, log, threads=args.threads)
    (ROOT / "media/thesis_journey_full_scenes.txt").write_text("\n".join(log) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
