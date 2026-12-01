"""
Pure-Python helpers for the helmet app (no Streamlit / YOLO / OpenCV imports,
so they can be unit-tested anywhere).
"""

from collections import deque

HELMET = "helmet"
NO_HELMET = "no_helmet"


# ------------------------------------------------------------
# Class-name handling
# ------------------------------------------------------------

def resolve_class_ids(names):
    """
    names: {class_id: class_name} from the YOLO model.
    Returns (helmet_id, no_helmet_id) regardless of class order or spelling
    ("with_helmet", "With Helmet", "without_helmet", "no_helmet", ...).
    """
    helmet_id = no_helmet_id = None
    for class_id, name in names.items():
        low = str(name).lower().replace("_", " ").replace("-", " ")
        if "without" in low or low.startswith("no ") or "no helmet" in low:
            no_helmet_id = int(class_id)
        elif "helmet" in low:
            helmet_id = int(class_id)
    if helmet_id is None or no_helmet_id is None:
        raise ValueError(f"Could not identify helmet / no-helmet classes in {names}")
    return helmet_id, no_helmet_id


# ------------------------------------------------------------
# Temporal voting
# ------------------------------------------------------------

def observation_score(is_no_helmet: bool, confidence: float) -> float:
    """
    Convert one detection into P(no helmet) in [0, 1].
    A detection of class X with confidence c is a vote of strength c:
      no-helmet, c=0.9 -> 0.95     helmet, c=0.9 -> 0.05
      no-helmet, c=0.4 -> 0.70     helmet, c=0.4 -> 0.30
    """
    c = min(max(float(confidence), 0.0), 1.0)
    return 0.5 + 0.5 * c if is_no_helmet else 0.5 - 0.5 * c


class TrackVoter:
    """
    Per-track decision with hysteresis.

    - Needs `min_obs` observations before deciding anything.
    - Mean P(no helmet) >= enter_no  -> NO_HELMET
    - Mean P(no helmet) <= enter_yes -> HELMET
    - In between, the previous decision is kept (no flicker).
    - A violation is only "confirmed" after `confirm_frames` consecutive
      NO_HELMET decisions, so one noisy burst cannot raise an alert.
    """

    def __init__(self, window=15, min_obs=5, enter_no=0.65,
                 enter_yes=0.35, confirm_frames=4):
        self.window = window
        self.min_obs = min_obs
        self.enter_no = enter_no
        self.enter_yes = enter_yes
        self.confirm_frames = confirm_frames
        self._scores = {}
        self._status = {}
        self._streak = {}

    def update(self, track_id, p_no_helmet):
        scores = self._scores.setdefault(track_id, deque(maxlen=self.window))
        scores.append(float(p_no_helmet))

        if len(scores) >= self.min_obs:
            mean = sum(scores) / len(scores)
            if mean >= self.enter_no:
                self._status[track_id] = NO_HELMET
            elif mean <= self.enter_yes:
                self._status[track_id] = HELMET

        if self._status.get(track_id) == NO_HELMET:
            self._streak[track_id] = self._streak.get(track_id, 0) + 1
        else:
            self._streak[track_id] = 0
        return self._status.get(track_id)

    def status(self, track_id):
        return self._status.get(track_id)

    def is_confirmed_violation(self, track_id):
        return (self._status.get(track_id) == NO_HELMET
                and self._streak.get(track_id, 0) >= self.confirm_frames)

    def counts(self):
        helmet = sum(s == HELMET for s in self._status.values())
        no_helmet = sum(s == NO_HELMET for s in self._status.values())
        return helmet, no_helmet


# ------------------------------------------------------------
# Geometry
# ------------------------------------------------------------

def ceil32(n: int) -> int:
    return int(-(-int(n) // 32) * 32)


def clamp_box(box, width, height):
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    return (max(0, min(x1, width - 1)), max(0, min(y1, height - 1)),
            max(0, min(x2, width - 1)), max(0, min(y2, height - 1)))


def match_bike(head_box, bike_boxes, up=1.2, side=0.25, down=0.5):
    """
    Return the index of the motorcycle this head belongs to, or None.
    The rider's head sits above the COCO 'motorcycle' box, so the accepted
    zone extends `up` bike-heights above the box and `side` bike-widths to
    each side. Among several candidates the horizontally closest one wins.
    """
    hx = (head_box[0] + head_box[2]) / 2.0
    hy = (head_box[1] + head_box[3]) / 2.0
    best, best_dist = None, None
    for i, (bx1, by1, bx2, by2) in enumerate(bike_boxes):
        bw, bh = bx2 - bx1, by2 - by1
        if bw <= 0 or bh <= 0:
            continue
        if (bx1 - side * bw <= hx <= bx2 + side * bw
                and by1 - up * bh <= hy <= by1 + down * bh):
            dist = abs(hx - (bx1 + bx2) / 2.0)
            if best_dist is None or dist < best_dist:
                best, best_dist = i, dist
    return best


def evidence_box(head_box, bike_box, width, height):
    """Region saved as evidence: rider + bike if known, else a widened head box."""
    hx1, hy1, hx2, hy2 = head_box
    hw, hh = hx2 - hx1, hy2 - hy1
    if bike_box is not None:
        x1 = min(hx1, bike_box[0]); y1 = min(hy1, bike_box[1])
        x2 = max(hx2, bike_box[2]); y2 = max(hy2, bike_box[3])
        pad_x, pad_y = 0.08 * (x2 - x1), 0.08 * (y2 - y1)
        x1, y1, x2, y2 = x1 - pad_x, y1 - pad_y, x2 + pad_x, y2 + pad_y
    else:
        x1, y1 = hx1 - 1.5 * hw, hy1 - 0.5 * hh
        x2, y2 = hx2 + 1.5 * hw, hy2 + 4.0 * hh
    return clamp_box((x1, y1, x2, y2), width, height)
