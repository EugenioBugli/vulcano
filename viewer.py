"""Minimal MuJoCo viewer for the T2 robot.

    pixi run vulcano            # mirror the real robot (joints read over SSH)
    pixi run view               # no robot, placeholder pose
    python viewer.py --parallel # parallel (waist/ankle linkage) model

The robot floats in an empty space: no floor, fixed base, no gravity.
The camera always looks at the robot's centre and can only be rotated:

    left-drag      rotate
    double-click   reset view
    Esc / Q        quit

On the right, floating over the background, the motor channels from
channels.yaml; click a channel to unfold its joints with their motor ID.
Above them, pinned to the top, the robot status, read from the robot when
mirroring it (placeholders otherwise). KILL MOTION / BOOT MOTION stops or
starts the motion container of the robot; killing asks for a second click,
because the robot cannot stand without it. FLOOR CHECK, with the robot standing,
tells from its feet whether the zeros of the legs are right (floor_check.py).
JOINT DIAGNOSTIC does nothing yet.
Hovering a channel or a joint highlights its links on the robot.

Click a link on the robot (or a joint in the list) to select its joint:
it stays highlighted and the list opens on it. Click on empty space to
deselect.
"""

import argparse
import ctypes
import ctypes.util
import os
import shutil
import signal
import sys
from pathlib import Path

import glfw
import mujoco
import numpy as np
import yaml
from OpenGL import GL
from PIL import Image, ImageDraw, ImageFont

from camera_view import CameraView
from export_logs import LogExport
from floor_check import JOINTS as FLOOR_JOINTS, FloorCheck
from robot_link import RobotLink, error_text

ROOT = Path(__file__).resolve().parent
ROBOT_DIR = ROOT / "robot"
CHANNELS_FILE = ROOT / "channels.yaml"
ICON_FILE = ROOT / "assets" / "icon.png"
MODELS = {False: "T2_31dof.xml", True: "T2_31dof_parallel.xml"}

AZIMUTH0, ELEVATION0 = 135.0, -12.0

# Two robots share the view: the live one (will mirror the connected robot,
# all interaction is on it) and, overlaid, a reference with every joint at
# zero, drawn very transparent.
GHOST_ALPHA = 0.06
GHOST_RGB = (0.50, 0.76, 1.00)      # uniform light-blue tint of the reference
# Pose of the live robot when not connected to the real one (rad, by joint name; joints
# without a direct actuator, e.g. the parallel ankles/waist, stay at zero).
LIVE_PLACEHOLDER_POSE = {
    "aa_head_yaw_joint": 0.35, "head_pitch_joint": 0.2,
    "left_shoulder_pitch_joint": -0.5, "left_shoulder_roll_joint": -1.1, "left_elbow_pitch_joint": -0.9,
    "right_shoulder_pitch_joint": 0.3, "right_shoulder_roll_joint": 1.0, "right_elbow_pitch_joint": -0.6,
    "waist_yaw_joint": 0.25,
    "left_hip_pitch_joint": -0.4, "left_knee_pitch_joint": 0.8,
    "right_hip_pitch_joint": -0.15, "right_knee_pitch_joint": 0.3,
}
ROT_SPEED = 0.3      # degrees per pixel
CAM_RATE = 22.0      # camera follow speed (1/s): higher = snappier
INERTIA_DECAY = 3.5  # how fast a flicked rotation slows down (1/s)
UI_RATE = 14.0       # speed of every UI transition (1/s)

# The list floats directly over the background: no panel, no lines, no boxes.
# Sizes are logical pixels (scaled for HiDPI); text is rendered with Pillow
# into a texture that the GPU blends over the 3D view.
PANEL_W, TOP_PAD = 400, 64
CH_ROW_H, J_ROW_H, GROUP_GAP = 44, 30, 12
PAD, NAME_X, JOINT_X = 36, 30, 58
CH_FONT, J_FONT = 18, 15
# Everything in the column hangs off two edges: x = PAD (left) and RIGHT_X (right).
RIGHT_X = PANEL_W - 48
# Robot status header pinned above the list: placeholders for what is unknown.
INFO_PLACEHOLDER = "—"
class Button(str):
    """A header cell that is a button (a pill around its label) instead of a field."""


# Header: one row per tuple; a row's cells share the column width equally (three
# across for the fields, two for the buttons, None leaves a cell empty). A cell is
# a field (label over value) or a Button. Grouped by topic: link & power, state,
# system, then actions.
INFO_ROWS = (("Connection", "Wi-Fi", "Battery"),
             ("Mode", "Motion", "Errors"),
             ("Firmware", "Uptime", "Resolution"),
             (Button("MOTION"), Button("EXPORT LOG")),
             (Button("HEAD CAMERA"), Button("WAIST CAMERA")),
             (Button("MIC CHECK"), Button("AUDIO CHECK")),
             (Button("FLOOR CHECK"),))
INFO_FIELDS = {"Firmware": INFO_PLACEHOLDER, "Motion": INFO_PLACEHOLDER, "Connection": INFO_PLACEHOLDER, "Battery": "# %",
               "Mode": INFO_PLACEHOLDER, "Errors": "#",
               "Wi-Fi": INFO_PLACEHOLDER, "Uptime": INFO_PLACEHOLDER,
               "Resolution": "# X #"}
CELL_H, BTN_ROW_H, HEAD_GAP = 54, 40, 18       # height of a row of fields / of buttons
LABEL_Y, VALUE_Y = 0.30, 0.68           # label / value lines inside a row (fraction of CELL_H)
ROW_H = [BTN_ROW_H if all(isinstance(c, Button) for c in cells) else CELL_H for cells in INFO_ROWS]
ROW_TOP = [TOP_PAD + sum(ROW_H[:n]) for n in range(len(ROW_H) + 1)]     # the last one is where the header ends
SECTION_H = 40     # pinned band between header and list, holding the title button
# Buttons heading the joint list, on the header's column axes. A button is a
# thin pill around its label; ZERO GHOST shows/hides the zero-pose reference.
TITLE_BUTTONS = ("JOINT DIAGNOSTIC", "ZERO GHOST")   # on the two column axes, like the others
# With the ghost on, joints are coloured by how far they read from zero, on the robot and in
# the list: green, yellow, red, with the limits of t2_joint_cal. It is the zero stored in the
# motor: the real error only shows with the joint held at its mechanical zero.
ZERO_LIMITS = (0.01, 0.05)                        # rad: green up to the first, yellow up to the second
ZERO_RGBA = np.array([[0.24, 0.74, 0.38, 1.0], [0.88, 0.74, 0.24, 1.0], [0.80, 0.30, 0.27, 1.0]])
ZERO_LIT_RGBA = np.array([[0.50, 0.95, 0.60, 1.0], [1.00, 0.90, 0.50, 1.0], [1.00, 0.52, 0.48, 1.0]])   # lit
ZERO_RGB = ((112, 226, 142), (240, 212, 96), (238, 96, 86))       # the angle in the list
GHOST_FADE_RATE = 10.0                            # show/hide fade of the reference (1/s)
BTN_H, BTN_PAD_X = 24, 14
KILL_CONFIRM = (0.5, 4.0)    # the second click on KILL MOTION counts between these (s after the first)
BAD_RGB = (238, 96, 86)      # a button when the robot does not see its device, or it does not work
LABEL_FONT, VALUE_FONT, INFO_FONT = 11, 17, 14
LABEL_GREY, VALUE_GREY = 112, 205
# Per-motor readings on each joint row, right-aligned at these x (from the panel's
# left edge). Values are numbers (°C, rad) or None while unknown.
MOTOR_FIELDS = {"temp": RIGHT_X - 82, "angle": RIGHT_X}
# State of the selected motor, under its row: like the header, label over value. Lost
# reads are counted since the robot is connected; recent ones also mark joint and channel.
DETAIL_MOTION = (("Lost reads", "Last minute"),)
DETAIL_CAN = (("Velocity", "MOS temp", "Error"),) + DETAIL_MOTION      # the first row is only known over CAN
LOST_RGB = (244, 170, 72)
ERROR_SHORT = {"none": "NONE", "over temperature": "OVER TEMP", "under voltage": "UNDER VOLT",
               "encoder error": "ENCODER", "brake voltage too high": "BRAKE VOLT", "drive error": "DRIVE"}
ANGLE_RGB = (205, 208, 212)
# Temperature colour: green up to TEMP_OK, yellow at TEMP_WARM, red from TEMP_HOT (°C).
TEMP_OK, TEMP_WARM, TEMP_HOT = 40.0, 60.0, 80.0
TEMP_RGB = ((112, 206, 132), (236, 204, 96), (238, 96, 86))
UNKNOWN_RGB = (150, 150, 150)
# Grey levels of the text (0-255), slightly cool-tinted when composited.
DIM, BASE, BRIGHT = 92, 150, 238
TINT = np.array([247, 250, 255], np.float32) / 255.0
HIGHLIGHT_RGBA = np.array([0.42, 0.66, 1.00, 1.0])
BG_RGB = [21 / 255, 23 / 255, 29 / 255]     # flat background colour

FONT_FILES = (                       # first one found wins
    "/System/Library/Fonts/SFNS.ttf",                                   # macOS
    "/usr/share/fonts/truetype/inter/Inter-Regular.ttf",                # Linux
    "/usr/share/fonts/opentype/inter/Inter-Regular.otf",
    "/usr/share/fonts/truetype/ubuntu/Ubuntu-R.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
)


def rect(x, y, w, h) -> mujoco.MjrRect:
    return mujoco.MjrRect(int(round(x)), int(round(y)), max(int(round(w)), 1), max(int(round(h)), 1))


def approach(cur, target, dt, rate=UI_RATE):
    """Frame-rate independent exponential smoothing."""
    return target + (cur - target) * np.exp(-rate * dt)


def temp_rgb(t):
    """Green -> yellow -> red with temperature; grey when unknown."""
    if t is None:
        return UNKNOWN_RGB
    g, y, r = (np.array(c, float) for c in TEMP_RGB)
    if t <= TEMP_WARM:
        c = g + (y - g) * np.clip((t - TEMP_OK) / (TEMP_WARM - TEMP_OK), 0.0, 1.0)
    else:
        c = y + (r - y) * np.clip((t - TEMP_WARM) / (TEMP_HOT - TEMP_WARM), 0.0, 1.0)
    return tuple(c)


def motor_text(field, value):
    unit = "°C" if field == "temp" else "rad"
    if value is None:
        return f"# {unit}"
    return f"{value:.0f} {unit}" if field == "temp" else f"{round(value, 3) + 0.0:.3f} {unit}"


def robot_info(link: RobotLink) -> dict:
    """Header texts for the last state read from the robot; placeholders where unknown."""
    state = {k: v for k, v in link.state.items() if v is not None}
    info = dict(INFO_FIELDS, Connection=link.status)
    if "battery" in state:
        info["Battery"] = f"{state['battery']:.0f} %"
    if "wifi" in state:
        name = state["wifi"] or "OFF"
        info["Wi-Fi"] = name if len(name) <= 11 else name[:10] + "…"
    if "mode" in state:
        info["Mode"] = state["mode"]
    if "motion" in state:
        info["Motion"] = "ON" if state["motion"] else "OFF"
    if "errors" in state:
        info["Errors"] = len(state["errors"])
    if "version" in state:       # "1.7.0.0-release-01216-2026-08-14": the full one does not fit
        info["Firmware"] = state["version"].split("-")[0]
    if "uptime" in state:
        h, m = divmod(state["uptime"] // 60, 60)
        info["Uptime"] = f"{h // 24}d {h % 24}h" if h >= 24 else f"{h}h {m:02d}m"
    return info


def pretty(name: str) -> str:
    """left_arm -> Left Arm"""
    return name.replace("_", " ").title()


def pretty_joint(name: str) -> str:
    """left_wrist_roll_joint -> Wrist Roll (the side is already in the channel name)."""
    name = name.removesuffix("_joint")
    for prefix in ("left_", "right_", "aa_"):
        name = name.removeprefix(prefix)
    return pretty(name)


def load_font(size: int) -> ImageFont.FreeTypeFont:
    for path in FONT_FILES:
        if os.path.exists(path):
            try:
                font = ImageFont.truetype(path, size)
                try:
                    font.set_variation_by_name("Regular")
                except (OSError, ValueError):
                    pass
                return font
            except OSError:
                continue
    return ImageFont.load_default(size=size)


def motor_details(link: RobotLink) -> dict:
    """Joint name -> texts of DETAIL_CAN / DETAIL_MOTION; empty while nothing is received."""
    if not link.status.startswith("LIVE"):
        return {}
    can, details = link.state.get("can") or {} if link.status == "LIVE CAN" else {}, {}
    for joint in link.joints.values():
        total, recent = link.lost_reads.get(joint, (0, 0))
        details[joint] = {"Lost reads": total, "Last minute": recent}
        if can:
            motor = can.get(joint)                   # None: it does not answer
            error = error_text(motor and motor["error"])
            details[joint] |= {
                # + 0.0: never "-0.0"
                "Velocity": f"{round(motor['velocity'], 1) + 0.0:.1f} rad/s" if motor else INFO_PLACEHOLDER,
                "MOS temp": f"{motor['mos']} °C" if motor else INFO_PLACEHOLDER,
                "Error": ERROR_SHORT.get(error, error.upper())}
    return details


class ChannelPanel:
    """Channel/joint list floating on the right; everything is animated."""

    def __init__(self, model: mujoco.MjModel, channels: dict):
        self.model = model
        self.channels = []
        for num in sorted(channels):
            ch = channels[num]
            motors = sorted(ch["motors"], key=lambda mo: mo["id"])
            self.channels.append({"num": num, "name": pretty(ch["name"]), "motors": motors,
                                  "joints": [pretty_joint(mo["joint"]) for mo in motors]})
        # joint name -> (channel index, row index)
        self.index = {mo["joint"]: (i, k) for i, ch in enumerate(self.channels)
                      for k, mo in enumerate(ch["motors"])}
        n = len(self.channels)
        self.expanded: set[int] = set()
        self.auto_open: set[int] = set()   # channels opened by a selection, not by hand
        self.open = np.zeros(n)        # animated expansion of each channel, 0..1
        self.glow = {}                 # row key -> animated hover, 0..1
        self.scroll = self.scroll_t = 0.0
        self.hover = None              # ("channel", i) | ("joint", (i, k)) | ("panel",)
        self.robot_hover = None        # joint under the cursor on the robot
        self.selected = None           # selected joint name
        self._reveal = None            # (i, k) to scroll into view
        self.floor_band = {}           # foot joint -> the same, during the floor check: it wins
        self.zero_band = {}            # joint name -> 0 green, 1 yellow, 2 red, while the ghost is shown
        self.hl = {}                   # geom id -> [t, original matid, original rgba, highlight rgba]
        self.info = dict(INFO_FIELDS)  # robot status, label -> text
        self.button_text = {}           # button label -> text shown instead of it
        self.button_on = set()          # labels of the buttons that stay lit
        self.button_bad = set()         # labels of the buttons in red
        self.button_good = set()        # labels of the buttons in green
        self.button_warn = set()        # labels of the buttons in yellow
        # button label -> action (placeholders until they do something)
        self.on_button = {b: (lambda b=b: print(f"{b.lower()}: not implemented yet", flush=True))
                          for b in TITLE_BUTTONS + tuple(c for r in INFO_ROWS for c in r if isinstance(c, Button))}
        self.ghost_visible = False      # zero-pose reference shown (toggled by ZERO GHOST)
        self.on_button["ZERO GHOST"] = self._toggle_ghost
        # joint name -> {"temp": ..., "angle": ...}, shown next to the joint name
        self.motor_info = {j: {f: None for f in MOTOR_FIELDS} for j in self.index}
        self.motor_detail = {}         # joint name -> texts of `detail_rows`, while connected
        self.detail_rows = DETAIL_MOTION
        self.lost_recent = {}          # joint name -> reads lost in the last minute, if any
        self.detail_open = {}          # joint name -> animated opening of its details, 0..1
        self._fonts, self._sprites = {}, {}
        self._key, self._layer = None, None
        self._tex, self._dirty = None, True

    # -- layout -------------------------------------------------------------
    @staticmethod
    def width(s):
        return round(PANEL_W * s)

    def _rows(self, s, final=False):
        """(kind, payload, top, height, alpha) for every row, top-down from 0.

        final=True lays out the state the animation is heading to."""
        rows, y = [], 0.0
        for i, ch in enumerate(self.channels):
            rows.append(("channel", i, y, CH_ROW_H * s, 1.0))
            y += CH_ROW_H * s
            p = float(i in self.expanded) if final else self.open[i]
            if p > 1e-3:
                n = len(ch["motors"])
                for k in range(n):
                    h = J_ROW_H * s * p
                    # Staggered fade: the first joints appear first.
                    a = float(np.clip((p - 0.35 * k / n) / 0.65, 0.0, 1.0)) ** 2
                    rows.append(("joint", (i, k), y, h, a))
                    y += h
                    joint = ch["motors"][k]["joint"]
                    d = float(self._detailed(joint)) if final else self.detail_open.get(joint, 0.0)
                    if d > 0:
                        h = len(self.detail_rows) * CELL_H * s * d * p
                        rows.append(("detail", (i, k), y, h, a * d ** 2))
                        y += h
                y += GROUP_GAP * s * p
        return rows, y

    def _detailed(self, joint) -> bool:
        return joint == self.selected and joint in self.motor_detail

    def list_top(self, s):
        """Top edge (top-down px) of the scrolling list, under the header and its title."""
        return (ROW_TOP[-1] + HEAD_GAP + SECTION_H) * s

    def _max_scroll(self, H, s):
        view = H - self.list_top(s)
        return max(0.0, self._rows(s, final=True)[1] + 24 * s - view)

    # -- input (framebuffer coords, origin bottom-left) -----------------------
    def hit(self, fx, fy, W, H, s):
        if fx < W - self.width(s):
            return None
        if H - fy < self.list_top(s):               # header: only the buttons react
            y, x = H - fy, fx - (W - self.width(s))
            for label, (l, t, r, b) in self._button_boxes(s).items():
                if l <= x < r and t <= y < b:
                    return ("button", label)
            return ("panel",)
        y = (H - fy) - self.list_top(s) + self.scroll   # top-down, in list space
        for kind, payload, top, h, a in self._rows(s)[0]:
            if top <= y < top + h and a > 0.5:
                return (kind, payload)
        return ("panel",)

    def inside(self, fx, fy, W, H, s) -> bool:
        return self.hit(fx, fy, W, H, s) is not None

    def clickable(self) -> bool:
        return bool(self.hover) and self.hover[0] in ("channel", "joint", "button")

    def click(self, target):
        if target and target[0] == "button":
            self.on_button[target[1]]()
        elif target and target[0] == "channel":
            self.expanded ^= {target[1]}
            self.auto_open.discard(target[1])      # now it is the user's choice
        elif target and target[0] == "joint":
            i, k = target[1]
            joint = self.channels[i]["motors"][k]["joint"]
            self.select(None if joint == self.selected else joint, reveal=False)

    def select(self, joint, reveal=True):
        """Select a joint (None deselects); open its channel and scroll to it."""
        if joint not in self.index:
            joint = None
        if joint == self.selected:
            return
        self.selected = joint
        # Close the channels a previous selection opened, unless the new joint is in them.
        keep = {self.index[joint][0]} if joint else set()
        self.expanded -= self.auto_open - keep
        self.auto_open &= keep
        if joint is None:
            print("deselected", flush=True)
            return
        i, k = self.index[joint]
        ch, mo = self.channels[i], self.channels[i]["motors"][k]
        print(f"selected {joint}: channel {ch['num']} ({ch['name']}), "
              f"id {mo['id']}, index {mo.get('index')}", flush=True)
        if reveal:
            if i not in self.expanded:
                self.auto_open.add(i)
            self.expanded.add(i)
        self._reveal = (i, k)

    def _scroll_to(self, i, k, H, s):
        for kind, payload, top, h, _ in self._rows(s, final=True)[0]:
            if kind == "joint" and payload == (i, k):
                view, margin = H - self.list_top(s), 2 * CH_ROW_H * s
                if self._detailed(self.channels[i]["motors"][k]["joint"]):
                    h += len(self.detail_rows) * CELL_H * s
                if top - margin < self.scroll_t:
                    self.scroll_t = top - margin
                elif top + h + margin > self.scroll_t + view:
                    self.scroll_t = top + h + margin - view
                self.scroll_t = float(np.clip(self.scroll_t, 0.0, self._max_scroll(H, s)))
                return

    def on_scroll(self, dy, H, s):
        self.scroll_t = float(np.clip(self.scroll_t - dy * 48 * s, 0.0, self._max_scroll(H, s)))

    # -- animation ----------------------------------------------------------
    def update(self, cursor_fb, W, H, s, dt):
        self.hover = self.hit(*cursor_fb, W, H, s) if cursor_fb else None
        for i in range(len(self.channels)):
            self.open[i] = approach(self.open[i], float(i in self.expanded), dt)
            if abs(self.open[i] - (i in self.expanded)) < 1e-3:
                self.open[i] = float(i in self.expanded)
        for joint in set(self.detail_open) | {self.selected} - {None}:
            to = float(self._detailed(joint))
            self.detail_open[joint] = t = approach(self.detail_open.get(joint, 0.0), to, dt)
            if abs(t - to) < 1e-3:
                self.detail_open[joint] = to
            if self.detail_open[joint] == 0.0:
                del self.detail_open[joint]
        if self._reveal is not None:
            self._scroll_to(*self._reveal, H, s)
            self._reveal = None
        self.scroll_t = min(self.scroll_t, self._max_scroll(H, s))
        self.scroll = approach(self.scroll, self.scroll_t, dt, 18.0)
        if abs(self.scroll - self.scroll_t) < 0.3:
            self.scroll = self.scroll_t
        lit = {self.hover[:2]} if self.clickable() else set()
        lit |= {("joint", self.index[j]) for j in (self.robot_hover, self.selected) if j}
        lit |= {("zero", self.index[j]) for j, band in self.zero_band.items() if band == 0}
        lit |= {("button", b) for b in self.button_on}
        for key in set(self.glow) | lit:
            t = approach(self.glow.get(key, 0.0), float(key in lit), dt, 18.0)
            if t < 0.01 and key not in lit:
                self.glow.pop(key, None)
            else:
                self.glow[key] = t
        self._update_highlight(dt)

    def _lit_joints(self):
        """Joints whose links are highlighted: hovered (list or robot) and selected."""
        joints = [j for j in (self.robot_hover, self.selected) if j]
        if not self.clickable() or self.hover[0] == "button":
            return joints
        kind, payload = self.hover
        if kind == "channel":
            return joints + [mo["joint"] for mo in self.channels[payload]["motors"]]
        i, k = payload
        return joints + [self.channels[i]["motors"][k]["joint"]]

    def _update_highlight(self, dt):
        """Fade the links of the lit joints to the accent colour, or to that of their check, and back."""
        m, target = self.model, {}                    # geom id -> colour
        lit = set(self._lit_joints())
        bands = self.zero_band | self.floor_band
        for name in lit | set(bands):
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid >= 0:
                band = bands.get(name)
                rgba = HIGHLIGHT_RGBA if band is None else (ZERO_LIT_RGBA if name in lit else ZERO_RGBA)[band]
                body = m.jnt_bodyid[jid]
                target.update((int(g), rgba) for g in np.flatnonzero((m.geom_bodyid == body) & (m.geom_group == 1)))
        for g in set(target) - set(self.hl):
            mat = m.geom_matid[g]
            rgba = m.mat_rgba[mat].copy() if mat >= 0 else m.geom_rgba[g].copy()
            self.hl[g] = [0.0, mat, rgba, target[g]]
        for g in list(self.hl):
            entry = self.hl[g]
            entry[0] = approach(entry[0], float(g in target), dt)
            entry[3] = approach(entry[3], target.get(g, entry[3]), dt)
            t, mat, rgba, colour = entry
            if t < 0.01 and g not in target:
                m.geom_matid[g] = mat
                m.geom_rgba[g] = rgba
                del self.hl[g]
                continue
            m.geom_matid[g] = -1
            m.geom_rgba[g] = rgba + (colour - rgba) * t

    # -- drawing ------------------------------------------------------------
    def _font(self, size):
        size = int(round(size))
        if size not in self._fonts:
            self._fonts[size] = load_font(size)
        return self._fonts[size]

    def _sprite(self, text, size):
        """Alpha mask of a string, anchored left-middle; cached."""
        key = (text, int(round(size)))
        if key not in self._sprites:
            font = self._font(size)
            l, t, r, b = font.getbbox(text, anchor="lm")
            img = Image.new("L", (r - l + 2, b - t + 2), 0)
            ImageDraw.Draw(img).text((1 - l, 1 - t), text, font=font, fill=255, anchor="lm")
            self._sprites[key] = (np.asarray(img, np.float32) / 255.0, l - 1, t - 1)
        return self._sprites[key]

    def _check(self, s):
        """Check mark, drawn because not every font has one; cached like the strings."""
        key = ("__check__", s)
        if key not in self._sprites:
            n, k = max(int(round(11 * s)), 8), 4                  # size, oversampling
            img = Image.new("L", (n * k, n * k), 0)
            ImageDraw.Draw(img).line([(x * n * k, y * n * k) for x, y in ((0.10, 0.55), (0.38, 0.82), (0.90, 0.20))],
                                     fill=255, width=int(0.17 * n * k), joint="curve")
            self._sprites[key] = (np.asarray(img.resize((n, n), Image.LANCZOS), np.float32) / 255.0, 0, -n / 2)
        return self._sprites[key]

    def _items(self, W, H, s):
        """Every string to draw: (sprite, x, y, grey level, opacity)."""
        x0 = W - self.width(s)
        top0 = self.list_top(s) - self.scroll
        fade = 28 * s                    # rows dissolve near the top/bottom edges
        items = []
        for kind, payload, top, h, a in self._rows(s)[0]:
            cy = top0 + top + h / 2
            edge = min((cy - self.list_top(s) + 4 * s) / (22 * s), (H - cy) / fade)
            a *= float(np.clip(edge, 0.0, 1.0))
            if a <= 0.01:
                continue
            g = self.glow.get((kind, payload), 0.0)
            if kind == "channel":
                i = payload
                ch = self.channels[i]
                on = max(g, self.open[i])
                items.append((self._sprite(str(ch["num"]), CH_FONT * s), x0 + PAD * s, cy,
                              DIM + (BASE - DIM) * on, a))
                items.append((self._sprite(ch["name"], CH_FONT * s), x0 + (PAD + NAME_X) * s, cy,
                              BASE + (BRIGHT - BASE) * on, a))
                lost = sum(self.lost_recent.get(mo["joint"], 0) for mo in ch["motors"])
                if lost:
                    sp = self._sprite(f"{lost} lost/min", INFO_FONT * s)
                    items.append((sp, self._right(sp, x0 + RIGHT_X * s), cy, LOST_RGB, a))
            elif kind == "detail":
                joint = self.channels[payload[0]]["motors"][payload[1]]["joint"]
                texts = self.motor_detail.get(joint)
                for n, cells in enumerate(self.detail_rows if texts else ()):
                    items += self._cells(cells, texts, x0, top0 + top + n * h / len(self.detail_rows),
                                         h / len(self.detail_rows), INFO_FONT, a, s)
            else:
                i, k = payload
                mo = self.channels[i]["motors"][k]
                items.append((self._sprite(str(mo["id"]), J_FONT * s), x0 + (PAD + NAME_X) * s, cy,
                              DIM + (BASE - DIM) * g, a))
                name = self._sprite(self.channels[i]["joints"][k], J_FONT * s)
                grey = BASE - 18 + (BRIGHT - BASE + 18) * g
                items.append((name, x0 + (PAD + JOINT_X) * s, cy,
                              LOST_RGB if mo["joint"] in self.lost_recent else grey, a))
                zero = self.glow.get(("zero", payload), 0.0)
                if zero > 0.01:
                    x = x0 + (PAD + JOINT_X + 8) * s + name[1] + name[0].shape[1]
                    items.append((self._check(s), x, cy, ZERO_RGB[0], a * zero))
                for field, right in MOTOR_FIELDS.items():
                    value = self.motor_info[mo["joint"]][field]
                    sp = self._sprite(motor_text(field, value), INFO_FONT * s)
                    x = self._right(sp, x0 + right * s)
                    band = self.zero_band.get(mo["joint"])
                    rgb = temp_rgb(value) if field == "temp" else ANGLE_RGB if band is None else ZERO_RGB[band]
                    lum = 0.78 + 0.22 * g                                # brighter on hover
                    items.append((sp, x, cy, tuple(c * lum for c in rgb), a))
        items += self._button_items(x0, s)
        return items + self._info_items(x0, H, s)

    # -- title buttons --------------------------------------------------------
    def _title_y(self, s):
        return self.list_top(s) - (SECTION_H - 12) * s

    def _toggle_ghost(self):
        self.ghost_visible = not self.ghost_visible

    def _button_boxes(self, s):
        """label -> (left, top, right, bottom) in panel px, top-down."""
        share = (RIGHT_X - PAD) / len(TITLE_BUTTONS)
        centres = [(key, (PAD + share * (n + 0.5)) * s, self._title_y(s))
                   for n, key in enumerate(TITLE_BUTTONS)]
        for row, cells in enumerate(INFO_ROWS):
            share = (RIGHT_X - PAD) / len(cells)
            for col, cell in enumerate(cells):
                if isinstance(cell, Button):
                    centres.append((cell, (PAD + share * (col + 0.5)) * s,
                                    (ROW_TOP[row] + ROW_H[row] / 2) * s))
        boxes = {}
        for label, cx, cy in centres:
            w = self._sprite(self.button_text.get(label, label), LABEL_FONT * s)[0].shape[1] + 2 * BTN_PAD_X * s
            h = BTN_H * s
            boxes[label] = (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
        return boxes

    def _button_items(self, x0, s):
        items = []
        for label, (l, t, r, b) in self._button_boxes(s).items():
            g = self.glow.get(("button", label), 0.0)
            w, h = int(round(r - l)), int(round(b - t))
            key = ("__pill__", w, h, s)
            if key not in self._sprites:
                img = Image.new("L", (w, h), 0)
                ImageDraw.Draw(img).rounded_rectangle((0, 0, w - 1, h - 1), radius=h // 2, outline=255,
                                                      width=max(1, int(round(s))))
                self._sprites[key] = (np.asarray(img, np.float32) / 255.0, 0, -h / 2)
            text = self._sprite(self.button_text.get(label, label), LABEL_FONT * s)
            cy = (t + b) / 2
            colour = LABEL_GREY + (BRIGHT - LABEL_GREY) * g
            rgb = BAD_RGB if label in self.button_bad else ZERO_RGB[1] if label in self.button_warn else \
                ZERO_RGB[0] if label in self.button_good else None
            if rgb:
                colour = tuple(c * (0.8 + 0.2 * g) for c in rgb)
            items.append((self._sprites[key], x0 + l, cy, colour, 0.6 + 0.4 * g))
            items.append((text, self._centre(text, x0 + (l + r) / 2), cy, colour, 1.0))
        return items

    @staticmethod
    def _right(sprite, right):
        """x that puts a sprite's right edge at `right`."""
        mask, dx, _ = sprite
        return right - dx - mask.shape[1]

    @staticmethod
    def _centre(sprite, cx):
        """x that centres a sprite on `cx`."""
        mask, dx, _ = sprite
        return cx - dx - mask.shape[1] / 2

    def _info_items(self, x0, H, s):
        """Status header: rows of label-over-value cells (see INFO_ROWS)."""
        items = []
        for row, cells in enumerate(INFO_ROWS):
            items += self._cells(cells, self.info, x0, ROW_TOP[row] * s, ROW_H[row] * s, VALUE_FONT, 1.0, s)
        return items

    def _cells(self, cells, texts, x0, top, h, font, alpha, s):
        """One row of label-over-value cells sharing the column width equally."""
        items, share = [], (RIGHT_X - PAD) * s / len(cells)
        for col, label in enumerate(cells):
            if label is None or isinstance(label, Button):   # empty / drawn by _button_items
                continue
            cx = x0 + PAD * s + share * (col + 0.5)      # centre of this cell
            lab = self._sprite(label.upper(), LABEL_FONT * s)
            val = self._sprite(str(texts[label]), font * s)
            items += [(lab, self._centre(lab, cx), top + LABEL_Y * h, LABEL_GREY, alpha),
                      (val, self._centre(val, cx), top + VALUE_Y * h, VALUE_GREY, alpha)]
        return items

    def _compose(self, W, H, s):
        """Premultiplied RGBA text layer over its bounding box; cached while static."""
        items = [(sp, x, y, tuple(np.round(np.asarray(v, np.float32) * (1 if np.ndim(v) else TINT))), a)
                 for sp, x, y, v, a in self._items(W, H, s)]      # every colour -> RGB 0..255
        key = (W, H, s, tuple((id(sp), round(x), round(y), v, round(a * 64))
                              for sp, x, y, v, a in items))
        if key == self._key:
            return self._layer
        placed = []
        for (mask, dx, dy), x, y, v, a in items:
            px, py = int(round(x + dx)), int(round(y + dy))
            placed.append((mask, px, py, v, a))
        layer = None
        if placed:
            l = max(min(p[1] for p in placed), 0)
            t = max(min(p[2] for p in placed), 0)
            r = min(max(p[1] + p[0].shape[1] for p in placed), W)
            b = min(max(p[2] + p[0].shape[0] for p in placed), H)
            if r > l and b > t:
                A = np.zeros((b - t, r - l), np.float32)
                P = np.zeros((b - t, r - l, 3), np.float32)
                for mask, px, py, v, a in placed:
                    y0, x0 = max(py, t), max(px, l)
                    y1, x1 = min(py + mask.shape[0], b), min(px + mask.shape[1], r)
                    if y1 <= y0 or x1 <= x0:
                        continue
                    mk = mask[y0 - py:y1 - py, x0 - px:x1 - px] * a
                    sl = (slice(y0 - t, y1 - t), slice(x0 - l, x1 - l))
                    A[sl] = np.maximum(A[sl], mk)
                    P[sl] = np.maximum(P[sl], mk[..., None] * np.asarray(v, np.float32))
                rgba = np.empty((b - t, r - l, 4), np.uint8)    # premultiplied
                rgba[..., :3] = np.round(P)
                rgba[..., 3] = np.round(A * 255)
                layer = (l, H - b, np.ascontiguousarray(rgba[::-1]))  # bottom-up, like OpenGL
        self._key, self._layer = key, layer
        self._dirty = True
        return layer

    def draw(self, W, H, s):
        """Blend the text layer over the frame on the GPU (no read-back)."""
        layer = self._compose(W, H, s)
        if layer is None:
            return
        x, y, rgba = layer
        h, w = rgba.shape[:2]
        GL.glPushAttrib(GL.GL_ALL_ATTRIB_BITS)
        if self._tex is None:
            self._tex = GL.glGenTextures(1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self._tex)
        if self._dirty:
            GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_NEAREST)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_NEAREST)
            GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, w, h, 0, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, rgba)
            self._dirty = False
        GL.glViewport(0, 0, W, H)
        GL.glMatrixMode(GL.GL_PROJECTION); GL.glPushMatrix(); GL.glLoadIdentity()
        GL.glOrtho(0, W, 0, H, -1, 1)
        GL.glMatrixMode(GL.GL_MODELVIEW); GL.glPushMatrix(); GL.glLoadIdentity()
        for cap in (GL.GL_DEPTH_TEST, GL.GL_LIGHTING, GL.GL_CULL_FACE, GL.GL_SCISSOR_TEST):
            GL.glDisable(cap)
        GL.glEnable(GL.GL_TEXTURE_2D)
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFunc(GL.GL_ONE, GL.GL_ONE_MINUS_SRC_ALPHA)
        GL.glTexEnvi(GL.GL_TEXTURE_ENV, GL.GL_TEXTURE_ENV_MODE, GL.GL_REPLACE)
        GL.glColor4f(1, 1, 1, 1)
        GL.glBegin(GL.GL_QUADS)
        for u, v in ((0, 0), (1, 0), (1, 1), (0, 1)):
            GL.glTexCoord2f(u, v); GL.glVertex2f(x + u * w, y + v * h)
        GL.glEnd()
        GL.glMatrixMode(GL.GL_PROJECTION); GL.glPopMatrix()
        GL.glMatrixMode(GL.GL_MODELVIEW); GL.glPopMatrix()
        GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
        GL.glPopAttrib()

    def free(self):
        if self._tex is not None:
            GL.glDeleteTextures([self._tex])
            self._tex = None


def posed(model: mujoco.MjModel, pose: dict) -> mujoco.MjData:
    """Data holding `pose` (joint name -> target), settled (closes the linkages)."""
    data = mujoco.MjData(model)
    for a in range(model.nu):
        name = model.joint(model.actuator_trnid[a, 0]).name
        lo, hi = model.actuator_ctrlrange[a]
        data.ctrl[a] = np.clip(pose.get(name, 0.0), lo, hi)
    for _ in range(1000):
        mujoco.mj_step(model, data)
    return data


def build_model(path: Path) -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(str(path))
    spec.option.gravity = [0.0, 0.0, 0.0]

    # Fixed base: drop the free joint so the trunk stays where it is.
    for j in list(spec.joints):
        if j.type == mujoco.mjtJoint.mjJNT_FREE:
            spec.delete(j)

    # Empty world: remove floor, original lights, textures and the floor
    # material (robot materials are kept).
    for g in list(spec.worldbody.geoms):
        spec.delete(g)
    for l in list(spec.worldbody.lights):
        spec.delete(l)
    for m in list(spec.materials):
        if m.textures and any(m.textures):
            spec.delete(m)
    for t in list(spec.textures):
        spec.delete(t)

    # Flat background: a skybox of one colour.
    spec.add_texture(
        name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT,
        rgb1=BG_RGB, rgb2=BG_RGB, width=8, height=8,
    )

    # Three-point lighting.
    for pos, diffuse in (([2, -2, 3], 0.55), ([-2, 2, 2], 0.30), ([0, 3, 0.5], 0.20)):
        spec.worldbody.add_light(
            pos=pos, dir=-np.asarray(pos, float), type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
            diffuse=[diffuse] * 3, specular=[0.15] * 3, castshadow=False,
        )
    hl = spec.visual.headlight
    hl.ambient = [0.25, 0.25, 0.27]
    hl.diffuse = [0.35, 0.35, 0.35]
    hl.specular = [0.1, 0.1, 0.1]

    # Hold the default pose with stiff position servos (also closes the
    # parallel linkages).
    for act in spec.actuators:
        joint = spec.joint(act.target)
        act.set_to_position(kp=200.0, dampratio=1.0)
        act.ctrlrange = joint.range
        act.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE
        act.forcelimited = mujoco.mjtLimited.mjLIMITED_FALSE

    return spec.compile()


APP_NAME = "vulcano"


class _AppKit:
    """Minimal Objective-C bridge (ctypes only) for the few macOS calls GLFW lacks."""

    def __init__(self):
        self.objc = ctypes.cdll.LoadLibrary(ctypes.util.find_library("objc"))
        ctypes.cdll.LoadLibrary(ctypes.util.find_library("AppKit"))
        self.ls = ctypes.cdll.LoadLibrary("/System/Library/Frameworks/CoreServices.framework/CoreServices")
        o = self.objc
        o.objc_getClass.restype = o.sel_registerName.restype = ctypes.c_void_p
        o.objc_getClass.argtypes = o.sel_registerName.argtypes = [ctypes.c_char_p]
        self._send = ctypes.cast(o.objc_msgSend, ctypes.c_void_p).value

    def send(self, obj, sel, *args, types=(), res=ctypes.c_void_p):
        fn = ctypes.CFUNCTYPE(res, ctypes.c_void_p, ctypes.c_void_p, *types)(self._send)
        return fn(obj, self.objc.sel_registerName(sel), *args)

    def cls(self, name):
        return self.objc.objc_getClass(name)

    def string(self, text):
        return self.send(self.cls(b"NSString"), b"stringWithUTF8String:", text.encode(),
                         types=(ctypes.c_char_p,))


def relaunch_as(name: str) -> None:
    """On macOS the Dock labels a script by its interpreter's file name
    ("python3.12"), whatever the app sets at run time. So, once at startup,
    re-exec this script under a copy of the interpreter called `name`, kept
    next to it in the environment (made on first run, refreshed if the
    interpreter changes). Anywhere else, or if it fails, nothing happens."""
    if sys.platform != "darwin" or os.environ.get("VULCANO_RELAUNCHED"):
        return
    exe = Path(sys.executable).resolve()
    if exe.name == name:
        return
    target = exe.with_name(name)
    try:
        src = exe.stat()
        if not target.exists() or target.stat().st_size != src.st_size or target.stat().st_mtime < src.st_mtime:
            tmp = target.with_name(name + ".tmp")
            shutil.copy2(exe, tmp)
            os.replace(tmp, target)
        os.environ["VULCANO_RELAUNCHED"] = "1"
        os.execv(target, [str(target), str(Path(__file__).resolve()), *sys.argv[1:]])
    except OSError as exc:
        print(f"could not relaunch as {name}: {exc}", file=sys.stderr)


def set_app_name(name: str) -> None:
    """Name the app in the macOS menu bar (call before glfw.init)."""
    if sys.platform != "darwin":
        return
    try:
        k = _AppKit()
        info = k.send(k.send(k.cls(b"NSBundle"), b"mainBundle"), b"infoDictionary")
        if k.send(info, b"isKindOfClass:", k.cls(b"NSMutableDictionary"),
                  types=(ctypes.c_void_p,), res=ctypes.c_bool):
            k.send(info, b"setObject:forKey:", k.string(name), k.string("CFBundleName"),
                   types=(ctypes.c_void_p, ctypes.c_void_p))
    except Exception as exc:  # noqa: BLE001 - cosmetic only
        print(f"app name not set: {exc}", file=sys.stderr)


def set_app_identity(window, name: str, icon: Path) -> None:
    """Dock name and icon on macOS, window/taskbar icon elsewhere (call after
    the window exists). GLFW cannot do either on macOS, so there we ask AppKit
    and LaunchServices directly. Best effort: a failure keeps the defaults."""
    try:
        if sys.platform != "darwin":
            glfw.set_window_icon(window, 1, Image.open(icon).convert("RGBA"))
            return
        k = _AppKit()
        image = k.send(k.send(k.cls(b"NSImage"), b"alloc"), b"initWithContentsOfFile:",
                       k.string(str(icon)), types=(ctypes.c_void_p,))
        if image:
            app = k.send(k.cls(b"NSApplication"), b"sharedApplication")
            k.send(app, b"setApplicationIconImage:", image, types=(ctypes.c_void_p,))
        # Dock tooltip: the LaunchServices display name of this process
        # (private API, the same one Chromium uses to rename its helpers).
        ls = k.ls
        ls._LSGetCurrentApplicationASN.restype = ctypes.c_void_p
        ls._LSSetApplicationInformationItem.restype = ctypes.c_int32
        ls._LSSetApplicationInformationItem.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
                                                        ctypes.c_void_p, ctypes.c_void_p]
        key = ctypes.c_void_p.in_dll(ls, "_kLSDisplayNameKey").value
        asn = ls._LSGetCurrentApplicationASN()
        if asn and key:
            ls._LSSetApplicationInformationItem(-2, asn, key, k.string(name), None)  # -2: default session
    except Exception as exc:  # noqa: BLE001 - cosmetic only
        print(f"app name/icon not set: {exc}", file=sys.stderr)


class Viewer:
    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, title: str, channels: dict,
                 ghost: tuple | None = None, link: RobotLink | None = None):
        self.model, self.data = model, data
        self.link = link            # real robot to mirror, or None
        self.ghost = ghost          # (model, data) of the zero-pose reference, drawn only
        self.ghost_fade = 1.0       # animated visibility of the reference, 0..1

        set_app_name(APP_NAME)
        if not glfw.init():
            raise RuntimeError("GLFW init failed")
        glfw.window_hint(glfw.SAMPLES, 8)
        self.window = glfw.create_window(1300, 1000, title, None, None)
        if not self.window:
            raise RuntimeError("could not open window")
        set_app_identity(self.window, APP_NAME, ICON_FILE)
        glfw.make_context_current(self.window)
        glfw.swap_interval(1)
        self.hand = glfw.create_standard_cursor(glfw.HAND_CURSOR)
        self._cursor_is_hand = False

        self.scene = mujoco.MjvScene(model, maxgeom=2000)
        self.ctx = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_100)
        self.panel = ChannelPanel(model, channels)
        self.kill_armed = float("-inf")    # time of the first click on KILL MOTION
        self.panel.on_button["MOTION"] = self._on_motion
        self.log_export = LogExport()
        if self.link:
            self.panel.on_button["EXPORT LOG"] = self.log_export.start
            for name in ("head", "waist"):
                self.panel.on_button[f"{name.upper()} CAMERA"] = lambda n=name: self._toggle_camera(n)
            self.panel.on_button["MIC CHECK"] = lambda: self.link.show_mic(not self.link.mic)
            self.panel.on_button["AUDIO CHECK"] = self.link.check_speaker
            self.panel.on_button["FLOOR CHECK"] = lambda: self.floor.toggle()
        self.camera_view = CameraView(load_font)
        self.floor = FloorCheck(model, load_font)
        self.opt = mujoco.MjvOption()
        self.opt.sitegroup[:] = 0          # hide sites (imu, linkage anchors)
        self.opt.geomgroup[:] = 0
        self.opt.geomgroup[1] = 1          # visual meshes only
        self.pert = mujoco.MjvPerturb()
        self.pick_groups = self.opt.geomgroup.astype(np.uint8)   # pick what is drawn
        self.body_joint = self._body_joints()

        mujoco.mj_forward(model, data)
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        lo, hi = self._robot_bbox()
        self.cam.lookat[:] = 0.5 * (lo + hi)
        # Fit height or horizontal diagonal (whichever is larger, so it fits at
        # any azimuth) in ~85% of the view.
        ext = hi - lo
        size = max(ext[2], np.linalg.norm(ext[:2]))
        fovy = np.deg2rad(model.vis.global_.fovy)
        self.base_distance = 0.5 * size / np.tan(0.5 * fovy) / 0.85
        self.cam.distance = self.base_distance
        # The camera smoothly follows these targets; drag moves the targets.
        self.az_t, self.el_t = AZIMUTH0, ELEVATION0
        self.cam.azimuth, self.cam.elevation = AZIMUTH0, ELEVATION0
        self.vel = np.zeros(2)             # inertia after a flick (deg/s)
        self._drag_acc = np.zeros(2)       # rotation dragged since the last frame
        self._last_move = 0.0

        self.dragging = False
        self.last = (0.0, 0.0)
        self.press = (0.0, 0.0)
        glfw.set_mouse_button_callback(self.window, self._on_button)
        glfw.set_cursor_pos_callback(self.window, self._on_move)
        glfw.set_key_callback(self.window, self._on_key)
        glfw.set_scroll_callback(self.window, self._on_scroll)

    def _robot_bbox(self) -> tuple[np.ndarray, np.ndarray]:
        # Bounding box of the visual geoms (centres padded by their bounding
        # radius), of the live robot and of the reference overlaid on it.
        boxes = []
        for m, d in [(self.model, self.data)] + ([self.ghost] if self.ghost else []):
            vis = m.geom_group == 1
            pts, r = d.geom_xpos[vis], m.geom_rbound[vis][:, None]
            boxes += [pts - r, pts + r]
        allp = np.vstack(boxes)
        return allp.min(0), allp.max(0)

    def _body_joints(self) -> list:
        """For every body, the listed joint that moves it (walking up the tree)."""
        m, known = self.model, self.panel.index
        out = []
        for b in range(m.nbody):
            joint, cur = None, b
            while cur > 0 and joint is None:
                adr, num = m.body_jntadr[cur], m.body_jntnum[cur]
                joint = next((m.joint(j).name for j in range(adr, adr + num)
                              if m.joint(j).name in known), None)
                cur = m.body_parentid[cur]
            out.append(joint)
        return out

    def _pick(self):
        """Listed joint whose link is under the cursor, or None.

        Casts a ray through the cursor using the camera of the last frame
        (including the frustum shift that keeps the robot left of the list)."""
        c = self.scene.camera[0]
        if c.frustum_near <= 0:
            return None
        W, H, s = self._frame()
        fx, fy = self._cursor_fb()
        if not (0 <= fx < W and 0 <= fy < H) or self.panel.inside(fx, fy, W, H, s) \
                or self.camera_view.inside(fx, fy, W - self.panel.width(s), H, s):
            return None
        fwd, up = np.asarray(c.forward, float), np.asarray(c.up, float)
        x = c.frustum_center + (2.0 * fx / W - 1.0) * c.frustum_width
        y = c.frustum_bottom + fy / H * (c.frustum_top - c.frustum_bottom)
        vec = c.frustum_near * fwd + x * np.cross(fwd, up) + y * up
        geom = np.array([-1], np.int32)
        if mujoco.mj_ray(self.model, self.data, np.asarray(c.pos, float), vec,
                         self.pick_groups, True, -1, geom) < 0 or geom[0] < 0:
            return None
        return self.body_joint[self.model.geom_bodyid[geom[0]]]

    def reset_view(self):
        # Glide back along the shortest way round.
        self.az_t = AZIMUTH0 + 360.0 * round((self.az_t - AZIMUTH0) / 360.0)
        self.el_t = ELEVATION0
        self.vel[:] = 0.0

    def _frame(self):
        """Framebuffer size and pixel ratio (framebuffer px per window px)."""
        W, H = glfw.get_framebuffer_size(self.window)
        ww = max(glfw.get_window_size(self.window)[0], 1)
        return W, H, W / ww

    def _cursor_fb(self):
        W, H, s = self._frame()
        x, y = glfw.get_cursor_pos(self.window)
        return x * s, H - y * s

    def _on_scroll(self, win, dx, dy):
        W, H, s = self._frame()
        if self.panel.inside(*self._cursor_fb(), W, H, s):
            self.panel.on_scroll(dy, H, s)

    def _on_button(self, win, button, action, mods):
        if button != glfw.MOUSE_BUTTON_LEFT:
            return
        if action == glfw.PRESS:
            W, H, s = self._frame()
            target = self.panel.hit(*self._cursor_fb(), W, H, s)
            if target is not None:      # click on the list: no rotation
                self.panel.click(target)
                return
            now = glfw.get_time()
            if now - getattr(self, "_last_click", -1.0) < 0.3:
                self.reset_view()
            self._last_click = now
            self.dragging = True
            self.vel[:] = 0.0
            self.last = self.press = glfw.get_cursor_pos(win)
        elif action == glfw.RELEASE and self.dragging:
            self.dragging = False
            x, y = glfw.get_cursor_pos(win)
            if np.hypot(x - self.press[0], y - self.press[1]) < 4:   # a click, not a drag
                self.panel.select(self._pick())
            if glfw.get_time() - self._last_move > 0.06:   # released while still
                self.vel[:] = 0.0

    def _on_move(self, win, x, y):
        if not self.dragging:
            return
        dx, dy = x - self.last[0], y - self.last[1]
        self.last = (x, y)
        # Orbit only: lookat and distance never change.
        d = np.array([-ROT_SPEED * dx, -ROT_SPEED * dy])
        self.az_t += d[0]
        self.el_t = float(np.clip(self.el_t + d[1], -89.0, 89.0))
        self._drag_acc += d
        self._last_move = glfw.get_time()

    def _on_key(self, win, key, scancode, action, mods):
        if action == glfw.PRESS and key in (glfw.KEY_ESCAPE, glfw.KEY_Q):
            glfw.set_window_should_close(win, True)

    def _on_signal(self, signum, frame):
        # Ctrl+C / kill from the terminal: close the window cleanly instead of
        # raising KeyboardInterrupt in the middle of a GLFW call. A second
        # Ctrl+C exits immediately.
        if self._stopping:
            os._exit(130)
        self._stopping = True

    def _animate_camera(self, dt):
        if self.dragging:
            v = self._drag_acc / max(dt, 1e-3)
            self.vel = 0.6 * self.vel + 0.4 * v
        else:
            self.az_t += self.vel[0] * dt
            self.el_t = float(np.clip(self.el_t + self.vel[1] * dt, -89.0, 89.0))
            self.vel *= np.exp(-INERTIA_DECAY * dt)
        self._drag_acc[:] = 0.0
        self.cam.azimuth = approach(self.cam.azimuth, self.az_t, dt, CAM_RATE)
        self.cam.elevation = approach(self.cam.elevation, self.el_t, dt, CAM_RATE)

    def _draw(self, W, H, s):
        m, d = self.model, self.data
        # One full-window pass (continuous background, no seams). The robot is
        # centred between the camera images, if any, and the list by shifting the frustum.
        view_w = max(W - self.panel.width(s), 1)
        left = self.camera_view.width(view_w, H, s)
        self.cam.distance = self.base_distance * max(1.0, H / (view_w - left))   # fovy is vertical
        mujoco.mjv_updateScene(m, d, self.opt, self.pert, self.cam,
                               mujoco.mjtCatBit.mjCAT_ALL, self.scene)
        if self.ghost is not None and self.ghost_fade > 0.01:   # overlay the reference, see-through
            n0 = self.scene.ngeom
            mujoco.mjv_addGeoms(*self.ghost, self.opt, self.pert, mujoco.mjtCatBit.mjCAT_ALL, self.scene)
            for i in range(n0, self.scene.ngeom):
                self.scene.geoms[i].rgba[:] = (*GHOST_RGB, GHOST_ALPHA * self.ghost_fade)
        self.floor.add_floor(self.scene, d)
        for c in self.scene.camera:
            half_w = 0.5 * (c.frustum_top - c.frustum_bottom) * W / H
            c.frustum_width = half_w
            c.frustum_center = half_w * (1.0 - (view_w + left) / W)
        mujoco.mjr_render(rect(0, 0, W, H), self.scene, self.ctx)
        self.floor.draw(self.scene.camera[0], d, W, H, left + 12 * s, view_w - 12 * s, s, ZERO_RGB)
        self.camera_view.draw(self.link.images if self.link else {}, view_w, W, H, s)
        self.panel.draw(W, H, s)

    def _update_cursor(self):
        want = self.panel.clickable() or self.panel.robot_hover is not None
        if want != self._cursor_is_hand:
            glfw.set_cursor(self.window, self.hand if want else None)
            self._cursor_is_hand = want

    def _motion_text(self):
        """Label of the motion button: what a click does now, or what is going on."""
        on = self.link.state.get("motion") if self.link else None
        if self.link and self.link.motion_busy:
            return self.link.motion_busy
        if on is None:                         # not connected: unknown
            return "MOTION " + INFO_PLACEHOLDER
        if not on:
            return "BOOT MOTION"
        return "CONFIRM KILL?" if glfw.get_time() < self.kill_armed + KILL_CONFIRM[1] else "KILL MOTION"

    def _on_motion(self):
        """Boot at once; kill only with a second, separate click (not a double click)."""
        on = self.link.state.get("motion") if self.link else None
        if on is None or self.link.motion_busy:
            print("motion: state unknown, not connected" if on is None else "motion: already busy", flush=True)
        elif not on:
            self.link.set_motion(True)
        else:
            since = glfw.get_time() - self.kill_armed
            if since >= KILL_CONFIRM[1]:
                self.kill_armed = glfw.get_time()
            elif since >= KILL_CONFIRM[0]:
                self.kill_armed = float("-inf")
                self.link.set_motion(False)

    def _floor_fault(self):
        """Why the feet on screen can not be trusted, None if they can."""
        link = self.link
        if not link.status.startswith("LIVE"):
            return "no robot"
        if link.state.get("motion") is False:
            return "motion is off"               # it is motion that publishes the IMU
        return "joint lost" if link.lost & FLOOR_JOINTS else None

    def _show_floor(self, dt):
        """FLOOR CHECK: button and colour of the feet."""
        floor, label = self.floor, "FLOOR CHECK"
        floor.update(self.data, self.link.state.get("imu"), self._floor_fault(), dt)
        self.panel.floor_band = {f"{side}_ankle_roll_joint": foot["band"] for side, foot in floor.feet.items()}
        self.panel.button_text[label] = label
        if floor.on:
            self.panel.button_on.add(label)
            if floor.fault:
                self.panel.button_text[label] = f"FLOOR: {floor.fault.upper()}"
                self.panel.button_bad.add(label)
            else:
                (self.panel.button_good, self.panel.button_warn, self.panel.button_bad)[floor.band].add(label)

    def _mirror_robot(self, dt):
        """Show the last state read from the real robot: pose (no physics) and status."""
        link = self.link
        for name, q in link.pose.items():
            self.data.joint(name).qpos[0] = q
        lean = self.floor.tilt(link.state.get("imu"), dt)
        self.model.body("trunk").quat[:] = lean
        mujoco.mj_forward(self.model, self.data)
        if self.ghost is not None and (self.ghost[0].body("trunk").quat != lean).any():      # leans with it
            self.ghost[0].body("trunk").quat[:] = lean
            mujoco.mj_kinematics(*self.ghost)
        self.panel.info = robot_info(link)
        temp = link.state.get("temp") or {}
        for joint, values in self.panel.motor_info.items():
            values["temp"] = temp.get(joint)
        self.panel.motor_detail = motor_details(link)
        if self.panel.motor_detail:                  # else keep the rows while the details close
            texts = next(iter(self.panel.motor_detail.values()))
            self.panel.detail_rows = DETAIL_CAN if "Error" in texts else DETAIL_MOTION
        self.panel.lost_recent = {j: n for j, (_, n) in link.lost_reads.items() if n and self.panel.motor_detail}

    def _camera_fault(self, name):
        """Why there is no image: the robot does not see the camera, or it does but nothing gets here."""
        fault = self.link.camera_fault(name)
        if not fault and self.link.status.startswith("LIVE") and self.camera_view.missing(name, self.link.images):
            fault = "no image published"
        return fault

    def _mic_fault(self):
        """What is wrong with the microphones; the flat ones are only known while showing the levels."""
        fault = self.link.audio_fault("mic")
        if not fault and self.link.status.startswith("LIVE"):
            flat = self.camera_view.flat()
            if self.camera_view.missing("mic", {}):
                fault = "nothing received"
            elif flat:
                fault = "no signal from " + ", ".join(f"mic {i + 1}" for i in flat)
        return fault

    def _show_audio(self):
        """AUDIO CHECK button: what it is doing, then how it went."""
        link, label = self.link, "AUDIO CHECK"
        fault, verdict = link.audio_fault("speaker"), link.speaker_verdict
        if link.checking_speaker:
            text = "LISTENING…"
            self.panel.button_on.add(label)
        elif fault:
            text = f"SPEAKER {fault.upper()}" if fault == "not found" else fault.upper()
            self.panel.button_bad.add(label)
        elif verdict:
            text = f"AUDIO: {verdict[1]}"
            (self.panel.button_good if verdict[0] else self.panel.button_bad).add(label)
        else:
            text = label
        self.panel.button_text[label] = text

    def _toggle_camera(self, name):
        self.link.show_camera(name, name not in self.link.cameras)

    def _angles(self) -> dict:
        """Joint name -> angle shown (rad), only the live ones when mirroring the robot."""
        if self.link:
            if not self.link.status.startswith("LIVE"):
                return {}
            return {j: q for j, q in self.link.pose.items() if j not in self.link.lost}
        return {j: float(self.data.joint(j).qpos[0]) for j in self.panel.index}

    def _show_angles(self):
        """Angles in the list and, while the ghost is shown, how far from it they are."""
        angles = self._angles()
        for joint, values in self.panel.motor_info.items():
            values["angle"] = angles.get(joint)
        shown = self.ghost is not None and self.panel.ghost_visible
        self.panel.zero_band = {j: int(np.searchsorted(ZERO_LIMITS, abs(q - self.ghost[1].joint(j).qpos[0])))
                                for j, q in angles.items()} if shown else {}

    def run(self):
        m, d = self.model, self.data
        self._stopping = False
        signal.signal(signal.SIGINT, self._on_signal)
        signal.signal(signal.SIGTERM, self._on_signal)
        t_prev = glfw.get_time()
        while not (self._stopping or glfw.window_should_close(self.window)):
            now = glfw.get_time()
            dt = min(now - t_prev, 0.1)
            t_prev = now
            self.panel.button_text["MOTION"] = self._motion_text()
            self.panel.button_text["EXPORT LOG"] = self.log_export.label or "EXPORT LOG"
            if self.link:
                self._mirror_robot(dt)
            else:
                # Keep the physics ticking in real time so the pose stays settled.
                t0 = d.time
                while d.time - t0 < 1.0 / 60.0:
                    mujoco.mj_step(m, d)

            self._show_angles()
            cameras = self.link.cameras if self.link else set()
            self.panel.button_on = {f"{name.upper()} CAMERA" for name in cameras}
            faults = {name: self._camera_fault(name) for name in ("head", "waist")} if self.link else {}
            self.panel.button_bad = {f"{name.upper()} CAMERA" for name, fault in faults.items() if fault}
            self.panel.button_good, self.panel.button_warn = set(), set()
            if self.link:
                self._show_floor(dt)
                self._show_audio()
                faults["mic"] = self._mic_fault()
                if self.link.mic:
                    self.panel.button_on.add("MIC CHECK")
                if faults["mic"]:
                    self.panel.button_bad.add("MIC CHECK")
            shown = cameras | {"mic"} if self.link and self.link.mic else cameras
            self.camera_view.update(shown, dt, faults, self.link.mic_levels if self.link else None)
            W, H, s = self._frame()
            hovered = glfw.get_window_attrib(self.window, glfw.HOVERED) and not self.dragging
            self.panel.robot_hover = self._pick() if hovered else None
            self.panel.update(self._cursor_fb() if hovered else None, W, H, s, dt)
            self._update_cursor()
            self._animate_camera(dt)
            self.ghost_fade = approach(self.ghost_fade, float(self.panel.ghost_visible), dt, GHOST_FADE_RATE)
            self._draw(W, H, s)
            glfw.swap_buffers(self.window)
            glfw.poll_events()
        self.log_export.close()
        self.panel.free()
        self.camera_view.free()
        self.floor.free()
        self.ctx.free()
        glfw.destroy_window(self.window)
        glfw.terminate()


def main() -> None:
    relaunch_as(APP_NAME)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--parallel", action="store_true", help="use T2_31dof_parallel.xml")
    p.add_argument("--robot", action="store_true", help="mirror the real robot (serial model only)")
    args = p.parse_args()
    if args.robot and args.parallel:
        p.error("--robot works with the serial model only")

    path = ROBOT_DIR / MODELS[args.parallel]
    model = build_model(path)                 # live robot (at zero until the real pose arrives)
    data = posed(model, {} if args.robot else LIVE_PLACEHOLDER_POSE)
    ghost_model = build_model(path)           # reference: every joint at zero
    ghost = (ghost_model, posed(ghost_model, {}))

    channels = yaml.safe_load(CHANNELS_FILE.read_text())["channels"]
    link = RobotLink({mo["index"]: mo["joint"] for ch in channels.values() for mo in ch["motors"]}) \
        if args.robot else None
    try:
        Viewer(model, data, "vulcano", channels, ghost, link).run()
    finally:
        if link:
            link.close()


if __name__ == "__main__":
    main()
