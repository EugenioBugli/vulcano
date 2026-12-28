"""Are the zeros of the legs right? A robot standing on a flat floor has flat feet.

The feet of the robot on screen come from the angles of the motors, so from their zeros, and
the tilt of its trunk from the IMU, that does not know the zeros. If a foot on screen is not
flat while the real one is, some zero from the waist to that ankle is wrong. It tells the leg
and not the joint, and it does not see the turning of the waist and of the hips on themselves.
"""

import mujoco
import numpy as np
from OpenGL import GL
from PIL import Image, ImageDraw

FEET = {"left": "left_ankle_roll_link", "right": "right_ankle_roll_link"}
JOINTS = {f"{side}_{joint}_joint" for side in FEET
          for joint in ("hip_pitch", "hip_roll", "hip_yaw", "knee_pitch", "ankle_pitch", "ankle_roll")} \
    | {f"waist_{axis}_joint" for axis in ("pitch", "roll", "yaw")}
LIMITS = (2.0, 4.0)                        # degrees: green up to the first, yellow up to the second
RATE, SETTLE = 10.0, 5.0                   # opening and closing / smoothing of the numbers (1/s)
FLOOR_SIZE, FLOOR_RGBA = 0.32, (0.36, 0.40, 0.50, 0.45)       # half side in m
GREY = (178, 181, 188)
NOTE = "Only valid with both feet flat on a level floor"


def rotation(roll, pitch):
    """World from trunk, from the angles of the IMU; the heading does not matter."""
    (cr, cp), (sr, sp) = np.cos((roll, pitch)), np.sin((roll, pitch))
    return np.array([[cp, sp * sr, sp * cr], [0, cr, -sr], [-sp, cp * sr, cp * cr]])


class FloorCheck:
    def __init__(self, model, font):
        self.model, self.font = model, font            # size -> PIL font
        self.on = False
        self.fault = None                              # why it can not tell, None if it can
        self.fade = 0.0                                # animated, 0..1
        self.feet = {}                                 # side -> {"roll", "pitch", "tilt" (deg), "band"}
        self.step = 0.0                                # left foot above the right one (m)
        self.height = None                             # of the floor on screen
        self._tilt = np.zeros(2)                       # roll and pitch of the trunk on screen
        self._raw = None                               # smoothed angles of the feet and step
        self._labels = {}                              # text and colours -> (texture, width, height)
        self.soles = {side: self._sole(body) for side, body in FEET.items()}

    def _sole(self, name):
        """Outline of the sole in the frame of the foot, that is level when the joints are at zero."""
        m, body, points = self.model, self.model.body(name).id, []
        for g in np.flatnonzero((m.geom_bodyid == body) & (m.geom_group == 1)):
            mesh, turn = m.geom_dataid[g], np.zeros(9)
            mujoco.mju_quat2Mat(turn, m.geom_quat[g])
            first = m.mesh_vertadr[mesh]
            points.append(m.mesh_vert[first:first + m.mesh_vertnum[mesh]] @ turn.reshape(3, 3).T + m.geom_pos[g])
        points = np.vstack(points)
        points = points[points[:, 2] < points[:, 2].min() + 0.004]
        angles = np.linspace(0, 2 * np.pi, 32, endpoint=False)
        return points[np.unique(np.argmax(points[:, :2] @ np.array([np.cos(angles), np.sin(angles)]), axis=0))]

    def toggle(self):
        self.on = not self.on

    @property
    def band(self):
        """The worst of the two feet: 0 green, 1 yellow, 2 red, None while it can not tell."""
        return max(foot["band"] for foot in self.feet.values()) if self.feet else None

    def tilt(self, imu, dt):
        """Lean the trunk of the model like the real one; call it before computing the pose."""
        target = np.array(imu[:2]) if self.on and imu else np.zeros(2)
        self._tilt = target + (self._tilt - target) * np.exp(-RATE * dt)
        if np.abs(self._tilt).max() < 1e-5:
            self._tilt[:] = 0.0
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, rotation(*self._tilt).ravel())
        return quat

    def update(self, data, imu, fault, dt):
        """Look at the feet of `data`; `fault` says why their angles can not be trusted, if so."""
        self.fault = fault or (None if imu else "no IMU")
        opened = float(self.on and not self.fault)
        self.fade = opened + (self.fade - opened) * np.exp(-RATE * dt)
        lowest = min((points @ data.body(FEET[side]).xmat.reshape(3, 3).T + data.body(FEET[side]).xpos)[:, 2].min()
                     for side, points in self.soles.items())
        self.height = lowest - 0.002                   # half its thickness, to lie under the feet
        if not opened:
            self.feet, self._raw = {}, None
            return
        # From the IMU itself: the trunk on screen follows it with some delay.
        world = rotation(*imu[:2]) @ data.body("trunk").xmat.reshape(3, 3).T
        raw, centres = [], []
        for side, body in FEET.items():
            foot = world @ data.body(body).xmat.reshape(3, 3)
            raw += [np.degrees(np.arctan2(foot[2, 1], foot[2, 2])), -np.degrees(np.arcsin(np.clip(foot[2, 0], -1, 1)))]
            centres.append((world @ (data.body(body).xpos - data.body("trunk").xpos)
                            + foot @ self.soles[side].mean(axis=0))[2])
        raw = np.array([*raw, centres[0] - centres[1]])
        self._raw = raw if self._raw is None else raw + (self._raw - raw) * np.exp(-SETTLE * dt)
        self.step = float(self._raw[4])
        for side, (roll, pitch) in zip(FEET, self._raw[:4].reshape(2, 2)):
            tilt = float(np.degrees(np.arccos(np.cos(np.radians(roll)) * np.cos(np.radians(pitch)))))
            self.feet[side] = {"roll": roll, "pitch": pitch, "tilt": tilt, "band": int(np.searchsorted(LIMITS, tilt))}

    def add_floor(self, scene, data):
        if self.fade < 0.01 or scene.ngeom >= scene.maxgeom:
            return
        middle = np.mean([data.body(body).xpos for body in FEET.values()], axis=0)
        mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_BOX,
                            np.array([FLOOR_SIZE, FLOOR_SIZE, 0.002]), np.array([*middle[:2], self.height]),
                            np.eye(3).ravel(), np.array([*FLOOR_RGBA[:3], FLOOR_RGBA[3] * self.fade], np.float32))
        scene.ngeom += 1

    # -- labels ---------------------------------------------------------------
    def _label(self, lines, s):
        """Texture with some centred lines of (text, size, colour)."""
        key = (tuple(lines), s)
        if key not in self._labels:
            while len(self._labels) > 12:              # the numbers change: forget the oldest
                GL.glDeleteTextures([self._labels.pop(next(iter(self._labels)))[0]])
            fonts = [self.font(int(round(size * s))) for _, size, _ in lines]
            boxes = [f.getbbox(text, anchor="ls") for f, (text, _, _) in zip(fonts, lines)]
            w = int(max(r - l for l, _, r, _ in boxes) + 4)
            image = Image.new("RGBA", (w, int(sum(size * 1.5 * s for _, size, _ in lines))))
            draw, y = ImageDraw.Draw(image), 0.0
            for font, (text, size, colour) in zip(fonts, lines):
                draw.text((w / 2, y + 1.1 * size * s), text, font=font, fill=colour, anchor="ms")
                y += 1.5 * size * s
            texture = GL.glGenTextures(1)
            GL.glBindTexture(GL.GL_TEXTURE_2D, texture)
            GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
            for which in (GL.GL_TEXTURE_MIN_FILTER, GL.GL_TEXTURE_MAG_FILTER):
                GL.glTexParameteri(GL.GL_TEXTURE_2D, which, GL.GL_LINEAR)
            GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, *image.size, 0, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE,
                            image.tobytes())
            self._labels[key] = texture, *image.size
        self._labels[key] = self._labels.pop(key)      # used now: last to be forgotten
        return self._labels[key]

    def places(self, camera, data, W, H, left, right, s, colours):
        """(texture, x, y, width, height) of the labels, in pixels from the bottom left."""
        def pixel(point):
            forward, up = np.array(camera.forward, float), np.array(camera.up, float)
            ray = point - np.array(camera.pos, float)
            ray = ray * camera.frustum_near / (ray @ forward)
            return (((ray @ np.cross(forward, up) - camera.frustum_center) / camera.frustum_width + 1) * W / 2,
                    (ray @ up - camera.frustum_bottom) / (camera.frustum_top - camera.frustum_bottom) * H)

        at = {side: pixel(data.body(body).xpos) for side, body in FEET.items()}
        size = H / (camera.frustum_top - camera.frustum_bottom) * camera.frustum_near \
            / np.linalg.norm(data.body(FEET["left"]).xpos - np.array(camera.pos, float))         # of a metre
        out, first = [], min(FEET, key=lambda side: at[side][0])
        for side, foot in self.feet.items():
            label = self._label([(f"{side.upper()} FOOT", 11, GREY),
                                 (f"{foot['tilt']:.1f}°", 20, colours[foot["band"]]),
                                 (f"roll {foot['roll']:.1f}°  pitch {foot['pitch']:.1f}°", 11, GREY)], s)
            x = at[side][0] + (-0.26 * size - label[1] if side == first else 0.26 * size)
            out.append((label[0], float(np.clip(x, left, max(right - label[1], left))),
                        at[side][1] - label[2] / 2, *label[1:]))
        note = self._label([(f"Height difference between the feet: {abs(self.step) * 1000:.0f} mm", 12, GREY),
                            (NOTE, 12, GREY)], s)
        x = np.clip((at["left"][0] + at["right"][0] - note[1]) / 2, left, max(right - note[1], left))
        lowest = min(min(y for _, _, y, _, _ in out), min(y for _, y in at.values()) - 0.32 * size)
        out.append((note[0], float(x), max(lowest - note[2] - 8 * s, 12 * s), *note[1:]))
        return out

    def draw(self, camera, data, W, H, left, right, s, colours):
        """The labels next to the feet, between `left` and `right`."""
        if not self.feet or self.fade < 0.05:
            return
        GL.glPushAttrib(GL.GL_ALL_ATTRIB_BITS)
        GL.glViewport(0, 0, W, H)
        GL.glMatrixMode(GL.GL_PROJECTION); GL.glPushMatrix(); GL.glLoadIdentity()
        GL.glOrtho(0, W, 0, H, -1, 1)
        GL.glMatrixMode(GL.GL_MODELVIEW); GL.glPushMatrix(); GL.glLoadIdentity()
        for cap in (GL.GL_DEPTH_TEST, GL.GL_LIGHTING, GL.GL_CULL_FACE, GL.GL_SCISSOR_TEST):
            GL.glDisable(cap)
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
        GL.glEnable(GL.GL_TEXTURE_2D)
        GL.glTexEnvi(GL.GL_TEXTURE_ENV, GL.GL_TEXTURE_ENV_MODE, GL.GL_MODULATE)
        GL.glColor4f(1, 1, 1, self.fade)
        for texture, x, y, w, h in self.places(camera, data, W, H, left, right, s, colours):
            GL.glBindTexture(GL.GL_TEXTURE_2D, texture)
            x, y = round(x), round(y)
            GL.glBegin(GL.GL_QUADS)
            for u, v in ((0, 1), (1, 1), (1, 0), (0, 0)):              # images start from the top
                GL.glTexCoord2f(u, v); GL.glVertex2f(x + u * w, y + (1 - v) * h)
            GL.glEnd()
        GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
        GL.glMatrixMode(GL.GL_PROJECTION); GL.glPopMatrix()
        GL.glMatrixMode(GL.GL_MODELVIEW); GL.glPopMatrix()
        GL.glPopAttrib()

    def free(self):
        if self._labels:
            GL.glDeleteTextures([label[0] for label in self._labels.values()])
        self._labels = {}
