"""The images of the robot's cameras and the levels of its microphones, in a column at the
left of the viewer window."""

import collections
import time

import numpy as np
from OpenGL import GL
from PIL import Image, ImageDraw

CAMERAS = ("head", "waist")
NAMES = (*CAMERAS, "mic")        # from the top
WIDTH, MARGIN = 0.42, 24         # of the space left of the list / logical pixels
SIZE = 544, 448                  # until the first image tells
WAIT_S = 3.0                     # for the first image, then it is missing
MIC_SIZE = 544, 168
MIC_DB = -90.0, -10.0            # range of the bars, 0 dB is the loudest a sample can be
FLAT, FLAT_S = 0.5, 1.5          # a microphone below this level (of 32768) for this long is dead
LOST_S = 1.5                     # an image older than this is not live
RATE = 14.0                      # opening and closing (1/s), like the rest of the UI


def rgb(width, height, nv12) -> np.ndarray:
    """RGB image from NV12 (full range BT.601): the luma, then U and V interleaved at half size."""
    data = np.frombuffer(nv12, np.uint8)
    y = data[:width * height].reshape(height, width).astype(np.int32)
    uv = data[width * height:].reshape(height // 2, width // 2, 2).repeat(2, 0).repeat(2, 1).astype(np.int32) - 128
    u, v = uv[..., 0], uv[..., 1]
    out = np.stack([y + (359 * v >> 8), y - (88 * u + 183 * v >> 8), y + (454 * u >> 8)], -1)
    return np.clip(out, 0, 255).astype(np.uint8)


class CameraView:
    def __init__(self, font):
        self.font = font                               # size -> PIL font
        self.open = dict.fromkeys(NAMES, 0.0)          # animated, 0..1
        self.textures = {}                             # name -> texture
        self.drawn = {}                                # name -> what its texture holds
        self.size = {**dict.fromkeys(CAMERAS, SIZE), "mic": MIC_SIZE}
        self.levels = collections.deque()              # (time, level of each microphone), last FLAT_S or a bit more
        self.wanted, self.since = set(), {}            # cameras shown, since when
        self.faults = {}                               # name -> what is wrong, None if nothing

    def update(self, wanted, dt, faults, levels=None):
        """`wanted`: what to show; `levels`: (level of each microphone, time), if any."""
        if "mic" not in wanted:
            self.levels.clear()
        elif levels and (not self.levels or levels[1] > self.levels[-1][0]):
            self.levels.append((levels[1], levels[0]))
            while levels[1] - self.levels[1 % len(self.levels)][0] > FLAT_S:
                self.levels.popleft()
        for name in wanted - self.wanted:
            self.since[name] = time.monotonic()
        self.wanted, self.faults = set(wanted), faults
        for name in NAMES:
            to = float(name in wanted)
            value = to + (self.open[name] - to) * np.exp(-RATE * dt)
            self.open[name] = to if abs(value - to) < 1e-3 else value

    def flat(self) -> list:
        """The microphones (from 0) that give no signal at all: even a quiet room has some noise."""
        if len(self.levels) < 2 or self.levels[-1][0] - self.levels[0][0] < FLAT_S:
            return []
        return [i for i, seen in enumerate(zip(*(v for _, v in self.levels))) if max(seen) < FLAT]

    def missing(self, name, images) -> bool:
        """Shown for a while, but without a recent image (or level)."""
        now = time.monotonic()
        last = images[name][3] if name in images else self.levels[-1][0] if name == "mic" and self.levels else 0
        return name in self.wanted and now - self.since[name] > WAIT_S and now - last > LOST_S

    def column(self, view_w, H, s):
        """Width of the images, when open: both fit in the window, one above the other, with the microphones."""
        aspect, mic = max(self.size[n][1] / self.size[n][0] for n in CAMERAS), self.open["mic"]
        return max(min(WIDTH * view_w, (H - (3 + mic) * MARGIN * s) / (2 * aspect + mic * MIC_SIZE[1] / MIC_SIZE[0])),
                   1.0)

    def width(self, view_w, H, s) -> float:
        """Space taken now at the left of the window."""
        return max(self.open.values()) * (self.column(view_w, H, s) + MARGIN * s)

    def boxes(self, view_w, H, s) -> dict:
        """name -> (left, bottom, width, height) of the open images, centred in height."""
        w = self.column(view_w, H, s)
        heights = {n: w * self.size[n][1] / self.size[n][0] for n in NAMES if self.open[n] > 0}
        top = (H + sum((h + MARGIN * s) * self.open[n] for n, h in heights.items()) - MARGIN * s) / 2
        out = {}
        for n, h in heights.items():
            out[n] = (MARGIN * s - (1 - self.open[n]) * (w + MARGIN * s), top - h, w, h)     # slides in from the left
            top -= (h + MARGIN * s) * self.open[n]
        return out

    def inside(self, x, y, view_w, H, s) -> bool:
        return any(l <= x < l + w and b <= y < b + h for l, b, w, h in self.boxes(view_w, H, s).values())

    def _picture(self, name, image):
        """What to show: the image with its name, or why there is none."""
        live = image is not None and time.monotonic() - image[3] < LOST_S
        if live:
            self.size[name] = image[:2]
            picture = Image.fromarray(rgb(*image[:3]))
        else:
            picture = Image.new("RGB", self.size[name], (32, 35, 43))
        self._write(picture, name, f"{name.upper()} CAMERA", None if live else "NO IMAGE")
        return picture

    def _meter(self):
        """A bar for each microphone, on a scale in dB, with its highest level of the last while."""
        picture = Image.new("RGB", MIC_SIZE, (32, 35, 43))
        live = self.levels and time.monotonic() - self.levels[-1][0] < LOST_S
        if live:
            draw, dead = ImageDraw.Draw(picture), self.flat()
            now = self.levels[-1][1]
            peaks = [max(seen) for seen in zip(*(v for _, v in self.levels))]
            left, right, step = 92, MIC_SIZE[0] - 24, (MIC_SIZE[1] - 52) / len(now)
            for i, (level, peak) in enumerate(zip(now, peaks)):
                y, colour = 46 + step * (i + 0.5), (238, 96, 86) if i in dead else (112, 226, 142)
                at = [left + (right - left) * float(np.clip((20 * np.log10(max(v, 1e-3) / 32768) - MIC_DB[0])
                                                            / (MIC_DB[1] - MIC_DB[0]), 0, 1)) for v in (level, peak)]
                draw.text((24, y), f"MIC {i + 1}", font=self.font(15), anchor="lm",
                          fill=colour if i in dead else (205, 207, 213))
                draw.rounded_rectangle((left, y - 6, right, y + 6), radius=6, fill=(21, 23, 29),
                                       outline=colour if i in dead else None)
                if at[0] - left > 12:
                    draw.rounded_rectangle((left, y - 6, at[0], y + 6), radius=6, fill=colour)
                if at[1] - left > 12:
                    draw.rectangle((at[1] - 1, y - 6, at[1] + 1, y + 6), fill=(238, 240, 245))
        self._write(picture, "mic", "MICROPHONES", None if live else "NO SOUND")
        return picture

    def _write(self, picture, name, text, problem):
        """The title of a picture and, if it has a problem, that with its reason."""
        draw = ImageDraw.Draw(picture, "RGBA")
        w, h = picture.size
        l, t, r, b = draw.textbbox((24, 22), text, font=self.font(15), anchor="lm")
        draw.rounded_rectangle((l - 10, t - 7, r + 10, b + 7), radius=(b - t) // 2 + 7, fill=(21, 23, 29, 170))
        draw.text((24, 22), text, font=self.font(15), fill=(238, 240, 245), anchor="lm")
        if problem:
            draw.text((w / 2, h / 2), problem, font=self.font(22), fill=(150, 152, 158), anchor="mm")
            if self.faults.get(name):
                draw.text((w / 2, h / 2 + 30), self.faults[name], font=self.font(15), fill=(238, 96, 86), anchor="mm")

    def draw(self, images, view_w, W, H, s):
        boxes = self.boxes(view_w, H, s)
        for name in set(self.drawn) - set(boxes):
            GL.glDeleteTextures([self.textures.pop(name)])
            del self.drawn[name]
        if not boxes:
            return
        GL.glPushAttrib(GL.GL_ALL_ATTRIB_BITS)
        GL.glViewport(0, 0, W, H)
        GL.glMatrixMode(GL.GL_PROJECTION); GL.glPushMatrix(); GL.glLoadIdentity()
        GL.glOrtho(0, W, 0, H, -1, 1)
        GL.glMatrixMode(GL.GL_MODELVIEW); GL.glPushMatrix(); GL.glLoadIdentity()
        for cap in (GL.GL_DEPTH_TEST, GL.GL_LIGHTING, GL.GL_CULL_FACE, GL.GL_SCISSOR_TEST, GL.GL_BLEND):
            GL.glDisable(cap)
        GL.glEnable(GL.GL_TEXTURE_2D)
        GL.glTexEnvi(GL.GL_TEXTURE_ENV, GL.GL_TEXTURE_ENV_MODE, GL.GL_REPLACE)
        for name, (x, y, w, h) in boxes.items():
            image = images.get(name)
            if name not in self.textures:
                self.textures[name] = GL.glGenTextures(1)
            GL.glBindTexture(GL.GL_TEXTURE_2D, self.textures[name])
            # A new image, or the last one has become old; while closing keep what is there.
            stamp = image[3] if image and time.monotonic() - image[3] < LOST_S else self.faults.get(name)
            if name == "mic" and self.levels and time.monotonic() - self.levels[-1][0] < LOST_S:
                stamp = tuple(self.levels[-1][1])
            if name not in self.drawn or (name in self.wanted and stamp != self.drawn[name]):
                picture = self._meter() if name == "mic" else self._picture(name, image)
                GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
                for which in (GL.GL_TEXTURE_MIN_FILTER, GL.GL_TEXTURE_MAG_FILTER):
                    GL.glTexParameteri(GL.GL_TEXTURE_2D, which, GL.GL_LINEAR)
                for which in (GL.GL_TEXTURE_WRAP_S, GL.GL_TEXTURE_WRAP_T):
                    GL.glTexParameteri(GL.GL_TEXTURE_2D, which, GL.GL_CLAMP_TO_EDGE)
                GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGB, *picture.size, 0, GL.GL_RGB, GL.GL_UNSIGNED_BYTE,
                                picture.tobytes())
                self.drawn[name] = stamp
            GL.glBegin(GL.GL_QUADS)
            for u, v in ((0, 1), (1, 1), (1, 0), (0, 0)):              # images start from the top
                GL.glTexCoord2f(u, v); GL.glVertex2f(x + u * w, y + (1 - v) * h)
            GL.glEnd()
        GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
        GL.glMatrixMode(GL.GL_PROJECTION); GL.glPopMatrix()
        GL.glMatrixMode(GL.GL_MODELVIEW); GL.glPopMatrix()
        GL.glPopAttrib()

    def free(self):
        if self.textures:
            GL.glDeleteTextures(list(self.textures.values()))
        self.textures, self.drawn = {}, {}
