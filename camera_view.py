"""The images of the robot's cameras, in a column at the left of the viewer window."""

import time

import numpy as np
from OpenGL import GL
from PIL import Image, ImageDraw

NAMES = ("head", "waist")        # from the top
WIDTH, MARGIN = 0.42, 24         # of the space left of the list / logical pixels
SIZE = 544, 448                  # until the first image tells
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
        self.size = dict.fromkeys(NAMES, SIZE)
        self.wanted = set()

    def update(self, wanted, dt):
        self.wanted = set(wanted)
        for name in NAMES:
            to = float(name in wanted)
            value = to + (self.open[name] - to) * np.exp(-RATE * dt)
            self.open[name] = to if abs(value - to) < 1e-3 else value

    def column(self, view_w, H, s):
        """Width of the images, when open: both fit in the window, one above the other."""
        aspect = max(h / w for w, h in self.size.values())
        return max(min(WIDTH * view_w, (H - 3 * MARGIN * s) / 2 / aspect), 1.0)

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
        draw = ImageDraw.Draw(picture, "RGBA")
        w, h = picture.size
        text = f"{name.upper()} CAMERA"
        l, t, r, b = draw.textbbox((24, 22), text, font=self.font(15), anchor="lm")
        draw.rounded_rectangle((l - 10, t - 7, r + 10, b + 7), radius=(b - t) // 2 + 7, fill=(21, 23, 29, 170))
        draw.text((24, 22), text, font=self.font(15), fill=(238, 240, 245), anchor="lm")
        if not live:
            draw.text((w / 2, h / 2), "NO IMAGE", font=self.font(22), fill=(150, 152, 158), anchor="mm")
        return picture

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
            stamp = image[3] if image and time.monotonic() - image[3] < LOST_S else None
            if name not in self.drawn or (name in self.wanted and stamp != self.drawn[name]):
                picture = self._picture(name, image)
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
