"""Minimal MuJoCo viewer for the T2 robot.

    pixi run view               # serial model
    pixi run view-parallel      # parallel (waist/ankle linkage) model

The robot floats in an empty space: no floor, no UI, fixed base, no gravity.
The camera always looks at the robot's centre and can only be rotated:

    left-drag      rotate
    double-click   reset view
    Esc / Q        quit
"""

import argparse
import os
import signal
from pathlib import Path

import glfw
import mujoco
import numpy as np

ROBOT_DIR = Path(__file__).resolve().parent / "robot"
MODELS = {False: "T2_31dof.xml", True: "T2_31dof_parallel.xml"}

AZIMUTH0, ELEVATION0 = 135.0, -12.0
ROT_SPEED = 0.3  # degrees per pixel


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

    # Soft vertical gradient as background.
    spec.add_texture(
        name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.20, 0.22, 0.27], rgb2=[0.04, 0.045, 0.06],
        width=512, height=512,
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


class Viewer:
    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, title: str):
        self.model, self.data = model, data

        if not glfw.init():
            raise RuntimeError("GLFW init failed")
        glfw.window_hint(glfw.SAMPLES, 8)
        self.window = glfw.create_window(1000, 1000, title, None, None)
        if not self.window:
            raise RuntimeError("could not open window")
        glfw.make_context_current(self.window)
        glfw.swap_interval(1)

        self.scene = mujoco.MjvScene(model, maxgeom=2000)
        self.ctx = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_100)
        self.opt = mujoco.MjvOption()
        self.opt.sitegroup[:] = 0          # hide sites (imu, linkage anchors)
        self.opt.geomgroup[:] = 0
        self.opt.geomgroup[1] = 1          # visual meshes only
        self.pert = mujoco.MjvPerturb()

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
        self.cam.distance = 0.5 * size / np.tan(0.5 * fovy) / 0.85
        self.reset_view()

        self.dragging = False
        self.last = (0.0, 0.0)
        glfw.set_mouse_button_callback(self.window, self._on_button)
        glfw.set_cursor_pos_callback(self.window, self._on_move)
        glfw.set_key_callback(self.window, self._on_key)

    def _robot_bbox(self) -> tuple[np.ndarray, np.ndarray]:
        # Bounding box of the visual geoms (centres padded by their bounding radius).
        vis = self.model.geom_group == 1
        pts, r = self.data.geom_xpos[vis], self.model.geom_rbound[vis][:, None]
        return (pts - r).min(0), (pts + r).max(0)

    def reset_view(self):
        self.cam.azimuth, self.cam.elevation = AZIMUTH0, ELEVATION0

    def _on_button(self, win, button, action, mods):
        if button != glfw.MOUSE_BUTTON_LEFT:
            return
        if action == glfw.PRESS:
            now = glfw.get_time()
            if now - getattr(self, "_last_click", -1.0) < 0.3:
                self.reset_view()
            self._last_click = now
            self.dragging = True
            self.last = glfw.get_cursor_pos(win)
        elif action == glfw.RELEASE:
            self.dragging = False

    def _on_move(self, win, x, y):
        if not self.dragging:
            return
        dx, dy = x - self.last[0], y - self.last[1]
        self.last = (x, y)
        # Orbit only: lookat and distance never change.
        self.cam.azimuth = (self.cam.azimuth - ROT_SPEED * dx) % 360.0
        self.cam.elevation = float(np.clip(self.cam.elevation - ROT_SPEED * dy, -89.0, 89.0))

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

    def run(self):
        m, d = self.model, self.data
        self._stopping = False
        signal.signal(signal.SIGINT, self._on_signal)
        signal.signal(signal.SIGTERM, self._on_signal)
        while not (self._stopping or glfw.window_should_close(self.window)):
            # Keep the physics ticking in real time so the pose stays settled.
            t0 = d.time
            while d.time - t0 < 1.0 / 60.0:
                mujoco.mj_step(m, d)

            w, h = glfw.get_framebuffer_size(self.window)
            viewport = mujoco.MjrRect(0, 0, w, h)
            mujoco.mjv_updateScene(m, d, self.opt, self.pert, self.cam,
                                   mujoco.mjtCatBit.mjCAT_ALL, self.scene)
            mujoco.mjr_render(viewport, self.scene, self.ctx)
            glfw.swap_buffers(self.window)
            glfw.poll_events()
        self.ctx.free()
        glfw.destroy_window(self.window)
        glfw.terminate()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--parallel", action="store_true", help="use T2_31dof_parallel.xml")
    args = p.parse_args()

    path = ROBOT_DIR / MODELS[args.parallel]
    model = build_model(path)
    data = mujoco.MjData(model)
    data.ctrl[:] = np.clip(0.0, model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1])
    for _ in range(1000):  # settle the closed loops before showing anything
        mujoco.mj_step(model, data)

    Viewer(model, data, f"T2 · {path.stem}").run()


if __name__ == "__main__":
    main()
