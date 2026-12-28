"""Ankles and waist: from the angles of their two motors to pitch and roll.

Each of these joints is moved by two cranks through two rods. Over CAN only the
cranks can be read; motion, when it runs, does this conversion itself. Pitch and
roll are found as the pose where both rods of T2_31dof_parallel.xml have their
length.
"""

from pathlib import Path

import mujoco
import numpy as np

MODEL = Path(__file__).resolve().parent / "robot" / "T2_31dof_parallel.xml"
LINKAGES = ("waist", "left_ankle", "right_ankle")
EPS, TOLERANCE = 1e-5, 1e-6      # rad, m


class Linkages:
    def __init__(self):
        self.model = mujoco.MjModel.from_xml_path(str(MODEL))
        self.data = mujoco.MjData(self.model)
        site = lambda name: self.model.site(name)
        # Rod length: distance of its far end from the crank tip it hangs from.
        self.length = {(l, s): np.linalg.norm(site(f"{l}_rod_{s}_end").pos) for l in LINKAGES for s in "ab"}
        self.solution = {l: np.zeros(2) for l in LINKAGES}      # last one: start of the next search

    def _error(self, l, x):
        """How much longer than it is each rod would have to be at pitch, roll = x."""
        self.data.joint(f"{l}_pitch_joint").qpos[0], self.data.joint(f"{l}_roll_joint").qpos[0] = x
        mujoco.mj_kinematics(self.model, self.data)
        tip = lambda name: self.data.site(name).xpos
        return np.array([np.linalg.norm(tip(f"{l}_drive_{s}_tip") - tip(f"{l}_{s}_anchor")) - self.length[l, s]
                         for s in "ab"])

    def solve(self, l, up, down):
        """(pitch, roll) in rad of linkage `l`, None if the crank angles are not possible.

        In the model drive_a is the "down" motor (lower on the shin; right one of
        the waist) and drive_b the "up" one: checked against motion's own values."""
        self.data.joint(f"{l}_drive_a_joint").qpos[0] = down
        self.data.joint(f"{l}_drive_b_joint").qpos[0] = up
        x = self.solution[l].copy()
        for _ in range(15):
            e = self._error(l, x)
            if np.abs(e).max() < TOLERANCE:
                self.solution[l] = x
                return float(x[0]), float(x[1])
            jac = np.column_stack([(self._error(l, x + d) - e) / EPS for d in np.eye(2) * EPS])
            try:
                x = np.clip(x - np.linalg.solve(jac, e), -1.0, 1.0)
            except np.linalg.LinAlgError:
                break
        self.solution[l] = np.zeros(2)
        return None

    def to_serial(self, motors: dict) -> dict:
        """Joint name -> motor angle, with the crank pairs replaced by pitch and roll."""
        out = dict(motors)
        for l in LINKAGES:
            names = f"{l}_pitch_joint", f"{l}_roll_joint"      # the names the two motors go by
            pair = [motors.get(n) for n in names]
            solved = None if None in pair else self.solve(l, *pair)
            out.update(zip(names, solved or (None, None)))
        return out
