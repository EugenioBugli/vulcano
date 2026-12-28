"""Live state of the robot, read over SSH in a background thread."""

import base64
import json
import subprocess
import threading
import time
from collections import deque
from pathlib import Path

from linkage import Linkages

ROOT = Path(__file__).resolve().parent
STALE_S = 1.0        # angles older than this are not "live"
RETRY_S = 2.0        # pause before reconnecting
# Everything stays on CPUs 10-13 at the lowest priority: 4-7 run the control loop,
# 8 serves the network of the motors (enP2p1s0), 0-3 the rest of the robot software.
REMOTE = ("ulimit -c 0; taskset -pc 10-13 $$ >/dev/null; renice -n 19 $$ >/dev/null; "
          "exec python3 -u -c 'import sys, json; exec(json.loads(sys.stdin.readline()))' vulcano_reader")
MOTION = "source /opt/booster/env/activate && bdb container {} motion"
CAN_OFF_S = 5.0      # the reader must leave the CAN within this before motion is booted
MOTION_S = 60.0      # give up waiting for motion to stop/start after this
# What the motors answer over CAN (`can` in robot_reader.py) and their error codes.
MOTOR_VALUES = ("angle", "velocity", "torque", "temp", "mos", "error")
MOTOR_ERRORS = ("none", "over temperature", "over current", "under voltage", "encoder error", "unknown",
                "brake voltage too high", "drive error")
LOST_WINDOW_S = 60   # recent lost reads: those of the last minute
TONE_S = 12.0        # give up waiting for the speaker check after this
BEAT_S = 1.0         # robot_reader.py exits when these heartbeats stop


def error_text(code) -> str:
    if code is None:
        return "no reply"
    return MOTOR_ERRORS[code] if code < len(MOTOR_ERRORS) else f"code {code}"


class RobotLink:
    """Runs robot_reader.py on the robot and keeps the last state it prints."""

    def __init__(self, joints: dict):
        self.joints = joints             # SDK index -> joint name
        self.pose = {}                   # joint name -> rad, last known
        self.lost = set()                # joints whose angle in `pose` is an old one
        self.lost_reads = {}             # joint name -> (reads missed since connected, in the last minute)
        self._lost_history = deque(maxlen=LOST_WINDOW_S + 1)       # one {joint: count} per second
        self._lost_time = 0.0
        self.state = {}                  # last line of robot_reader.py (fields listed there)
        self.linkages = Linkages()
        self._can_ok = True              # False keeps the reader off the CAN
        self._status, self._rx = "CONNECTING", None
        self._proc, self._closed = None, False
        self.motion_busy = None          # "KILLING..." / "BOOTING..." while set_motion works
        self.cameras = set()             # cameras to receive ("head", "waist"), see show_camera
        self.images = {}                 # camera -> (width, height, NV12 bytes, arrival time)
        self.mic = False                 # whether to receive the levels of the microphones
        self.mic_levels = None           # (level of each microphone, time), None while there are none
        self.tone_result = None          # last speaker check, see check_speaker
        self._tone, self._tone_time = 0, None                      # its number, when asked (None: answered)
        self._cameras_seen = {}          # last state printed
        self._wake = threading.Event()   # set on close, to stop waiting
        self._beat = threading.Event()   # set to send the next heartbeat at once
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    @property
    def status(self) -> str:
        """LIVE (from motion), LIVE CAN (from the motors, motion stopped), NO DATA
        (connected, but no joint angles), CONNECTING or OFFLINE."""
        if self._status.startswith("LIVE") and time.monotonic() - self._rx > STALE_S:
            return "NO DATA"
        return self._status

    def _run(self):
        while not self._closed:
            self._proc = subprocess.Popen(
                [str(ROOT / "robot_ssh.sh"), REMOTE],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, start_new_session=True)
            threading.Thread(target=self._feed, args=(self._proc,), daemon=True).start()
            self._tone_time = self.tone_result = self.mic_levels = None       # a check ends with its connection
            self._lost_history.clear()                   # a new reader counts from zero
            for line in self._proc.stdout:
                self._on_line(line)
            code = self._proc.wait()
            if not self._closed:
                self._status = "OFFLINE"
                self.state = {}
                print(f"robot link down (exit {code}), retrying", flush=True)
                self._wake.wait(RETRY_S)

    def _feed(self, proc):
        """Send the reader, then heartbeats until closed; closing stdin makes it exit."""
        try:
            proc.stdin.write(json.dumps((ROOT / "robot_reader.py").read_text()) + "\n")
            while not self._closed and proc.poll() is None:
                proc.stdin.write(" ".join(["on" if self._can_ok else "off", *self._wanted()]) + "\n")
                proc.stdin.flush()
                self._beat.wait(BEAT_S)
                self._beat.clear()
            proc.stdin.close()
        except OSError:
            pass                         # connection lost: _run notices

    def _on_line(self, line):
        try:
            state = json.loads(line)
            if "camera" in state:
                if state["camera"] in self.cameras:              # not a late one, already closed
                    self.images[state["camera"]] = (state["width"], state["height"],
                                                    base64.b64decode(state["nv12"]), time.monotonic())
                return
            q = state["q"]
        except (ValueError, TypeError, KeyError):
            return                       # not ours (e.g. an SDK log line)
        if state["errors"] is not None:              # joint name -> what is wrong
            state["errors"] = {self.joints[i]: error_text(code) for i, code in state["errors"]}
        self._count_lost({self.joints[i]: n for i, n in state["lost_reads"]})
        if state.get("can"):                         # joint name -> MOTOR_VALUES, None for a lost motor
            state["can"] = {self.joints[i]: v and dict(zip(MOTOR_VALUES, v)) for i, v in enumerate(state["can"])}
        state["temp"] = state["temp"] and {self.joints[i]: t for i, t in enumerate(state["temp"])}
        for field in ("version", "errors"):          # the panel only has room for a summary
            if state.get(field) != self.state.get(field) and state.get(field) is not None:
                value = state[field]
                if field == "errors":
                    value = ", ".join(f"{j} ({what})" for j, what in value.items())
                print(f"robot {field}: {value or 'none'}", flush=True)
        for name, seen in (state.get("cameras") or {}).items():
            if seen and seen != self._cameras_seen.get(name, "ok"):
                print(f"robot {name} camera: {seen}", flush=True)
            self._cameras_seen[name] = seen or self._cameras_seen.get(name, "ok")
        self.mic_levels = (state["mic"], time.monotonic()) if self.mic and state.get("mic") else None
        tone = state.get("tone")
        if tone and self._tone_time is not None and tone["id"] == self._tone:
            self.tone_result, self._tone_time = tone, None
        self.state = state
        source = "LIVE"
        if q is None and state.get("can"):
            serial = self.linkages.to_serial({j: v and v["angle"] for j, v in state["can"].items()})
            q, source = [serial[self.joints[i]] for i in range(len(serial))], "LIVE CAN"
        if q is None:
            self._status = "NO DATA"
        elif len(q) == len(self.joints):
            # A lost motor (null) keeps its last angle.
            self.pose = self.pose | {self.joints[i]: v for i, v in enumerate(q) if v is not None}
            self.lost = {self.joints[i] for i, v in enumerate(q) if v is None}
            self._rx = time.monotonic()
            self._status = source

    def _count_lost(self, counts):
        now = time.monotonic()
        if not self._lost_history or now - self._lost_time >= 1.0:
            self._lost_history.append(counts)
            self._lost_time = now
        before = self._lost_history[0]
        self.lost_reads = {j: (n, n - before.get(j, 0)) for j, n in counts.items()}

    def _wanted(self):
        """What the reader has to send besides the state."""
        return [*self.cameras, *["mic"] * self.mic, *[f"tone:{self._tone}"] * self.checking_speaker]

    def show_mic(self, on: bool):
        self.mic = on
        self.mic_levels = None
        self._beat.set()

    def check_speaker(self):
        """Have the robot play two notes and listen to them; the answer goes in tone_result."""
        if not self.checking_speaker:
            self._tone, self._tone_time, self.tone_result = self._tone + 1, time.monotonic(), None
            self._beat.set()

    @property
    def checking_speaker(self) -> bool:
        return self._tone_time is not None and time.monotonic() - self._tone_time < TONE_S

    @property
    def speaker_verdict(self):
        """(whether the notes were heard, short text) of the last check, None if there is none."""
        if self._tone_time is not None:                  # still checking, or it never answered
            return None if self.checking_speaker else (False, "NO ANSWER")
        result = self.tone_result
        if not result:
            return None
        heard = result["heard"]
        if any(heard):
            return True, "HEARD" if all(heard) else f"{sum(heard)} OF {len(heard)} MICS"
        return False, ("CHECK FAILED" if result["error"] else "MUTED" if result["mute"] else
                       "VOLUME IS 0" if not result["volume"] else "NOT HEARD")

    def audio_fault(self, device):
        """What is wrong with "speaker" or "mic", None if it is there or unknown."""
        seen = (self.state.get("audio") or {}).get(device)
        return None if seen in (None, "ok") else seen

    def camera_fault(self, name):
        """What is wrong with a camera of the robot, None if it is fine or unknown."""
        seen = (self.state.get("cameras") or {}).get(name)
        return None if seen in (None, "ok") else seen

    def show_camera(self, name, on: bool):
        """Start or stop receiving the images of a camera."""
        self.cameras = self.cameras | {name} if on else self.cameras - {name}
        if not on:
            self.images.pop(name, None)
        self._beat.set()

    def set_motion(self, on: bool):
        """Boot or kill the motion container, in the background. Never retried."""
        if not self.motion_busy:
            self.motion_busy = "BOOTING..." if on else "KILLING..."
            threading.Thread(target=self._set_motion, args=(on,), daemon=True).start()

    def _set_motion(self, on):
        verb, end = "boot" if on else "kill", time.monotonic() + MOTION_S
        try:
            if on and not self._leave_can():
                print("motion: boot not sent, the reader did not leave the CAN", flush=True)
                return
            print(f"motion: {verb} sent", flush=True)
            done = subprocess.run([str(ROOT / "robot_ssh.sh"), MOTION.format(verb)], stdin=subprocess.DEVNULL,
                                  capture_output=True, text=True, timeout=MOTION_S, start_new_session=True)
            if done.returncode:
                print(f"motion: {verb} failed (exit {done.returncode}): {(done.stderr or done.stdout).strip()}",
                      flush=True)
                return
            while self.state.get("motion") is not on:       # wait to see it on the robot
                if self._closed or time.monotonic() > end:
                    print(f"motion: {verb} accepted, but the robot does not show it", flush=True)
                    return
                time.sleep(0.2)
            print(f"motion: {'on' if on else 'off'}", flush=True)
        except (OSError, subprocess.SubprocessError) as exc:
            print(f"motion: {verb} failed: {exc}", flush=True)
        finally:
            self._can_ok = True          # the reader still checks that motion is stopped
            self.motion_busy = None

    def _leave_can(self) -> bool:
        """Get the reader off the CAN; True once it says so."""
        self._can_ok, end = False, time.monotonic() + CAN_OFF_S
        while time.monotonic() < end and not self._closed:
            if self.state.get("can_off"):
                return True
            time.sleep(0.05)
        return False

    def close(self):
        """Let the reader clean up and exit on the robot, then drop the connection."""
        self._closed = True
        self._wake.set()
        self._beat.set()
        self._thread.join(timeout=4.0)
        if self._thread.is_alive() and self._proc is not None:
            self._proc.terminate()
