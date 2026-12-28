"""Live state of the robot, read over SSH in a background thread."""

import json
import subprocess
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STALE_S = 1.0        # angles older than this are not "live"
RETRY_S = 2.0        # pause before reconnecting
# Everything stays on CPUs 10-13 at the lowest priority: 4-7 run the control loop,
# 8 serves the network of the motors (enP2p1s0), 0-3 the rest of the robot software.
REMOTE = ("taskset -pc 10-13 $$ >/dev/null; renice -n 19 $$ >/dev/null; "
          "exec python3 -u -c 'import sys, json; exec(json.loads(sys.stdin.readline()))' vulcano_reader")
MOTION = "source /opt/booster/env/activate && bdb container {} motion"
MOTION_S = 60.0      # give up waiting for motion to stop/start after this
BEAT_S = 1.0         # robot_reader.py exits when these heartbeats stop


class RobotLink:
    """Runs robot_reader.py on the robot and keeps the last state it prints."""

    def __init__(self, joints: dict):
        self.joints = joints             # SDK index -> joint name
        self.pose = {}                   # joint name -> rad, last known
        self.state = {}                  # last line of robot_reader.py (fields listed there)
        self._status, self._rx = "CONNECTING", None
        self._proc, self._closed = None, False
        self.motion_busy = None          # "KILLING..." / "BOOTING..." while set_motion works
        self._wake = threading.Event()   # set on close, to stop waiting
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    @property
    def status(self) -> str:
        """LIVE, NO DATA (connected, but no joint state), CONNECTING or OFFLINE."""
        if self._status == "LIVE" and time.monotonic() - self._rx > STALE_S:
            return "NO DATA"
        return self._status

    def _run(self):
        while not self._closed:
            self._proc = subprocess.Popen(
                [str(ROOT / "robot_ssh.sh"), REMOTE],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, start_new_session=True)
            threading.Thread(target=self._feed, args=(self._proc,), daemon=True).start()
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
                proc.stdin.write("\n")
                proc.stdin.flush()
                self._wake.wait(BEAT_S)
            proc.stdin.close()
        except OSError:
            pass                         # connection lost: _run notices

    def _on_line(self, line):
        try:
            state = json.loads(line)
            q = state["q"]
        except (ValueError, TypeError, KeyError):
            return                       # not ours (e.g. an SDK log line)
        state["errors"] = state["errors"] and [self.joints[i] for i in state["errors"]]
        state["temp"] = state["temp"] and {self.joints[i]: t for i, t in enumerate(state["temp"])}
        for field in ("version", "errors"):          # the panel only has room for a summary
            if state.get(field) != self.state.get(field) and state.get(field) is not None:
                print(f"robot {field}: {state[field] or 'none'}", flush=True)
        self.state = state
        if q is None:
            self._status = "NO DATA"
        elif len(q) == len(self.joints):
            # A lost motor (null) keeps its last angle.
            self.pose = self.pose | {self.joints[i]: v for i, v in enumerate(q) if v is not None}
            self._rx = time.monotonic()
            self._status = "LIVE"

    def set_motion(self, on: bool):
        """Boot or kill the motion container, in the background. Never retried."""
        if not self.motion_busy:
            self.motion_busy = "BOOTING..." if on else "KILLING..."
            threading.Thread(target=self._set_motion, args=(on,), daemon=True).start()

    def _set_motion(self, on):
        verb, end = "boot" if on else "kill", time.monotonic() + MOTION_S
        print(f"motion: {verb} sent", flush=True)
        try:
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
            self.motion_busy = None

    def close(self):
        """Let the reader clean up and exit on the robot, then drop the connection."""
        self._closed = True
        self._wake.set()
        self._thread.join(timeout=4.0)
        if self._thread.is_alive() and self._proc is not None:
            self._proc.terminate()
