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
BEAT_S = 1.0         # robot_reader.py exits when these heartbeats stop


class RobotLink:
    """Runs robot_reader.py on the robot and keeps the last state it prints."""

    def __init__(self, joints: dict):
        self.joints = joints             # SDK index -> joint name
        self.pose = {}                   # joint name -> rad, last known
        self.state = {}                  # last line of robot_reader.py (fields listed there)
        self._status, self._rx = "CONNECTING", None
        self._proc, self._closed = None, False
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

    def close(self):
        """Let the reader clean up and exit on the robot, then drop the connection."""
        self._closed = True
        self._wake.set()
        self._thread.join(timeout=4.0)
        if self._thread.is_alive() and self._proc is not None:
            self._proc.terminate()
