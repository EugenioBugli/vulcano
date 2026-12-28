"""Live joint angles of the robot, read over SSH in a background thread."""

import json
import subprocess
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STALE_S = 1.0        # angles older than this are not "live"
RETRY_S = 2.0        # pause before reconnecting


class RobotLink:
    """Runs robot_reader.py on the robot and keeps the last angles it prints."""

    def __init__(self, joints: dict):
        self.joints = joints             # SDK index -> joint name
        self.pose = {}                   # joint name -> rad, last known
        self._status, self._rx = "CONNECTING", None
        self._proc, self._closed = None, False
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
            with open(ROOT / "robot_reader.py") as script:
                self._proc = subprocess.Popen(
                    [str(ROOT / "robot_ssh.sh"), "exec python3 -u -"],
                    stdin=script, stdout=subprocess.PIPE, text=True, start_new_session=True)
            if self._closed:             # closed while starting
                self._proc.terminate()
            for line in self._proc.stdout:
                self._on_line(line)
            code = self._proc.wait()
            if not self._closed:
                self._status = "OFFLINE"
                print(f"robot link down (exit {code}), retrying", flush=True)
                time.sleep(RETRY_S)

    def _on_line(self, line):
        try:
            q = json.loads(line)
        except ValueError:
            return                       # not ours (e.g. an SDK log line)
        if q is None:
            self._status = "NO DATA"
        elif isinstance(q, list) and len(q) == len(self.joints):
            # A lost motor (null) keeps its last angle.
            self.pose = self.pose | {self.joints[i]: v for i, v in enumerate(q) if v is not None}
            self._rx = time.monotonic()
            self._status = "LIVE"

    def close(self):
        self._closed = True
        if self._proc is not None:
            self._proc.terminate()
        self._thread.join(timeout=2.0)
