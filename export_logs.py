"""Copy the logs of the robot to exports/<date>/ on this PC, with a summary.

    python export_logs.py       same as the EXPORT LOG button of the viewer
"""

import json
import re
import subprocess
import sys
import tarfile
import threading
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXPORTS = ROOT / "exports"
# What to take: files touched in the last `hours`, at most the last `file_mb` of each.
LIMITS = {"hours": 48, "file_mb": 50, "mb_per_s": 8}
# Away from the CPUs of the control loop and of the motor network, see robot_link.py.
REMOTE = ("ulimit -c 0; taskset -pc 10-13 $$ >/dev/null; renice -n 19 $$ >/dev/null; ionice -c3 -p $$; "
          "exec python3 -u -c 'import sys, json; exec(json.loads(sys.stdin.readline()))' vulcano_export")
RESULT_S = 6.0       # how long the outcome stays on the button

STAMP = re.compile(r"\[(\d\d-\d\d \d\d:\d\d):(\d\d\.\d+)\] \[(\w+)\]")
LOST = re.compile(r"Read joint failed: can chan = (\d+).*joints = (.*)")
ORIGIN = re.compile(r"^.*?\] \[\w+\] (?:\[T-\d+\] )?")      # time, level and thread in front of a message
OVERRUN = re.compile(r"\[Duration timeout\] name:(\S+) time:([\d.]+)")


class LogExport:
    """One export at a time, in the background."""

    def __init__(self):
        self.text = None                 # progress or outcome, None when idle
        self._until, self._received = 0.0, 0
        self._proc, self._thread, self._closed = None, None, False

    @property
    def label(self):
        """Short text for the button, None when there is nothing to say."""
        busy = self._thread is not None and self._thread.is_alive()
        return self.text if busy or time.monotonic() < self._until else None

    def start(self):
        if self._thread is None or not self._thread.is_alive():
            self.text, self._received = "0 MB...", 0
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()

    def _run(self):
        try:
            folder = self.export()
            self.text = "SAVED"
            print(f"logs saved: {folder}\n  start from {folder / 'summary.txt'}", flush=True)
        except (OSError, ValueError, tarfile.TarError, subprocess.SubprocessError) as exc:
            self.text = "FAILED"
            if not self._closed:
                print(f"log export failed: {exc}", flush=True)
        self._until = time.monotonic() + RESULT_S

    def export(self) -> Path:
        now = datetime.now().astimezone()
        final = EXPORTS / now.strftime("%Y-%m-%d_%H-%M-%S")
        folder = final.with_name(final.name + "_incomplete")          # renamed once everything is there
        folder.mkdir(parents=True)
        print("exporting the logs of the robot...", flush=True)
        self._proc = subprocess.Popen([str(ROOT / "robot_ssh.sh"), REMOTE], stdin=subprocess.PIPE,
                                      stdout=subprocess.PIPE, start_new_session=True)
        try:
            script = json.dumps((ROOT / "robot_export.py").read_text())
            self._proc.stdin.write(f"{script}\n{json.dumps(LIMITS)}\n".encode())
            self._proc.stdin.close()
            try:
                with tarfile.open(fileobj=self, mode="r|") as tar:
                    tar.extractall(folder / "robot", filter="data")
            except tarfile.TarError as exc:
                raise OSError(f"the robot sent no complete archive ({exc}); ssh exit {self._proc.wait(10)}") from exc
            if self._proc.wait(timeout=10):
                raise OSError(f"ssh exit {self._proc.returncode}")
        finally:
            self._proc.kill()                        # the script on the robot ends with its output
        (folder / "summary.txt").write_text(summary(folder / "robot", now))
        folder.rename(final)
        return final

    def read(self, size):
        """The archive as it arrives, counted for the button."""
        data = self._proc.stdout.read(size)
        self._received += len(data)
        self.text = f"{self._received / 1e6:.0f} MB..."
        return data

    def close(self):
        self._closed = True
        if self._proc is not None and self._thread.is_alive():
            self._proc.kill()
            self._thread.join(timeout=2.0)


def summary(robot: Path, now: datetime) -> str:
    """What usually matters after something odd happened; times are those of the robot."""
    stamp, zone = (robot / "clock.txt").read_text().split()
    clock = datetime.fromtimestamp(float(stamp), datetime.strptime(zone, "%z").tzinfo)
    offset = clock.replace(tzinfo=None) - now.replace(tzinfo=None)
    sign, offset = ("+", offset) if offset >= timedelta(0) else ("-", -offset)
    files = [f for f in robot.rglob("*") if f.is_file()]
    info = (robot / "info.txt").read_text(errors="replace")
    lines = [f"Robot clock {clock:%Y-%m-%d %H:%M:%S}, PC clock {now:%Y-%m-%d %H:%M:%S}: "
             f"robot time = PC time {sign} {str(offset).split('.')[0]}. All times below are robot time.",
             f"{len(files)} files, {sum(f.stat().st_size for f in files) / 1e6:.0f} MB, "
             f"touched in the last {LIMITS['hours']} hours."]
    boots = sorted((d for d in (robot / "var/log/booster").glob("[0-9]*_[0-9]*") if d.is_dir()), reverse=True)
    for boot in boots:
        lines += ["", f"== Switched on {boot.name}"] + boot_summary(boot)
    crashes = [line.split(maxsplit=8) for line in info.splitlines() if " core." in line]
    lines += ["", f"== Crash dumps in /var/crash: {len(crashes)} (not copied; stopping motion may leave some too)"]
    lines += [f"  {c[5]} {c[6][:8]}  {c[8]}" for c in sorted(crashes, key=lambda c: c[5:7])[-20:] if len(c) == 9]
    lines += ["", "== Notes"] + ["  " + n for n in info.partition("$ notes\n")[2].splitlines() if n]
    return "\n".join(lines) + "\n"


def boot_summary(boot: Path) -> list:
    joints, minutes, overruns, bursts, burst = Counter(), Counter(), [], [], (0.0, "", set())
    errors = []                          # [log, second, message]
    for path in sorted(boot.rglob("*.log")):
        with open(path, errors="replace") as f:
            for line in f:
                found = STAMP.match(line)
                if not found:
                    continue
                minute, second, level = found.groups()
                if level in ("error", "critical", "fatal"):
                    text, at = ORIGIN.sub("", line).strip(), minute + second[:2]
                    if text.startswith("[:]") and errors and errors[-1][:2] == [path.stem, at]:
                        errors[-1][2] += " " + text[3:]              # one message over many lines
                    else:
                        errors.append([path.stem, at, text.removeprefix("[:]")])
                if lost := LOST.search(line):
                    names = lost[2].replace(",", " ").split()
                    joints.update(names)
                    minutes[minute] += len(names)
                    at = float(minute[-5:-3]) * 3600 + float(minute[-2:]) * 60 + float(second)
                    if at - burst[0] > 0.005 or not burst[1]:          # another control cycle
                        burst = (at, f"{minute}:{second[:6]}", set())
                        bursts.append(burst)
                    burst[2].add(lost[1])
                elif over := OVERRUN.search(line):
                    overruns.append((f"{minute}:{second[:6]}",
                                     f"{float(over[2]):7.1f} ms  {over[1]}  ({path.stem})"))
    wide = [(t, len(channels)) for _, t, channels in bursts if len(channels) >= 3]
    lines = [f"  Lost motor reads: {sum(joints.values())}"]
    lines += [f"    {n:6}  {joint}" for joint, n in joints.most_common(8)]
    if minutes:
        lines += ["    worst minutes: " + ", ".join(f"{m[-5:]} ({n})" for m, n in minutes.most_common(8))]
    lines += [f"  Reads lost on 3 or more CAN channels at once (all motors, normal at start): {len(wide)}"]
    lines += [f"    {t}  {n} channels" for t, n in wide[-10:]]
    lines += [f"  Late control cycles: {len(overruns)}"] + [f"    {t} {what}" for t, what in sorted(overruns)[-15:]]
    dumps = sorted((boot / "motion/rt_timeout_dumps").glob("*"))
    lines += [f"  Dumps of late cycles written by motion: {len(dumps)}"] + [f"    {d.name}" for d in dumps[-10:]]
    # The same message with other numbers is the same message.
    kinds = Counter((log, re.sub(r"\d+(\.\d+)?", "#", " ".join(text.split()))[:220]) for log, _, text in errors)
    lines += [f"  Errors: {len(errors)}"]
    lines += [f"    {n:6}  {log}: {text}" for (log, text), n in kinds.most_common(15)]
    return lines


if __name__ == "__main__":
    job = LogExport()
    job.start()
    job._thread.join()
    sys.exit(job.text != "SAVED")
