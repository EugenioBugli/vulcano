"""Runs ON the robot (export_logs.py pipes it over SSH; nothing is installed).

Writes to stdout a tar of what the robot has logged: the files under LOGS touched
in the last `hours`, the configuration, and info.txt with the present state. It
only reads: no file is written on the robot. Of a big file it takes the last
`file_mb`. It is slowed down on purpose, the control loop may be running.
"""

import glob
import io
import json
import os
import subprocess
import sys
import tarfile
import time

args = json.loads(sys.stdin.readline())
LOGS = ("/var/log/booster", "/var/log/booster_agent", "/var/log/syslog", "/var/log/kern.log", "/var/log/dmesg",
        "/var/log/dmesg.0", os.path.expanduser("~/.ros/log"))
CONFIG = ("/opt/booster/version.txt", "/opt/booster/robot_info.txt", *glob.glob("/opt/booster/configs/*.yaml"))
# What logs do not say. Crash dumps are only listed: binary, huge, readable by root only.
COMMANDS = ("uptime", "ls -l --time-style=full-iso /var/crash", "ps -eo pid,lstart,psr,ni,pcpu,pmem,args --sort=-pcpu",
            "ip -s link", "df -h", "free -m", "systemctl --failed --no-pager")

started = time.time()
out = tarfile.open(fileobj=sys.stdout.buffer, mode="w|")
notes = []


class Slow(io.BytesIO):
    """Data handed out at `mb_per_s`, evenly, not in bursts."""

    def read(self, size=-1):
        data = super().read(size)
        time.sleep(len(data) / (args["mb_per_s"] * 1e6))
        return data


def add(name, data, mtime):
    info = tarfile.TarInfo(name.lstrip("/"))
    info.size, info.mtime = len(data), mtime
    out.addfile(info, Slow(data))


def add_file(path):
    try:
        with open(path, "rb") as f:
            stat, limit = os.fstat(f.fileno()), int(args["file_mb"] * 1e6)
            if stat.st_size > limit:
                f.seek(-limit, os.SEEK_END)
                f.readline()                         # start at a whole line
                notes.append(f"only the last {args['file_mb']} MB of {stat.st_size / 1e6:.0f}: {path}")
            data = f.read(limit)
    except OSError as exc:
        notes.append(f"skipped: {exc}")
    else:
        add(path, data, stat.st_mtime)


def recent(root):
    paths = [root] if os.path.isfile(root) else [os.path.join(d, n) for d, _, names in os.walk(root) for n in names]
    for path in sorted(paths):
        try:
            if os.path.isfile(path) and not os.path.islink(path) \
                    and os.path.getmtime(path) > started - args["hours"] * 3600:
                yield path
        except OSError:                              # removed meanwhile
            continue


def output(command):
    try:
        done = subprocess.run(command.split(), stdin=subprocess.DEVNULL, capture_output=True, text=True,
                              errors="replace", timeout=10)
        return done.stdout + done.stderr
    except (OSError, subprocess.SubprocessError) as exc:
        return f"{exc}\n"


state = "\n".join(f"$ {command}\n{output(command)}" for command in COMMANDS)      # first: as close as possible to now
for path in CONFIG:
    add_file(path)
for root in LOGS:
    for path in recent(root):
        add_file(path)
add("info.txt", (state + "\n$ notes\n" + "\n".join(notes) + "\n").encode(), started)
add("clock.txt", f"{started} {time.strftime('%z', time.localtime(started))}\n".encode(), started)
out.close()
sys.stdout.flush()
