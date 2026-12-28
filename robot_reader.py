"""Runs ON the robot (robot_link.py pipes it over SSH; nothing is installed).

Prints the robot state at RATE Hz, one JSON object per line. A value is null
while unknown or no longer being received:

    q        joint angles in rad, SDK order (`index` in channels.yaml),
             null for a motor the robot reports as lost
    battery  charge in %
    mode     robot mode (DAMPING, PREPARE, WALKING...)
    motion   whether the motion process is running
    errors   SDK indices of the motors the robot reports as lost
    temp     motor temperatures in deg C, SDK order
    wifi     network name, "" when not connected
    uptime   seconds since the robot booted
    version  last version installed (last entry of version.txt)

It uses the Booster SDK only, the way t2_joint_cal does: no ROS node.
It only subscribes: nothing is ever sent to the robot. The viewer writes a line
on stdin every second; when they stop (viewer closed or crashed, cable pulled)
it cleans up and exits, so that nothing stays behind on the robot.
"""

import glob
import json
import os
import subprocess
import sys
import threading
import time

sys.path.append("/opt/booster/python3/site-packages")
import booster_robotics_sdk_python as br  # noqa: E402

RATE = 50.0
VERSION_FILE = "/opt/booster/version.txt"
ORPHAN_S = 5.0                                         # s without the viewer, then exit
SYSTEM_S = 2.0                                         # period of the wifi/motion/uptime checks
# Seconds without news after which a value is dropped.
MAX_AGE = {"q": 0.5, "battery": 10.0, "mode": 3.0, "motion": 8.0, "errors": 2.0, "temp": 2.0,
           "wifi": 8.0, "uptime": 8.0}

latest = {}      # field -> (value, arrival time)
viewer_seen = time.monotonic()


def watch_viewer():
    global viewer_seen
    for _ in sys.stdin:
        viewer_seen = time.monotonic()
    viewer_seen = float("-inf")      # stdin closed: exit now


def store(field, value):
    latest[field] = (value, time.monotonic())


def current(field):
    value, t = latest.get(field, (None, 0.0))
    return value if time.monotonic() - t < MAX_AGE[field] else None


def installed_version():
    try:
        with open(VERSION_FILE) as f:
            found = [line.split(":", 1)[1].strip() for line in f if line.startswith("Version:")]
    except OSError:
        return None
    return found[-1] if found else None


def wifi_name():
    """SSID, "" when there is no Wi-Fi link, None without a Wi-Fi card."""
    cards = glob.glob("/sys/class/net/*/wireless")
    if not cards:
        return None
    for card in cards:
        with open(os.path.join(os.path.dirname(card), "operstate")) as f:
            if f.read().strip() == "up":
                return subprocess.run(["iwgetid", "-r"], capture_output=True, text=True, timeout=2).stdout.strip()
    return ""


def motion_running():
    """True if the motion process exists."""
    for path in glob.glob("/proc/[0-9]*/comm"):
        try:
            with open(path) as f:
                if f.read().strip() == "motion":
                    return True
        except OSError:              # the process ended meanwhile
            continue
    return False


def poll_system():
    while True:
        for field, read in (("wifi", wifi_name), ("motion", motion_running),
                            ("uptime", lambda: int(time.clock_gettime(time.CLOCK_BOOTTIME)))):
            try:
                store(field, read())
            except (OSError, subprocess.SubprocessError):
                pass                 # the old value expires
        time.sleep(SYSTEM_S)


def on_state(msg):
    store("q", [None if m.lost else round(float(m.q), 5) for m in msg.motor_state_serial])
    # Temperature is only filled in here, one entry per physical motor, same order.
    store("temp", [int(m.temperature) for m in msg.motor_state_parallel])
    store("errors", [i for i, m in enumerate(msg.motor_state_parallel) if m.lost])


br.ChannelFactory.Instance().Init(0, "127.0.0.1")
joints = br.B1LowStateSubscriber(on_state)
joints.InitChannel()
battery = br.B1BatteryStateSubscriber(lambda msg: store("battery", round(float(msg.soc), 1)))
battery.InitChannel()
mode = br.B1RobotStatesSubscriber(
    lambda msg: store("mode", br.RobotMode(int(msg.current_mode)).name.removeprefix("k").upper()))
mode.InitChannel()
threading.Thread(target=poll_system, daemon=True).start()
threading.Thread(target=watch_viewer, daemon=True).start()
version = installed_version()
try:
    while time.monotonic() - viewer_seen < ORPHAN_S:
        print(json.dumps({"version": version, **{f: current(f) for f in MAX_AGE}}), flush=True)
        time.sleep(1.0 / RATE)
except OSError:           # the viewer went away
    pass
# Close everything explicitly: DDS leaves shared-memory files behind otherwise.
joints.CloseChannel()
battery.CloseChannel()
mode.CloseChannel()
os._exit(0)
