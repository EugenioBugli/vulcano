"""Runs ON the robot (robot_link.py pipes it over SSH; nothing is installed).

Listens to the joint state and prints it at RATE Hz, one JSON list per line:
angles in rad, in SDK order (`index` in channels.yaml), null for a motor the
robot reports as lost. Prints `null` alone while there is no recent state.
It only subscribes: nothing is ever sent to the robot.
"""

import json
import os
import sys
import time

sys.path.append("/opt/booster/python3/site-packages")
import booster_robotics_sdk_python as br  # noqa: E402

RATE = 50.0
STALE_S = 0.5

latest = (None, 0.0)      # (message angles, arrival time), replaced as a whole


def on_state(msg):
    global latest
    latest = ([None if m.lost else round(float(m.q), 5) for m in msg.motor_state_serial], time.monotonic())


br.ChannelFactory.Instance().Init(0, "127.0.0.1")
sub = br.B1LowStateSubscriber(on_state)
sub.InitChannel()
try:
    while True:
        q, t = latest
        print(json.dumps(q if time.monotonic() - t < STALE_S else None), flush=True)
        time.sleep(1.0 / RATE)
except OSError:           # the viewer went away
    os._exit(0)
