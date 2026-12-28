"""Runs ON the robot (robot_link.py pipes it over SSH; nothing is installed).

Prints the robot state at RATE Hz, one JSON object per line. A value is null
while unknown or no longer being received:

    q        joint angles in rad, SDK order (`index` in channels.yaml),
             null for a motor the robot reports as lost; only while motion runs
    can      what each motor answers, SDK order, only while motion is stopped:
             [angle rad, velocity rad/s, torque Nm, motor deg C, MOS deg C,
             error code], null for a motor that does not answer. For ankles and
             waist the angle is the one of the motor, not pitch/roll
    can_off  true once the CAN is released after an "off" (see below)
    battery  charge in %
    mode     robot mode (DAMPING, PREPARE, WALKING...)
    motion   whether the motion process is running
    errors   [SDK index, error code] of the motors with an error, code null for
             a lost motor
    lost_reads  [SDK index, count] of the motors that missed a read since the
             reader started. While motion runs they come from the log of the
             device gateway: the SDK does not flag single misses (2 ms)
    temp     motor temperatures in deg C, SDK order
    wifi     network name, "" when not connected
    uptime   seconds since the robot booted
    version  last version installed (last entry of version.txt)

While the viewer shows a camera there is also a line per image, CAMERA_RATE a
second: {"camera": name, "width", "height", "nv12": base64}. They are the images
Booster publishes anyway, forwarded as they are; when not shown, not received.

It uses the Booster SDK only, the way t2_joint_cal does: no ROS node.
While motion runs it only subscribes: nothing is sent to the robot. Once motion
and the device gateway are gone it asks each motor for its position, one at a
time, with the read-only query of t2_joint_cal: never enable, torque or zero.

The viewer writes a line on stdin every second: "on", or "off" to keep it away
from the CAN (before motion is booted), then the cameras it shows, if any. When
the lines stop (viewer closed or crashed, cable pulled) it cleans up and exits,
so that nothing stays behind on the robot.
"""

import base64
import glob
import json
import os
import socket
import struct
import subprocess
import sys
import threading
import time

import yaml

sys.path.append("/opt/booster/python3/site-packages")
import booster_robotics_sdk_python as br  # noqa: E402

RATE = 50.0
VERSION_FILE = "/opt/booster/version.txt"
GATEWAY_LOGS = "/var/log/booster/[0-9]*/device_gateway/device_gateway.log"     # one per boot
CONFIG_FILE = "/opt/booster/configs/robot_config.yaml"
# Motor hubs: UDP boards with 8 CAN channels each. Numbers and formats from t2_joint_cal.
HUBS, HUB_PORT = ("192.168.13.200", "192.168.13.201"), 0x6864
HUB_HEADER, CAN_HEADER = "<HBBBBH", "<BBHI"
QUERY = bytes((0xE0, 0x01))                            # "report your position"
QUERY_GAP_S, REPLY_S = 0.002, 0.003                    # between two queries / wait for a reply
CAN_USERS = {"motion", "device_gateway", "robot_core"}      # while one is alive, stay off the CAN
CAN_LOST_S = 0.5                                       # a motor silent for this long is lost
CAMERAS = {"head": "rt/boostercamera/head/rgb", "waist": "rt/boostercamera/waist/rgb"}
CAMERA_RATE = 15.0                                     # images per second passed on, of the 60 published
ORPHAN_S = 5.0                                         # s without the viewer, then exit
SYSTEM_S = 2.0                                         # period of the wifi/motion/uptime checks
# Seconds without news after which a value is dropped.
MAX_AGE = {"q": 0.5, "battery": 10.0, "mode": 3.0, "motion": 8.0, "errors": 2.0, "temp": 2.0,
           "wifi": 8.0, "uptime": 8.0, "can": 0.5}

lost_reads = {}  # SDK index -> reads missed so far
latest = {}      # field -> (value, arrival time)
viewer_seen = time.monotonic()
can_allowed, can_socket = False, None
shown = set()    # cameras the viewer shows
images = {}      # camera -> last image not yet sent


def count_lost(i):
    lost_reads[i] = lost_reads.get(i, 0) + 1


def watch_viewer():
    global viewer_seen, can_allowed, shown
    for line in sys.stdin:
        viewer_seen = time.monotonic()
        word, *cameras = line.split() or [""]
        can_allowed, shown = word == "on", CAMERAS.keys() & cameras
    can_allowed = False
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


def running(names):
    """Whether a process with one of these names exists."""
    for path in glob.glob("/proc/[0-9]*/comm"):
        try:
            with open(path) as f:
                if f.read().strip() in names:
                    return True
        except OSError:              # the process ended meanwhile
            continue
    return False


def motor_list():
    """Configuration of every motor, in SDK order."""
    with open(CONFIG_FILE) as f:
        return yaml.safe_load(f)["joint_config"]["joints"]


def query_packet(channel, can_id):
    frame = struct.pack(CAN_HEADER, channel % 8, 0, len(QUERY), can_id << 18) + QUERY
    return struct.pack(HUB_HEADER, HUB_PORT, 2, 0, 0, 0, 0) + frame + bytes(-len(frame) & 3)


def parse_reply(packet, channel, can_id):
    """The 8 data bytes if the packet holds the reply of this motor, else None."""
    if len(packet) < 8:
        return None
    magic, kind, *_, length = struct.unpack_from(HUB_HEADER, packet)
    if (magic, kind) != (HUB_PORT, 2) or len(packet) != 8 + length:
        return None
    pos = 8
    while pos + 8 <= len(packet):
        port, status, flags, word = struct.unpack_from(CAN_HEADER, packet, pos)
        if status & 0x0F:                            # a bus error report: 4 bytes, no data
            pos += 4
            continue
        size = (0, 1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 20, 24, 32, 48, 64)[flags & 0x0F]
        data = packet[pos + 8:pos + 8 + size]
        if port == channel % 8 and word >> 30 & 1 == 0 and (word & 0x1FFFFFFF) >> 18 == can_id \
                and len(data) >= 8 and data[0] >> 5 == 1:             # type 1: position feedback
            return data[:8]
        pos += 8 + (size + 3 & ~3)
    return None


def decode(data, motor):
    """The `can` entry of a motor from its 8 bytes (layout in info.md):
    type:3 error:5 | angle:16 | velocity:12 torque:12 | motor temp:8 | MOS temp:8."""
    span = lambda raw, bits, limit: (raw / (2 ** bits - 1) - 0.5) * 2 * limit
    sign = motor["direction"]
    torque = (data[4] & 0x0F) << 8 | data[5]
    return [round(sign * span(data[1] << 8 | data[2], 16, 12.5), 5),
            round(sign * span(data[3] << 4 | data[4] >> 4, 12, 18.0) * motor["fb_vel_per_cnt"], 3),
            # Stopped motors send 0, which would be full negative torque: no measure.
            round(sign * span(torque, 12, 30.0) * motor["fb_torque_per_cnt"], 2) if torque else None,
            data[6] - 50, data[7] - 50, data[0] & 0x1F]


def ask(sock, channel, can_id):
    """Query one motor; None if it does not answer in time."""
    hub = HUBS[channel // 8]
    sock.setblocking(False)
    try:
        while True:                                  # drop late replies to older queries
            sock.recv(2048)
    except BlockingIOError:
        pass
    sock.sendto(query_packet(channel, can_id), (hub, HUB_PORT))
    end = time.monotonic() + REPLY_S
    while (left := end - time.monotonic()) > 0:
        sock.settimeout(left)
        try:
            packet, sender = sock.recvfrom(2048)
        except TimeoutError:
            return None
        reply = parse_reply(packet, channel, can_id) if sender[0] == hub else None
        if reply:
            return reply
    return None


def read_can():
    """Poll the motors, only while nobody else is using the CAN."""
    global can_socket
    motors, seen, free_checks, checked = motor_list(), {}, 0, 0.0
    while True:
        if can_allowed and time.monotonic() - checked > 0.5:
            free_checks = 0 if running(CAN_USERS) else free_checks + 1
            checked = time.monotonic()
        if not can_allowed or free_checks < 2:       # free twice in a row, not in the middle of a restart
            if not can_allowed:
                free_checks = 0
            if can_socket:
                can_socket.close()
                can_socket = None
            seen.clear()
            warm = False
            time.sleep(0.1)
            continue
        try:
            can_socket = can_socket or socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            for i, motor in enumerate(motors):
                if not can_allowed:
                    break
                started = time.monotonic()
                reply = ask(can_socket, motor["can_channel"], motor["can_id"])
                if reply:
                    seen[i] = (decode(reply, motor), time.monotonic())
                elif warm:
                    count_lost(i)
                time.sleep(max(0.0, started + QUERY_GAP_S - time.monotonic()))
        except OSError as exc:
            print(f"CAN: {exc}", file=sys.stderr, flush=True)
            time.sleep(1.0)
            continue
        if not warm:                                 # the first scan may miss some: hubs not reached yet
            warm = True
            continue
        now = time.monotonic()
        values = [seen[i][0] if i in seen and now - seen[i][1] < CAN_LOST_S else None for i in range(len(motors))]
        if any(values) and can_allowed:
            store("can", values)
            store("temp", [v and v[3] for v in values])
            store("errors", [[i, v and v[5]] for i, v in enumerate(values) if v is None or v[5]])


def follow_log():
    """Count the reads the gateway reports as failed: only lines written from now on."""
    index = {m["motor_name"]: i for i, m in enumerate(motor_list())}
    log, path, rest, first = None, None, "", True
    while True:
        try:
            newest = max(glob.glob(GATEWAY_LOGS), key=os.path.getmtime, default=None)
            if newest != path:
                if log:
                    log.close()
                log, path, rest = open(newest, errors="replace"), newest, ""
                if first:
                    log.seek(0, os.SEEK_END)
            first = False
            *lines, rest = (rest + (log.read() if log else "")).split("\n")
            for line in lines:
                if "Read joint failed" in line:
                    for name in line.rpartition("joints =")[2].replace(",", " ").split():
                        if name in index:
                            count_lost(index[name])
        except OSError as exc:
            print(f"gateway log: {exc}", file=sys.stderr, flush=True)
            time.sleep(5.0)
        time.sleep(1.0)


def poll_system():
    while True:
        for field, read in (("wifi", wifi_name), ("motion", lambda: running({"motion"})),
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
    store("errors", [[i, None] for i, m in enumerate(msg.motor_state_parallel) if m.lost])


def open_camera(name):
    """Receive the images of a camera; the ones over CAMERA_RATE are dropped unread."""
    due = 0.0

    def on_image(msg):
        nonlocal due
        now = time.monotonic()
        if now >= due and msg.encoding == "nv12":
            due = max(due + 1.0 / CAMERA_RATE, now - 1.0 / CAMERA_RATE)
            images[name] = {"camera": name, "width": msg.width, "height": msg.height,
                            "nv12": base64.b64encode(bytes(msg.data)).decode()}

    channel = br.ImageSubscriber(on_image, CAMERAS[name])
    channel.InitChannel()
    return channel


br.ChannelFactory.Instance().Init(0, "127.0.0.1")
joints = br.B1LowStateSubscriber(on_state)
joints.InitChannel()
battery = br.B1BatteryStateSubscriber(lambda msg: store("battery", round(float(msg.soc), 1)))
battery.InitChannel()
mode = br.B1RobotStatesSubscriber(
    lambda msg: store("mode", br.RobotMode(int(msg.current_mode)).name.removeprefix("k").upper()))
mode.InitChannel()
threading.Thread(target=poll_system, daemon=True).start()
threading.Thread(target=read_can, daemon=True).start()
threading.Thread(target=follow_log, daemon=True).start()
threading.Thread(target=watch_viewer, daemon=True).start()
version = installed_version()
cameras = {}     # name -> open channel
try:
    while time.monotonic() - viewer_seen < ORPHAN_S:
        print(json.dumps({"version": version, "can_off": not can_allowed and can_socket is None,
                          "lost_reads": list(lost_reads.items()),
                          **{f: current(f) for f in MAX_AGE}}), flush=True)
        for name in shown - cameras.keys():
            cameras[name] = open_camera(name)
        for name in cameras.keys() - shown:
            cameras.pop(name).CloseChannel()
            images.pop(name, None)
        for name in list(images):
            print(json.dumps(images.pop(name)), flush=True)
        time.sleep(1.0 / RATE)
except OSError:           # the viewer went away
    pass
can_allowed = False
# Close everything explicitly: DDS leaves shared-memory files behind otherwise.
for camera in cameras.values():
    camera.CloseChannel()
joints.CloseChannel()
battery.CloseChannel()
mode.CloseChannel()
os._exit(0)
