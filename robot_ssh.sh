#!/usr/bin/env bash
# SSH to the T2.
#   ./robot_ssh.sh              interactive shell
#   ./robot_ssh.sh CMD...       run one command
# Override with ROBOT_IP / ROBOT_PASSWORD.
set -euo pipefail

export SSHPASS="${ROBOT_PASSWORD:-123456}"
exec sshpass -e ssh \
  -o StrictHostKeyChecking=accept-new \
  -o PubkeyAuthentication=no \
  -o ConnectTimeout=8 \
  -o ServerAliveInterval=5 \
  "booster@${ROBOT_IP:-192.168.10.102}" "$@"
