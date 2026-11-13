#!/bin/bash
# One-time host setup so that the g1_upperbody_ros2 container may run nodes at
# real-time priority (`chrt -r 20`, the bringup launches' rt_prefix).
#
# Needed only on a kernel with CONFIG_RT_GROUP_SCHED on cgroup v1, such as the
# G1's onboard Jetson. There every cgroup below the root has a real-time
# budget of 0, and the kernel refuses real-time priority to its processes,
# even to root in a privileged container. On any other kernel this script
# changes nothing and says so.
#
# What it does on such a host:
#   1. adds "cpu-rt-runtime": 950000 to /etc/docker/daemon.json (the budget of
#      Docker's parent cgroup; the old file is kept as daemon.json.bak),
#   2. restarts Docker, which stops the running containers,
#   3. writes G1_CPU_RT_RUNTIME=950000 into .env next to this script, which
#      docker-compose-jetson.yaml passes on as the container's own budget.
#
# Run it on the host, not in the container:
#   ./setup_host_rt.sh        asks before it restarts Docker
#   ./setup_host_rt.sh -y     does not ask
# Afterwards:
#   docker compose -f docker-compose-jetson.yaml up --build -d
#   docker exec g1_upperbody_ros2 chrt -r 20 true     # prints nothing if it works
set -euo pipefail

# Microseconds of real-time CPU per second and per core. The rest stays with
# normal tasks, so a runaway real-time node cannot starve joy_node, which
# carries the kill switch.
BUDGET_US=950000
DAEMON_JSON=/etc/docker/daemon.json
ENV_FILE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/.env"
ENV_KEY=G1_CPU_RT_RUNTIME

assume_yes=false
if [ "${1:-}" = "-y" ]; then
    assume_yes=true
fi

if [ -f /.dockerenv ]; then
    echo "Run this on the host, not inside a container." >&2
    exit 1
fi

SUDO=sudo
if [ "$(id -u)" = 0 ]; then
    SUDO=
fi

set_env_budget() {
    # $1 is the value, or empty to remove the key.
    if [ -f "$ENV_FILE" ]; then
        sed -i "/^${ENV_KEY}=/d" "$ENV_FILE"
    fi
    if [ -n "$1" ]; then
        echo "${ENV_KEY}=$1" >> "$ENV_FILE"
    fi
}

rt_file=
for candidate in /sys/fs/cgroup/cpu/cpu.rt_runtime_us \
                 /sys/fs/cgroup/cpu,cpuacct/cpu.rt_runtime_us; do
    if [ -e "$candidate" ]; then
        rt_file="$candidate"
        break
    fi
done

if [ -z "$rt_file" ]; then
    set_env_budget ""
    echo "This kernel has no real-time group scheduling (no cpu.rt_runtime_us in"
    echo "the cpu cgroup), so real-time priority needs no budget here."
    echo "Nothing was changed. Start the container as usual."
    exit 0
fi

echo "Real-time group scheduling found: $rt_file = $(cat "$rt_file")"

# Exit status of the helper: 0 changed, 10 already set, anything else failed.
status=0
$SUDO python3 - "$DAEMON_JSON" "$BUDGET_US" <<'PY' || status=$?
import json
import os
import shutil
import sys

path, budget = sys.argv[1], int(sys.argv[2])
config = {}
if os.path.exists(path) and os.path.getsize(path) > 0:
    with open(path) as handle:
        config = json.load(handle)
    if not isinstance(config, dict):
        sys.exit(f'{path} does not hold a JSON object')
if config.get('cpu-rt-runtime') == budget:
    sys.exit(10)
if os.path.exists(path):
    shutil.copy2(path, path + '.bak')
config['cpu-rt-runtime'] = budget
os.makedirs(os.path.dirname(path), exist_ok=True)
temporary = path + '.tmp'
with open(temporary, 'w') as handle:
    json.dump(config, handle, indent=4)
    handle.write('\n')
os.replace(temporary, path)
PY

case "$status" in
    0)
        echo "Added \"cpu-rt-runtime\": $BUDGET_US to $DAEMON_JSON."
        running="$(docker ps -q 2>/dev/null | wc -l)"
        if [ "$assume_yes" = false ]; then
            read -r -p "Restart Docker now? It stops the $running running container(s). [y/N] " answer
            if [ "$answer" != "y" ] && [ "$answer" != "Y" ]; then
                echo "Not restarted. Run 'sudo systemctl restart docker', then this script again."
                exit 1
            fi
        fi
        if ! $SUDO systemctl restart docker; then
            echo "Docker did not start with the new setting; putting the old file back." >&2
            if [ -f "$DAEMON_JSON.bak" ]; then
                $SUDO cp -p "$DAEMON_JSON.bak" "$DAEMON_JSON"
            else
                $SUDO rm -f "$DAEMON_JSON"
            fi
            $SUDO systemctl restart docker
            echo "Restored. 'journalctl -u docker -n 50' shows why it failed; another" >&2
            echo "cgroup holding a real-time budget is the usual reason." >&2
            exit 1
        fi
        echo "Docker restarted."
        ;;
    10)
        echo "$DAEMON_JSON already has \"cpu-rt-runtime\": $BUDGET_US."
        ;;
    *)
        echo "Could not update $DAEMON_JSON; nothing was changed." >&2
        exit 1
        ;;
esac

set_env_budget "$BUDGET_US"
echo "Wrote ${ENV_KEY}=${BUDGET_US} to $ENV_FILE."
echo
echo "Done. Recreate the container so that it gets the budget:"
echo "  docker compose -f docker-compose-jetson.yaml up --build -d"
echo "and check it with:"
echo "  docker exec g1_upperbody_ros2 chrt -r 20 true"
