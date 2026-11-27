# g1_upperbody_ros2 
Low level control for a Unitree G1 robot implementing safe human imitation with CBF, along with lower body stability and velocity tracking via an RL policy. 

## Prerequisites

### Docker and NVIDIA Container Toolkit 

The package works on both x86 and ARM systems but require an NVIDIA GPU. Docker is used to streamline the installation process. If not already, please install docker and NVIDIA's docker container toolkit on your system. Thus, the following are required; 

1. [Docker](https://docs.docker.com/engine/install/)
2. [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)

### Simulator
This is designed to work with the unitree mujoco simulator. Please use the fork from the following repository and follow the setup instructions.

[https://github.com/Abanesjo/unitree_mujoco](https://github.com/Abanesjo/unitree_mujoco)

### Remote Controller
Logitech F710 gamepad in **X-Input mode** (switch set to `X`). See [Controls](#controls).

## Usage

Install and build the docker container using the following command.

```
git clone --recursive https://github.com/Abanesjo/g1_upperbody_ros2
cd docker
docker compose up --build
```

If you are running on the Unitree G1's in-built computer or a jetson, build instead using: 

```
docker compose -f docker-compose-jetson.yaml up --build
```

On the G1's in-built computer the launches fail with `chrt: failed to set pid 0's policy: Operation not permitted` until the host allows real-time priority in containers. Run this once on that computer (not in the container), before the command above. It asks before it restarts Docker, and does nothing on a computer that does not need it.

```
./setup_host_rt.sh
```

Before proceeding, it's advised to wait until the container finishes compiling the ros packages, which is when you see the message

 **"g1_upperbody_ros2  | Summary: 11 packages finished [27.7s]"**

If not already, grant access to your display for docker applications

```
xhost +local:root
```

Next, enter the docker container

```
docker exec -it g1_upperbody_ros2 bash
```

This will give you access to the workspace within the container. The container already has tmux installed. So you can run

```
tmux
```

## Controls

![Logitech F710 Controls (X-Input)](docs/f710_controls.png)

## Command Guide

Run all commands inside the `g1_upperbody_ros2` container (e.g. in separate `tmux` panes).

### 0. Zenoh Router (required once per session)
```bash
ros2 run rmw_zenoh_cpp rmw_zenohd
```

### 1. Simulation + Virtual Humans (sim clock)
```bash
# Pane 1: sim clock & pelvis odometry
ros2 launch g1_navigation odom_simulation.launch.xml

# Pane 2: robot bringup
ros2 launch g1_cbf bringup.launch.xml simulator:=true rviz:=true use_sim_time:=true

# Pane 3: manual human(s) OR autonomous crowd
ros2 launch g1_human g1_human_manual.launch.py use_sim_time:=true
# ros2 launch g1_human g1_human_manual.launch.py num_humans:=3 use_sim_time:=true
# ros2 launch g1_human g1_human_crowd.launch.xml num_humans:=20 use_sim_time:=true
```

![RViz](docs/rviz.png)

### 2. Simulation + Real ZED 2i (wall clock)
```bash
# Pane 1: pelvis odometry on wall clock + ZED skeleton viz
ros2 launch g1_navigation odom_simulation.launch.xml use_sim_time:=false

# Pane 2: robot bringup (ghost:=true overlays unfiltered targets)
ros2 launch g1_cbf bringup.launch.xml simulator:=true rviz:=true ghost:=true
```

### 3. Real Robot (Hardware)
```bash
# Pane 1: localization (pick one)
ros2 launch g1_navigation vicon.launch.xml
# ros2 launch g1_navigation apriltag_localization.launch.xml
# ros2 launch g1_navigation rtabmap.launch.xml

# Pane 2: robot bringup (set NIC connected to G1)
ros2 launch g1_cbf bringup.launch.xml network_interface:=enp130s0
```

### 4. Manual Joint / Velocity GUI
```bash
ros2 launch g1_cbf bringup_manual.launch.xml simulator:=true rviz:=true
```

![manual_control](docs/manual_control.png)

### Common Launch Args
| Arg | Default | Notes |
| --- | --- | --- |
| `hand_type` | `default` | `default` (rubber), `inspire`, or `dex` (match `robot:` in `unitree_mujoco` `config.yaml`) |
| `simulator` | `false` | `true` for `unitree_mujoco` (`lo`, `domain_id: 0`); omit and pass `network_interface:=<NIC>` for real G1 |
| `use_sim_time` | `false` | `true` with simulated humans; `false` with real ZED or real robot |
| `rviz` / `ghost` | `false` | `rviz:=true` opens RViz; `ghost:=true` shows unfiltered upper-body targets |

### Stopping the container
You can stop the running container via
```
cd docker
docker compose down
```
from a host shell.
