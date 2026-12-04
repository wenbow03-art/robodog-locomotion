# LZ-Q1L 平地直行 model2400

当前站立与平地直行基线。板端使用本目录的 `policy.pt`。TorchScript 输入是 float32 [1,270]，六帧历史、最新在前，策略频率 50 Hz。每拍返回原始动作、URDF 目标角、Kp 和 Kd。运行时直接使用模型给出的目标角，并把原始动作写入下一帧。模型由训练检查点 SHA-256 `7221555a9b29e48fe5220fa3dca788ae9e855a721ef08c37d8b630bdb7461329` 导出。

## 下载与离线核对

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/wenbow03-art/robodog-locomotion.git
cd robodog-locomotion
git sparse-checkout set deployment/lz_q1l_flat2400 deployment/ros2_ws
cd deployment/lz_q1l_flat2400
sha256sum -c SHA256SUMS
python3 verify.py
python3 validation/check_ros2_adapter_mock.py
```

推理只需要能加载本 TorchScript 的 CPU PyTorch；模型导出与本地 CPU 检查使用 PyTorch 1.10.0。ROS 节点还需要 ROS 2 Humble、rclpy、sensor_msgs、geometry_msgs、std_msgs、robot_common_interface。板上请在**同一个 Python 环境**执行 `python3 -c 'import torch, rclpy; from robot_common_interface.msg import JointCommand'`。ARM 上的安装版本和 20 ms 时延预算需在目标机测量。

## ROS 环境与标定

在已加载厂家 SDK 工作空间的 shell 中构建 IMU 桥。若现有环境没有 JointCommand，仓库提供了用于构建消息接口的源码，先核对消息定义与目标机安装版本一致。以下命令从本部署包目录执行。

```bash
package_dir="$PWD"
source /opt/ros/humble/setup.bash
mkdir -p ~/flat2400_ws
cd ~/flat2400_ws
colcon build --base-paths "$package_dir/ros2" "$package_dir/../ros2_ws/src" --packages-select flat2400_imu_bridge robot_common_interface
source install/setup.bash
cd "$package_dir"
```

将 `config/calibration.template.json` 复制到仓库外，并按**本台机器的实测结果**填写。策略按左后、右后、左前、右前排序，输入状态按 SDK 名称重排；每条腿顺序为外展、髋、膝。转换为 `q_urdf = sign × q_sdk + offset`，适用于驱动已经换算为关节弧度的反馈。确认 IMU 安装旋转与 ENU/NED 约定、实机关节上下限、每拍目标角变化上限、工作增益和故障阻尼。站走策略均使用 Kp 80、Kd 2，需要确认目标机支持。标定模板中的空值需要填写后才能启动。物理限位、驱动限流和底层失联保护由现场控制链提供。

## 首次接入

先由原控制器站稳，分别在两个已加载 ROS 工作空间的终端运行下列命令，第二条使用目标机的真实标定文件。

```bash
ros2 run flat2400_imu_bridge imu_source_bridge
```

```bash
python3 ros2_node.py --calibration ~/flat2400-calibration.json --duration 30
```

默认只把计算结果发布到 `/flat2400/target_preview`。桥从 `/imu/data` 中选取 `robot_sensors` 的快 IMU，保留时间戳；关节状态默认来自 `/joint_actuator_states`。核对预览中 12 个目标与实测角、倾斜方向、推理耗时和首拍衔接。预览与实际电机话题必须彼此独立。需要与现场 ROS_DOMAIN_ID、RMW 和时钟配置对齐。

电机模式由操作人员在现场完成标定、控制权交接、独立急停和驱动看门狗验证后，使用同一条命令显式加 `--publish` 进入。现场使用防跌落保护。节点默认速度为零；直行使用 `/flat2400/cmd_vel` 的 geometry_msgs/Twist，仅 linear.x 可为正，指令应持续刷新。首测档为 0.20 m/s。节点先用 3 秒从实测姿态过渡，再按 0.5 m/s² 变化速度，直行时锁定进入时的航向，各拍修正限制为 ±0.20 rad/s。命令超过 0.5 秒未刷新会将请求速度归零。ROS 停止话题为 `/flat2400/estop`（std_msgs/Bool，true 锁存）。进程崩溃或通信中断时需依靠驱动侧保护。

## 已知表现

平地仿真中零指令和站立后给 0.20 m/s 各跑了 20 次，每次 20 秒，均无重置。0.20 档末段实际均速约 0.245 m/s。板端计时、站走交接、回零停车与目标机电机闭环尚待实机验证。
