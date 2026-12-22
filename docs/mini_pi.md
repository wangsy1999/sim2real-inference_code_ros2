# Mini Pi 空跑

默认使用 [mini_pi_rk3588.rknn](../src/hightorque_rl_inference/policy/mini_pi_rk3588.rknn)，目标与原仓库模型一致，为 RK3588。源文件是 Mini_Pi_RL_Baseline 的 `logs/Pai_ppo/exported/policies/policy_onnx.onnx`，仓库内副本为 `policy/mini_pi.onnx`。另一个 `policy.onnx` 的权重不同。

## 启动

控制板的 ROS 2 Python 需要 numpy、rclpy、ament_index_python 和适配板端环境的 RKNN Toolkit Lite2（`rknnlite.api`）、RKNN Runtime 及 NPU 驱动。先启动关节状态与 IMU 的数据源。请勿同时启动其他推理或控制节点。

```sh
source /opt/ros/foxy/setup.zsh
colcon build --symlink-install --packages-up-to hightorque_rl_inference
source install/setup.zsh
ros2 launch hightorque_rl_inference mini_pi.launch.py
```

若只需要 Python 空跑且没有 C++ 的 librknnrt 链接库，可在上面的编译命令末尾追加 `--cmake-args -DBUILD_LEGACY_RKNN=OFF`。此选项会写入 CMake 缓存，恢复编译旧控制器时显式改为 ON。使用 Bash 时将 .zsh 换成 .bash。

在电脑上可用安装了 onnxruntime 的 ROS Python 直接运行 ONNX 对照：

```sh
ros2 launch hightorque_rl_inference mini_pi.launch.py model_path:="$PWD/src/hightorque_rl_inference/policy/mini_pi.onnx"
```

打开 http://127.0.0.1:8080/ 查看数据。远程访问方法见 README。网页按左腿、右腿显示实测位置、速度和目标位置，勾选关节可绘制位置跟踪曲线。独立运行网页节点时加 `--ros-args -p mini_pi:=true`。节点没有手柄、底层服务客户端、复位或关节命令发布器。

## 关节与输入

用 `ros2 topic echo /sim2real_master_node/rbt_state` 核对名称、位置和速度。默认按 URDF 关节名重排为右腿、左腿，每侧依次为 hip_pitch、hip_roll、thigh、calf、ankle_pitch、ankle_roll。名称全部缺失或全部不匹配时，默认拒绝推理。确认前 12 个关节的实际顺序后，可在启动命令末尾加 `unnamed_order:=left_first` 或 `unnamed_order:=right_first`。部分匹配、缺失速度或无效 IMU 数据会暂停推理。输入假设关节位置已相对训练零位，角度用弧度，角速度用弧度每秒。

每 20 ms 生成一帧。相位从零开始，默认采用训练周期 0.4 s，可用 `cycle_time:=0.5` 对照 Sim2Sim。指令取 /cmd_vel 的最新值，按训练范围裁剪，未收到时为零。关节或 /yesense_imu/imu 超时 1 秒会清空历史和上一动作。

| 话题 | 内容 |
|---|---|
| /rl_observation | 47 维。相位 sin/cos、速度指令 × [2,2,1]、关节位置、关节速度 × 0.05、上次未缩放动作、IMU 角速度和欧拉角 |
| /rl_policy_input | 15 帧展开为 705 个值，前端补零，最新帧在最后 |
| /rl_action | 12 个动作，限幅 ±18，未乘 0.25 |
| /rl_target_position | 空跑目标位置，限幅动作乘 0.25，单位 rad，仅供监控 |
| /rl_joint_feedback | 重排后的 12 个位置和 12 个速度 |

## 重新导出

在 x86 Linux 转换环境中安装 RKNN Toolkit2 2.5.0、ONNX 1.17.0、ONNX Runtime 和对应依赖，运行 `python src/hightorque_rl_inference/scripts/export_mini_pi.py`。脚本会覆盖包内的 RK3588 FP16 模型，关闭 INT8 量化，并对比 32 帧模拟器和 ONNX 输出。模拟器结果无法代替板端验证。
