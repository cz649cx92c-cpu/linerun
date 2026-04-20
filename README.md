# linerun

这个工程把 `line` 和 `control` 两个项目串起来，目标是让小车在植株间基于实时相机画面走直线，并在画面上显示中线。

注意：
默认支持两种模型后端。
- `.rknn`: 走 RK3588 `NPU`
- `.onnx`: 走 `CPU`

如果你要实车运行，建议只用 `.rknn`，并加上 `--require-npu`，避免误用到 CPU。

## 当前能力

- 实时读取 `UDV/UVC` 相机或 `/dev/videoX`
- 调用 `line` 的分割模型提取通道掩膜
- 在掩膜底部区域计算中线
- 根据中线横向偏差和朝向偏差生成 `vx / wz`
- 通过 `control` 里的 `FW-mini` CAN 控制类持续发包
- 叠加显示原图、掩膜、中线、偏差和控制量

## 入口脚本

`plant_row_runner.py`

GUI 入口：

`plant_row_gui.py`

## 依赖

复用已有两个工程依赖：

```bash
cd /root/ugv/line
pip install -r requirements.txt

cd /root/ugv/control
pip install -r requirements.txt
```

如果是 Linux + socketcan，还要先把 CAN 设备拉起：

```bash
python3 /root/ugv/control/headless_control.py setup-can --channel can0 --bitrate 500000
```

## 运行示例

```bash
cd /root/ugv/linerun
python3 plant_row_runner.py \
  --model /root/ugv/line/models/your_model.rknn \
  --require-npu \
  --source /dev/video0 \
  --classes 1 \
  --target-class 0 \
  --show \
  --cruise-vx 0.20 \
  --kp-offset 18 \
  --kp-heading 0.35
```

如果你的 USB 相机不是 `/dev/video0`，把 `--source` 换成对应设备即可。

## GUI 示例

只做实时显示，不下发控制：

```bash
cd /root/ugv/linerun
python3 plant_row_gui.py \
  --model /root/ugv/line/models/your_model.rknn \
  --require-npu \
  --source /dev/video0 \
  --classes 1 \
  --target-class 0 \
  --no-control
```

需要一边显示一边控制底盘时，把 `--no-control` 去掉即可。

## 关键参数

- `--source`: 支持相机编号、`/dev/videoX`、视频文件
- `--require-npu`: 强制要求必须走 `.rknn + RKNNLite + NPU`
- `--no-control`: GUI 模式下只显示，不发底盘控制
- `--camera-width/--camera-height/--camera-fps`: 相机取流参数
- `--camera-fourcc`: 常见 `MJPG` 或 `YUYV`
- `--bottom-ratio`: 只在图像底部一定比例内求中线
- `--cruise-vx`: 前进速度
- `--kp-offset`: 横向偏差增益
- `--kp-heading`: 朝向偏差增益
- `--steer-sign`: 转向方向不对时，改成 `1` 或 `-1`
- `--lost-stop-frames`: 连续丢线多少帧后停车
- `--startup-unlock-cycles`: 启动时发送几次 `unlock`

## 首次调试建议

1. 先只开 `--show`，确认画面里的绿色掩膜和红色中线是对的。
2. 启动后先看终端第一行，应该打印 `inference_backend=rknn`。
3. 再低速测试，先把 `--cruise-vx` 控制在 `0.10 ~ 0.15`。
4. 如果车朝反方向修正，把 `--steer-sign` 从 `-1` 改成 `1`。
5. 如果摆动太大，减小 `--kp-offset`，或者把 `--low-pass` 调低一些。
6. 如果反应太慢，适当增大 `--kp-offset` 或 `--kp-heading`。

GUI 模式里：

- 左侧显示实时画面
- 红线表示植株间中线
- 青线表示小车当前前进方向线
- 右侧显示偏差、角度、速度和跟踪状态

## 安全说明

- 丢线后会在 `--lost-stop-frames` 阈值内停车。
- 进程退出时会自动发送 `park`。
- 遥控器若仍在优先控制状态，CAN 指令可能不会生效。
