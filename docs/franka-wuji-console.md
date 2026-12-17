# Franka-Wuji 双臂双手控制台

## 打开界面

在安装了本项目依赖的主机上运行以下命令。默认仅监听本机回环地址，离线模式不会连接网关或申请租约。

```bash
uv run --frozen stator-teleop console
```

在本机打开 `http://127.0.0.1:8787/`。如果程序运行在 `car`，在电脑上执行 `ssh -N -L 127.0.0.1:8787:127.0.0.1:8787 car` 即可访问。端口被占用时可用 `--port` 指定服务端口。无需向局域网开放 HTTP 端口。

- 双侧各含 FR3 的 7 个臂关节和 Wuji Hand 2 的 20 个手关节。每个数字框和对应滑块都能编辑，悬停或聚焦查看规范名称、反馈和当前可选范围。手指按拇指至小指排列，每行 4 个关节。界面可在 rad 和 deg 间切换，传输始终使用绝对弧度值。
- 编辑仅修改本地草稿。选择「检查目标」查看逐轴变化，再确认执行。确认使用打开对话框时的样本。样本过期或姿态发生变化时，返回检查反馈，重新预览。Esc 取消当前输入，执行中按 Esc 请求停止。
- 左腕、头部、右腕三路 RGB 可点击放大。在线时可以暂停预览。缺图、重复帧或错误会在对应窗口标记，其他相机独立读取。离线使用静态示例帧，关节变化只更新内存中的演示值。

## 三路视频与网络

在控制台主机上运行 `uv run --frozen --extra webrtc stator-teleop console` 可启用 WebRTC。配合下文的 `--image-target`、`--target` 或控制参数使用时，视频仍为只读。只用 HTTP JPEG 时可加 `--no-webrtc`，未安装可选依赖时也会自动使用 JPEG。

- 浏览器通过原有的回环 HTTP 地址和 SSH 隧道交换 SDP。视频使用局域网或 Tailscale 的主机 ICE 候选地址，浏览器与控制台主机之间须允许双向 UDP 动态端口通信。无需外部 STUN 或 TURN。仅转发 TCP 8787 即可使用 JPEG。
- 每个页面只建立一个连接，按左腕、头部、右腕顺序接收视频，优先 H.264，兼容 VP8。放大视图复用同一条流。控制台最多同时接入 6 个 WebRTC 对端。协商失败、约 3.5 秒未连通或连接中断时自动切换到 HTTP JPEG，约 10 秒后重试 WebRTC。
- 每路独立采集，在线最多约 30 帧/秒，演示模式以约 5 帧/秒发送静态图。所有查看者共享最新图像，每帧按需编码一次 JPEG。JPEG 短时请求失败时暂留上一帧并约每 200 毫秒重试，持续失败时清空并标记错误。暂停只冻结本页画面。

## 6DoF 末端位姿

默认以左右两张卡片显示 FR3 实测值与绝对目标。选择 mm / m 和 deg / rad，输入 XYZ、Roll、Pitch、Yaw，或用滑块和加减按钮点动草稿。首次编辑时固定该侧六个目标值，反馈继续刷新。选择「回到反馈」单独撤销该臂。先撤销或完成臂草稿，再切换坐标系或「7轴 关节直控」。展开任一 Wuji Hand 2 可编辑该侧全部 20 轴，手部和末端可以一起提交。只读模式禁止编辑。

展开 IK 可查看七轴解及相对采样值的变化量。检查窗口列出坐标系、六个分量的变化和实际关节目标。RPY 差值是分量相减，在 ±π 附近可能跨周。IK 以旋转矩阵误差求解。检查和发送使用同一次预览的样本，过期后须重新检查。

| 层次 | 输入与输出 |
| --- | --- |
| 运动学 | `mapping/fr3.py` 根据七轴关节角计算基座系下的 `fr3_link8` 和几何雅可比。 |
| 局部逆解 | 同模块以实测关节角为初值，使用阻尼最小二乘、零空间回拉和关节限位。最多迭代 100 次，位置误差须小于 0.0001 m，旋转误差小于 0.001 rad。 |
| 命令编排 | `session/poses.py` 转换参考系、检查限位和步长，`JointConsole.move()` 负责单次提交。碰撞、路径规划、时间参数化和实时跟踪留给工作站。 |

**可达仅表示局部数值解满足误差要求。** 点动不是直线轨迹。未验证双臂、手部与环境间的碰撞，也未完成现场停止验收。此功能仅做离线验证。

### 头部相机标定

[2026-09-19 标定](../configs/franka_wuji_car_calibration.yaml) 的 ID 为 `fr3-cam0-eye-to-hand-20260919`，采集于 `2026-09-19T10:52:08+08:00`。头部相机 `cam_head` 序列号 `CP4N5630008Z`，光学系 `camera_color_optical_frame` 在接口中命名为 `cam_head_color_optical_frame`。每侧的 `base_to_camera` 表示相机在该臂基座中的位姿，平移单位 m，四元数 xyzw。使用 `T_cam_eef = inv(T_base_cam) @ T_base_eef`。末端固定为 `fr3_link8`，不叠加 Wuji 安装的绕 X 轴 π 旋转或 TCP 偏移。

离线和工位 ID 为 `car` 的网关默认加载内置文件。其他工位和无法识别工位的独立观测流默认只显示 `arm_base`，即各自的 `left_fr3v2_link0` 或 `right_fr3v2_link0`。可显式传入 `--calibration configs/franka_wuji_car_calibration.yaml`。网关要求文件中的工位 ID 匹配。独立观测流没有工位身份，需自行核对文件、序列号和安装状态。界面显示配置中的标定信息，未从图像验证外参。

## 只看现场相机

当机械臂或手离线时，控制台可以单独连接已启动的 Stator ImageService。运行以下命令，按实际部署填写图像服务地址。服务和预览端应在同一台主机，远程浏览器仍走上面的 SSH 隧道。

```bash
uv run --frozen stator-teleop console --image-target 127.0.0.1:50052
```

同样支持私有 Unix 套接字，例如 `--image-target "unix:$XDG_RUNTIME_DIR/stator-rgb/image.sock"`。刷新原页面，输入本次会话令牌。左侧大图是头部，右侧从上到下是左腕、右腕。点击可放大。暂停只冻结当前浏览器中的预览，后台相机仍在采集。关闭页面不会停止驱动。

此模式仅使用 `ListImageSources` 和 `GetImages`。相机须使用下表中的名称。预览不会调用控制网关、申请租约、生成示例关节或在断流时切回示例帧。与 `--target` 和 `--control-config` 互斥。状态接口包含 `mode=cameras`、`cameras`、`seq` 和空的 `sample`，运动写入接口均返回 HTTP 403，允许只读视频协商。预览结束后，先停止预览再启动需要独占相机驱动的工作站。

### 同时显示实测关节

`--image-target` 可同时指定 `--observation-socket` 和 `--observation-max-age-s`，接收本机已有的 Pi05 只读观测记录。只有显示权限，执行与停止接口仍拒绝请求。工位上应确保每个设备只有一个读取程序，已存在驱动时使用网关模式。界面不启动或重连硬件，不执行标定和恢复。

使用当前用户独占的目录（权限 0700）中的绝对 Unix 流套接字路径。每条消息是 4 字节大端长度加 JSON，格式与 `Pi05/deploy/fr3_wuji/observation.py` 的 `send_record` 相同。仅接受 `measured=true`、`units=radian`、`payload_bytes=0` 的完整命名关节组。双臂的时间取自主机收到读数时的 Unix 秒，双手使用 SDK 同步后的主机 Unix 秒。双臂按侧将 `fr3_joint1…7` 一一对应到 `fr3v2_joint1…7`，双手使用固件对应的规范名。缺组、断流和过期时清空对应的值，不用演示值填充。新鲜度上限来自该工位观测配置，单位为秒。此模式的状态返回额外包含 `groups`、`positions_rad`、`limits_rad`、`group_age_s` 和 `max_age_s`。相机与关节独立采样，不能据此假定时间同步。

## 连接已有网关

先在仿真或隔离测试工位验证。连接前应确认网关的工位身份、设备配置及控制模式。控制台不会启动任何驱动。已启动的网关可直接只读接入。

```bash
uv run --frozen stator-teleop console --target 127.0.0.1:50051 --port 8788
```

连接模式下每次启动生成访问令牌，在终端查看并输入浏览器。也可通过环境变量 `STATOR_CONSOLE_TOKEN` 提供至少 24 个无空格的随机可打印 ASCII 字符。令牌仅保留在页面内存中。支持项目现有的 TLS 参数。浏览器通过本机 HTTP 服务访问控制接口，gRPC 由运行控制台的主机发起。

**允许写入需要显式提供 `--target` 和 `--control-config`。** 控制配置是本机 JSON 文件，以下五项全部必填。参数由工位负责人根据已验证的调试工况给定。不要用测试中的数值驱动真机。

| 字段 | 含义 |
| --- | --- |
| `robot_id` | 必须匹配 Describe 公布的工位 ID |
| `max_step_rad` | 相对最新实测值的单轴最大变化量，单位 rad |
| `duration_s` | 本次 PTP 的请求时长，单位 s |
| `max_age_s` | 从采样到提交的最大允许时间，包含确认时间和 RPC 延迟，单位 s |
| `tolerance_rad` | 预览后允许的姿态变化和到位误差上限，单位 rad，须小于单步上限 |

四个数值均须有限且大于零。使用足够小的步长和已验证的时长，工作站负责轨迹规划、碰撞防护与看门狗。界面不提供碰撞验证或持续伺服。未完成真机预检前仅使用离线或隔离测试工位。真机操作时操作者应在硬件急停旁。

```bash
uv run --frozen stator-teleop console --target "$STATOR_TARGET" --control-config "$APPROVED_CONSOLE_CONFIG"
```

每次请求使用独占 `body` 租约，不抢占其他控制器。只发送被修改的组，组内未改动的轴取自最新反馈。系统核对成员名称、单位、范围、故障、租约、反馈时间戳和步长，先做网关 dry-run，再执行一次 Move 并读取反馈。失败或超时后禁止自动重试。已发送但结果不确定时锁定控制台，先检查设备再重启。浏览器关闭或 SSH 断开不保证已提交的动作中止。

**停止按钮只撤销本控制台持有的租约。** 控制模式下同时锁定后续提交。网关返回明确的停止回执时，API 才报告确认。空闲、无租约或无回执时不能据此认为机器人已停止。现场紧急情况使用硬件急停。

## Skydivo 接入

提供版本化 HTTP 接口，索引与浏览器共用同一套关节名。此接口面向离散目标，尚未接入 Skydivo 的专用协议。在线访问所有 API 需要 `Authorization: Bearer <token>`。持有控制模式令牌的程序可直接提交运动请求，浏览器不会再次弹窗确认。请仅授权给可信本机进程。

| 方法与路径 | 约定 |
| --- | --- |
| `POST /api/v1/webrtc/offer` | 各模式均可提交含 3 条只收视频轨的 `{type: "offer", sdp}`，返回 `{type: "answer", sdp, tracks}`。不可用时返回 503。 |
| `GET /api/v1/state` | 各模式均含 `webrtc_available` 和 `camera_status`，按相机名列出 `ok`、`width`、`height`、`stamp_ns`、`age_s`、`error`。除只读相机预览外，`mode` 为 `demo`、`monitor` 或 `control`。返回 `robot_id`、`groups`、`positions_rad`、`limits_rad`、`cameras`、`seq`、`stamp_ns`、`source_stamp_ns`、`age_s`、`max_step_rad`、`max_age_s`、`busy`、`error`、`sample`。时间戳是各自单调时钟的十进制字符串，不要跨主机直接相减。 |
| `GET /api/v1/cameras/{name}.jpg` | `cam_wrist_left`、`cam_head` 或 `cam_wrist_right` 的 JPEG。响应头 `X-Frame-Ns` 是采集时间戳或 `demo`。各路独立，无同步保证。 |
| `POST /api/v1/ik` | 只读求解。可省略 `sample` 使用最新反馈，不生成或消费样本，不申请租约，不执行网关 dry-run。 |
| `POST /api/v1/move_pose` | 需要 `sample`。从相同样本重新求解并通过现有关节提交路径执行，响应与 `move` 一致。 |
| `POST /api/v1/move` | JSON 仅含本次 `sample` 与 `targets_rad`。后者为非空的关节名到数值的映射。执行后已有样本失效。控制模式返回 `operation_id`、`worst_joint` 和 `error_rad`。 |
| `POST /api/v1/live/start` | JSON 空对象。核对无故障反馈后零跳变开启 30 Hz 限速实时伺服（`live=true`，并自动解除既有锁定）。 |
| `POST /api/v1/live/stop` | JSON 空对象。停止实时伺服并释放租约，不永久锁死。 |
| `POST /api/v1/live/target` | 实时模式下直接更新 `targets_rad` 或 `{frame, arms, hands_rad}`，后台 30 Hz 平滑限速跟随。 |
| `POST /api/v1/live/jog` | 实时模式下按 `{side, frame, dxyz_m, drpy_rad}` 做 6DoF 增量摇杆点动（供鼠标摇杆与外部遥操调用）。 |
| `POST /api/v1/unlock` | JSON 空对象。在核对实时反馈无故障且在限位内后解除控制锁定（`locked=false`）。 |
| `GET /api/v1/hand_presets` | 返回持久化保存的 Wuji 手形预设列表（含 `id`、`name`、`note`、`side`、`joints_rad`、`updated_at`）。可用 `--hand-presets` 指定 JSON 路径。 |
| `POST /api/v1/hand_presets` | 新建或按 `id` 更新手形预设（支持 `left` / `right` / `any` / `both`，保存前校验全部关节上下限）。 |
| `DELETE /api/v1/hand_presets/{id}` | 删除指定手形预设。 |
| `POST /api/v1/stop` | JSON 空对象。立即停止实时伺服或离散动作并撤销租约，返回 `locked` 与 `stop_rpc_confirmed`。只读模式拒绝写入。 |

所有 POST 均要求 `Content-Type: application/json`。收到非 2xx、超时、空样本、故障或忙碌状态时停止提交，检查现场和最新读数。控制台不会排队或重放动作。以下示例仅允许离线演示，修改一侧手指后读回。

```python
import json
from urllib.request import Request, urlopen

base = "http://127.0.0.1:8787/api/v1/"


def call(path, payload=None):
    body = (
        json.dumps(payload, allow_nan=False).encode() if payload is not None else None
    )
    req = Request(base + path, data=body, headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=5) as result:
        return json.load(result)


state = call("state")
if state["mode"] != "demo" or not state["sample"]:
    raise SystemExit("仅可操作离线演示")
joint = "r_pinky_dip"
call("move", {"sample": state["sample"], "targets_rad": {joint: 0.25}})
print(call("state")["positions_rad"][joint])
```

### Skydivo 位姿示例

`state.poses_6dof[frame][side]` 返回 `frame_id`、`eef_frame`、`xyz_m`、`rpy_rad` 与 `quat_xyzw`。`state.calibration` 为标定元数据或 null。只读观测模式仅返回具备新鲜七轴反馈的侧，启用观测套接字后允许无样本 IK。

两种位姿 POST 使用同一请求结构。指定 `frame` 为 `arm_base` 或 `cam_head`，`arms` 允许 `left`、`right` 或两者。每侧提供绝对 `xyz_m` 和一种旋转表示，即固定轴 XYZ 的 `rpy_rad`（Rz Ry Rx）或 `quat_xyzw`。可附加或单独指定按关节名索引的 `hands_rad`。以下示例沿用上面的 `call` 函数，仅用于离线模式。

```python
state = call("state")
if state["mode"] != "demo" or not state["sample"]:
    raise SystemExit("仅可操作离线演示")
p = state["poses_6dof"]["cam_head"]["left"]
x, y, z = p["xyz_m"]
body = {
    "sample": state["sample"],
    "frame": "cam_head",
    "arms": {"left": {"xyz_m": [x + 0.005, y, z], "quat_xyzw": p["quat_xyzw"]}},
    "hands_rad": {"r_pinky_dip": 0.2},
}
preview = call("ik", body)
print(preview["arms"], preview["targets_rad"], preview["deltas_rad"])
if preview["reachable"] and preview["policy_ok"]:
    print(call("move_pose", body))
else:
    print(preview["reason"])
```

`arms[side]` 含 `position_error_m`、`rotation_error_rad`、`max_delta_rad`、`reachable` 和 `reason`。顶层 `limits_ok` 表示整组解通过关节范围检查，`max_step_rad` 为当前策略上限或 null。IK 未收敛或超出策略时，检查 HTTP 200 响应中的 `policy_ok=false` 和 `reason`，不得发送。格式错误、缺少反馈、样本失效或提交被拒绝时可返回 HTTP 409。只读预览成功不授予执行权限。

## 数据来源与进程边界

| 进程 | 负责内容 |
| --- | --- |
| 浏览器 | 草稿、确认、显示。串行轮询状态，WebRTC 接收三路视频，回退时各路串行请求最新 JPEG。 |
| `stator-teleop console` | 非实时 HTTP、可选 WebRTC 和离散 gRPC 请求。图像使用独立的只读 Stator 连接，每路一个后台采集线程。无 ROS、厂商控制循环或执行器总线。 |
| 工作站的 `stator_control_server`、`stator_image_server`、机器人控制器和驱动 | 控制网关处理租约和 PTP，图像网关处理 RGB。实时周期、调度预算与看门狗由工作站管理。控制台不设定其控制频率或抖动预算。 |

关节命名来自 [Franka-Wuji 配置](../src/stator_teleop/core/profiles.py)。`car` 的关节限位来自 `stator-workcell` 版本 `4c9d48a`，使用 `dual_fr3.urdf.xacro left_hand:=wuji right_hand:=wuji` 展开，双臂双手共 54 轴。当 Describe 未返回上下限时，仅对 `car` 使用核对过的 URDF 范围。网关有上下限时取交集。其他工位缺少范围则禁止进入控制模式。旧版 `car` 的 `cam0/1/2` 分别映射到头部、左腕、右腕。

演示姿态来自 `configs/home/franka_wuji_car.yaml` 的 `tomato`，仅供离线初始化。三张示例图由同一模型的 MuJoCo 资产渲染，使用展示视角，无法用于相机标定。[Wuji 模型许可](../src/stator_teleop/cli/console/static/LICENSE.wuji)。

执行 `just check` 运行架构检查和测试。隔离的 [控制台测试](../tests/test_console.py) 使用本机临时端口和内存后端，不会连接物理设备。

已安装 Chrome 或 Chromium 时，还可以用 `uv run --frozen --with playwright python tools/console_smoke.py` 检查桌面与手机布局、三张预览、混合提交、延迟状态回复和单位切换。该脚本仅在随机本机端口启动临时离线实例。
