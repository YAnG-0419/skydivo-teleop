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

## 只看现场相机

当机械臂或手离线时，控制台可以单独连接已启动的 Stator ImageService。运行以下命令，按实际部署填写图像服务地址。服务和预览端应在同一台主机，远程浏览器仍走上面的 SSH 隧道。

```bash
uv run --frozen stator-teleop console --image-target 127.0.0.1:50052
```

同样支持私有 Unix 套接字，例如 `--image-target "unix:$XDG_RUNTIME_DIR/stator-rgb/image.sock"`。刷新原页面，输入本次会话令牌。左侧大图是头部，右侧从上到下是左腕、右腕。点击可放大。暂停只冻结当前浏览器中的预览，后台相机仍在采集。关闭页面不会停止驱动。

此模式仅使用 `ListImageSources` 和 `GetImages`。相机须使用下表中的名称。预览不会调用控制网关、申请租约、生成示例关节或在断流时切回示例帧。与 `--target` 和 `--control-config` 互斥。状态接口仅返回 `mode=cameras`、`cameras`、`seq` 和空的 `sample`，两个写入接口均返回 HTTP 403。预览结束后，先停止预览再启动需要独占相机驱动的工作站。

### 同时显示实测关节

`--image-target` 可同时指定 `--observation-socket` 和 `--observation-max-age-s`，接收本机已有的 Pi05 只读观测记录。只有显示权限，执行与停止接口仍拒绝请求。工位上应确保每个设备只有一个读取程序，已存在驱动时使用网关模式。界面不启动或重连硬件，不执行标定和恢复。

使用当前用户独占的目录（权限 0700）中的绝对 Unix 流套接字路径。每条消息是 4 字节大端长度加 JSON，格式与 `Pi05/deploy/fr3_wuji/observation.py` 的 `send_record` 相同。仅接受 `measured=true`、`units=radian`、`payload_bytes=0` 的完整命名关节组。双臂的时间取自主机收到读数时的 Unix 秒，双手使用 SDK 同步后的主机 Unix 秒。双臂按侧将 `fr3_joint1…7` 一一对应到 `fr3v2_joint1…7`，双手使用固件对应的规范名。缺组、断流和过期时清空对应的值，不用演示值填充。新鲜度上限来自该工位观测配置，单位为秒。此模式的状态返回额外包含 `groups`、`positions_rad`、`limits_rad`、`group_age_s` 和 `max_age_s`。相机与关节独立采样，不能据此假定时间同步。

## 连接已有网关

先在仿真或隔离测试工位验证。连接前应确认网关的工位身份、设备配置及控制模式。控制台不会启动任何驱动。已启动的网关可直接只读接入。

```bash
uv run --frozen stator-teleop console --target 127.0.0.1:50051 --port 8788
```

连接模式下每次启动生成访问令牌，在终端查看并输入浏览器。也可通过环境变量 `STATOR_CONSOLE_TOKEN` 提供至少 24 个无空格的随机可打印 ASCII 字符。令牌仅保留在页面内存中。支持项目现有的 TLS 参数。浏览器只连接本机 HTTP 服务，gRPC 由运行控制台的主机发起。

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
| `GET /api/v1/state` | `mode` 为 `demo`、`monitor` 或 `control`。返回 `robot_id`、`groups`、`positions_rad`、`limits_rad`、`cameras`、`seq`、`stamp_ns`、`source_stamp_ns`、`age_s`、`max_step_rad`、`max_age_s`、`busy`、`error`、`sample`。时间戳是各自单调时钟的十进制字符串，不要跨主机直接相减。 |
| `GET /api/v1/cameras/{name}.jpg` | `cam_wrist_left`、`cam_head` 或 `cam_wrist_right` 的 JPEG。响应头 `X-Frame-Ns` 是采集时间戳或 `demo`。各路独立，无同步保证。 |
| `POST /api/v1/move` | JSON 仅含本次 `sample` 与 `targets_rad`。后者为非空的关节名到数值的映射。执行后已有样本失效。控制模式返回 `operation_id`、`worst_joint` 和 `error_rad`。 |
| `POST /api/v1/stop` | JSON 空对象。返回 `locked` 与 `stop_rpc_confirmed`。只读模式拒绝写入。 |

两个 POST 均要求 `Content-Type: application/json`。收到非 2xx、超时、空样本、故障或忙碌状态时停止提交，检查现场和最新读数。控制台不会排队或重放动作。以下示例仅允许离线演示，修改一侧手指后读回。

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

## 数据来源与进程边界

| 进程 | 负责内容 |
| --- | --- |
| 浏览器 | 草稿、确认、显示。串行轮询状态，三路相机各自最多约 10 次请求每秒，按需丢弃旧帧。 |
| `stator-teleop console` | 非实时 HTTP 和离散 gRPC 请求。图像使用独立的只读 Stator 连接，每路只允许一个在途请求。无 ROS、厂商控制循环或执行器总线。 |
| 工作站的 `stator_control_server`、`stator_image_server`、机器人控制器和驱动 | 控制网关处理租约和 PTP，图像网关处理 RGB。实时周期、调度预算与看门狗由工作站管理。控制台不设定其控制频率或抖动预算。 |

关节命名来自 [Franka-Wuji 配置](../src/stator_teleop/core/profiles.py)。`car` 的关节限位来自 `stator-workcell` 版本 `4c9d48a`，使用 `dual_fr3.urdf.xacro left_hand:=wuji right_hand:=wuji` 展开，双臂双手共 54 轴。当 Describe 未返回上下限时，仅对 `car` 使用核对过的 URDF 范围。网关有上下限时取交集。其他工位缺少范围则禁止进入控制模式。旧版 `car` 的 `cam0/1/2` 分别映射到头部、左腕、右腕。

演示姿态来自 `configs/home/franka_wuji_car.yaml` 的 `tomato`，仅供离线初始化。三张示例图由同一模型的 MuJoCo 资产渲染，使用展示视角，无法用于相机标定。[Wuji 模型许可](../src/stator_teleop/cli/console/static/LICENSE.wuji)。

执行 `just check` 运行架构检查和测试。隔离的 [控制台测试](../tests/test_console.py) 使用本机临时端口和内存后端，不会连接物理设备。

已安装 Chrome 或 Chromium 时，还可以用 `uv run --frozen --with playwright python tools/console_smoke.py` 检查桌面与手机布局、三张预览、混合提交、延迟状态回复和单位切换。该脚本仅在随机本机端口启动临时离线实例。
