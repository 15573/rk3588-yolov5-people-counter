# CLAUDE.md

边缘 AI 主线（YOLOv5s/YOLOv8n + RK3588 NPU INT8 部署）的硬件与部署细节，简历项目 #2。
基准测试与性能归因（四模型对照、多核扩展、输入格式代价）已拆到独立 PUBLIC 仓库 **`rk3588-npu-benchmark`**（本地 `pythoncode\rk3588-npu-benchmark\`），环境重建手册与坑总表都在那个仓库的 `docs/`，本文件只记硬件与部署事实。
跨项目背景（求职方向、简历项目全貌）见 `00base\resources.md` §零。

## 硬件清单

| 设备 | 规格 | 角色 | 状态 |
|------|------|------|------|
| Orange Pi 5 V1.2 | RK3588S, 8GB, 三核 NPU 6TOPS | **NPU 推理主力**（INT8 模型部署、实时检测 demo） | ✅ 已验机（2026-06-11，¥990 闲鱼） |
| 树莓派 4B | Cortex-A72 4 核 @1.8GHz | **CPU 基线对照**（不支持 RKNN） | ✅ 2026-07-28 基线已实测，见下 |
| STM32 | — | 课程级接触（Keil/CubeMX），**无 AI 部署项目** | 在手 |
| 笔记本（拯救者 Y7000P 2024） | RTX 4060, Windows | **唯一主力机**：PyTorch 训练+导出、WSL2 跑完整 rknn-toolkit2（x86 Linux 才能转模型/量化）、移动办公、SSH、demo 演示 | 在手 |

> **笔记本死机排障（2026-07-09）**：连环死机 2 次（黑屏无 dump，非蓝屏），高度怀疑长期闲置的 VMware Workstation 16.2.5 驱动与 WSL2 抢虚拟化资源；详见 `00base\笔记本连环死机排障复盘20260709.md`。

## Orange Pi 5 速查（已验机 + 已跑通实时检测 2026-06-14）

| 项目 | 值 |
|------|-----|
| SSH | `ssh orangepi@192.168.31.70`（小米路由 DHCP，主机名 `orangepi5`，**只能走有线**——Orange Pi 5 无板载 WiFi，拔网线即失联） |
| 登录凭据 / host key | ⚠️ **本仓库公开，凭据不落库**——见 `00base\resources.md` §六 |
| 系统 | Ubuntu 22.04 Server，内核 6.1.99-rockchip-rk3588 #1.2.2（官方镜像 1.2.2 jammy） |
| 系统盘 | 闪迪 SanDisk 32G A1（`/dev/mmcblk1p1`，29G 可用，2026-06-14 重刷）；旧 Netac 卡疑似假货，已退役 |
| NPU 环境 | rknn-toolkit-lite2 2.3.2 + librknnrt 2.3.0 + 驱动 v0.9.8 |
| **numpy 锁定** | **1.26.4，严禁升级到 2.x（opencv ABI 冲突）**；当前 opencv-python 4.11.0.86 |
| 摄像头 | GEMBIRD USB2.0 PC CAMERA，`/dev/video0`，640×480（已跑通实时检测） |
| NPU demo | `~/npu_demo/`（resnet18 推理 + 基准）；`~/classroom_demo/`（课堂人数统计实时检测，见下） |
| 供电 | 5V/3A USB-C 快充头，实测满足；想满载烤机再买官方 5V4A |
| 详细验机记录 | `00验机记录20260611.md`（本目录下） |
| GitHub SSH | 板上有独立 ed25519 key，可直接在板上 `git clone`/`pull`；⚠️ 该 key 为**账号级**权限，详见 `00base\resources.md` §三 |

## 课堂人数统计 demo（已跑通 2026-06-14，IoT 课程交付件）

智慧教室边缘端实时人数统计：RK3588 NPU 三核 + USB 摄像头 + YOLOv5s。

| 项目 | 值 |
|------|-----|
| 实测性能 | **NPU 40.8 FPS / 推理 24.5ms/帧**（三核 `NPU_CORE_0_1_2`，640×640 输入） |
| 模型 | `yolov5s-640-640.rknn`，MD5 `7ec21e5874a3ec6f112b1f7a21febab9`（airockchip 预转 RK3588 专用，COCO 80 类） |
| 模型来源 | `raw.githubusercontent.com/airockchip/rknn-toolkit2/master/rknpu2/examples/rknn_yolov5_demo/model/RK3588/yolov5s-640-640.rknn` |
| 板子目录 | `~/classroom_demo/`（`classroom_count.py` 实时检测、`detect_image.py` 静态图、`coco_80_labels_list.txt`、`yolov5s-640-640.rknn`） |
| 运行命令 | `cd ~/classroom_demo && python3 classroom_count.py 0 150`（参数：摄像头号 帧数） |
| 输出 | 写 `/dev/shm/cdemo/out/`（RAM，带框计数视频 `demo.avi` + 抓拍 `snap_*.jpg`，板子无显示器用 pscp 拉回看） |

### 关键坑

- **模型已内置 sigmoid**：后处理 `decode()` 里不要再 sigmoid，否则所有分数被压到 ~0.51，全是大框误检。
- **输入要 4 维**：RKNNLite 要 `(1,H,W,3)`，传 `rgb[None]` 加 batch 维。
- **阈值** `OBJ_THRESH=0.5`：低于 0.5 桌面杂物会误检（充电器被标成 person/toilet）。
- **输出写 /dev/shm**：避免持续写卡（旧假卡踩过 I/O hang 崩板的坑，新卡虽好但保留此做法）。
- 静态 shape 模型启动时的 `RKNN_ERR_MODEL_INVALID` / `query dynamic range` 是正常警告，忽略。

### 从零重建环境（换卡 / 重刷后）

```bash
# 1. 刷官方镜像 Orangepi5_1.2.2_ubuntu_jammy_server_linux6.1.99.img（balenaEtcher）
# 2. 装 pip + 依赖（清华源加速，海外计费线路别直连 pip）
sudo apt-get update && sudo apt-get install -y python3-pip libgl1 libglib2.0-0
pip3 install -i https://pypi.tuna.tsinghua.edu.cn/simple \
    rknn-toolkit-lite2==2.3.2 'numpy==1.26.4' opencv-python
# 3. pscp 传 classroom_demo/ 四个文件到板子，校验模型 MD5
# 4. 跑：cd ~/classroom_demo && python3 classroom_count.py 0 150
```

## PC 端转模型环境 + 简历项目 #2 里程碑（2026-06-27）

| 项 | 值 |
|----|-----|
| 位置 | 笔记本 WSL2 Ubuntu（x86_64） |
| 环境 | conda env `rknn`（Python 3.10），`conda activate rknn` |
| 工具 | rknn-toolkit2 2.3.2（清华 PyPI 装，匹配板子 lite2 2.3.2）；numpy 1.26.4 |
| 坑 | 系统 python 是 3.14 太新、rknn 无对应 wheel → 必须建 3.10 env；rknn 硬依赖 torch+CUDA（~2.5G，清华源下不烧计量线） |

> ⚠️ **2026-08-13 WSL 重建**：WSL2 Ubuntu 于 2026-07-29 被重建（搞 xv6 时重装），原 conda env `rknn` 连同 yolov8n 产物**全部丢失**。08-13 重建完成，关键版本锁定：onnx **1.14.1**（不是 rknn 声明的 1.16.1，见坑 #8）、setuptools<81、torchvision 0.19.0（配 torch 2.4.0）。完整 13 坑 + 复刻命令见 benchmark 仓库 `docs/环境重建操作手册.md`。
> 意外收获：07-28 原始 `yolov8n.rknn`（MD5 `c6e23254`）一直留在板子 `~/bench_yolov8n/`，未随 WSL 丢失。

**简历项目 #2 已端到端跑通 ✅**：自己用 PC 端 rknn-toolkit2 把 yolov8n 转成 RKNN → scp 上板 → 板端推理。即「PC 训练/转换 → INT8 量化 → scp → 板端推理」完整闭环亲手走通。

> ⚠️ **2026-07-28 数字修正**：原记录「NPU 60.7 FPS」**无法复现，已作废**。
> 同一模型文件（MD5 `c6e23254...`）严格协议重测，三核纯推理为 **24.66 ms / 40.55 FPS**。
> 对外一律用 40.55 FPS。详见 `02基准测试报告20260728.md` 第一节（含三条证伪依据）。

> **关键坑**：YOLOv8 导出用 airockchip 的 ultralytics_yolov8 分支，不要用官方原版。
> 原因不止「INT8 掉点」——2026-07-28 实测发现**官方 Detect 头会导致 NPU 多核利用率失衡**（见下）。
> ⚠️ **前沿更新(2026-07-10 发现)**：Ultralytics 2026-01-14 发布 **YOLO26**，官方原生支持 RKNN 导出(`model.export(format="rknn")`)，**这条坑对 YOLO26 已失效**——细节见 `01study\embAI\_学习资源与前沿追踪.md`。项目不用重做，但面试被问"知道最新进展吗"时能接得上。

## 基准测试结论（2026-07-28，完整报告见 `02基准测试报告20260728.md`）

统一协议：随机输入、预热 10 + 计时 100、**纯推理**（不含前后处理）、记录温度确认未降频。

| 配置 | 延迟 | FPS | 相对 CPU FP32 |
|------|------|-----|--------------|
| YOLOv8n FP32 / 树莓派4B CPU 4线程 | 486.2 ms | 2.06 | 1.0×（基线） |
| YOLOv8n INT8 / 树莓派4B CPU 4线程 | 213.4 ms | 4.68 | 2.3× |
| YOLOv8n INT8 / RK3588 三核 NPU | **24.66 ms** | **40.55** | **19.7×** |
| YOLOv5s INT8 / RK3588 三核 NPU | 15.35 ms | 65.15 | — |

加速拆解：**量化 2.3× → NPU 硬件再 8.6× → 端到端 19.7×**。

### 发现一：官方 Detect 头导致多核利用率失衡（本项目最有价值的实测结论）

采样 `/sys/kernel/debug/rknpu/load`：

| 模型 | Core0 | Core1 | Core2 | 1核→3核扩展 |
|------|-------|-------|-------|------------|
| yolov8n（官方 Detect 头） | **82%** | 13% | 13% | **1.00×**（加核零收益） |
| yolov5s（airockchip 适配） | 64% | 51% | 51% | **1.40×** |

CPU 占用全程仅 4-13%，排除 CPU 瓶颈。官方 Detect 头把 DFL / Sigmoid / `[1,84,8400]` 大 Concat
留在图内形成串行依赖，计算图无法切分到多核。**这才是 airockchip 分支的真实价值。**

### 发现二：输入 layout/dtype 错配代价 2.1×

三核 NPU，同模型只改喂入格式：

| 模型 | uint8-NHWC | fp32-NHWC | fp32-NCHW | 劣化 |
|------|-----------|-----------|-----------|------|
| yolov8n | **24.66 ms** | 37.91 ms | 51.29 ms | 2.08× |
| yolov5s | **15.35 ms** | 31.63 ms | 42.40 ms | 2.76× |

`uint8-NHWC` 是摄像头原始格式，也是模型契约。喂错格式，运行时要在 CPU 侧做
640×640×3 float32 = 4.9 MB/帧的转换与重排。

> **教训**：基准测试前必须先确认输入格式与模型契约一致，否则测的是数据搬运不是推理。
> 首轮就因误用 fp32-NCHW 得到 19.5 FPS 且三核无差异，一度误判为算子回退 CPU。

### 工具限制

板上 `rknn-toolkit-lite2` 无 `eval_perf` / `perf_debug`（`init_runtime` 仅
target/device_id/async_mode/core_mask）。**逐层算子分配与量化精度分析必须在 PC 端 WSL2
用完整版 rknn-toolkit2 做。**

### 2026-08-13 四模型对照（结论在 benchmark 仓库）

新增 YOLO26n + 重建 yolov8n，四模型交叉验证「后处理在图内 ⇒ 加核零收益」这条规律：

| 模型（后处理位置） | 1 核 | 3 核 | 扩展比 |
|---|---|---|---|
| yolov8n_orig（图内） | 24.78 ms | 27.21 ms | 0.91× |
| yolov8n_new（图内） | 23.49 ms | 26.09 ms | 0.90× |
| yolo26n（图内，end2end=False） | 27.71 ms | 29.34 ms | 0.94× |
| yolov5s（**图外**） | 25.90 ms | **17.97 ms** | **1.44×** ✅ |

- **YOLO26 的坑**：官方号称「移除 DFL 后处理」是 `end2end=True` 那条路（输出 `[1,300,6]`，在 RK3588 上段错误）；退回 `end2end=False` 后后处理仍在图内（Sigmoid×88 比 v8 的 58 更多），照样零收益。
- **24.66 的波动**：07-28 三核 24.66ms，08-13 复测三核 ~27ms、单核 24.78ms。加核零收益现象稳定复现，但绝对延迟有 ~10% 波动（p99 可达 40ms+），归因待查（NPU DVFS / 供电 / 后台负载）。
- **发现三（未定论）**：校准集不同（orig vs COCO128）似乎影响多核扩展行为，需 PC 端 `eval_perf` 逐层分析。

### 待办

- [ ] 用 airockchip 分支重导 YOLOv8n，验证多核失衡是否消失（发现一的直接后续，做完即「发现→假设→验证」闭环）
- [ ] PC 端 WSL2 跑逐层量化精度分析（含「校准集影响多核扩展」的逐层归因）
- [ ] 补测 FP16 vs INT8（需 PC 端重转 FP16 rknn）
- [ ] 24.66 波动归因：查 `/sys/class/devfreq/` NPU 频率 + 供电（5V3A vs 官方 5V4A）

## 工具链分工

```
笔记本 Y7000P (RTX 4060 / WSL2 Ubuntu 22.04)   Orange Pi 5 (RK3588S)
  ├─ PyTorch 训练 + 导出 ONNX               └─ rknn-toolkit-lite2 跑推理
  └─ 完整 rknn-toolkit2 转模型 + INT8 量化       （只能跑推理，不能转模型）
            │
            └──── scp 模型 ────→ 板子
```

## 待购清单

| 物品 | 预算 | 用途 |
|------|------|------|
| 官方 5V4A USB-C 电源 | ~¥25 | 满载压测/稳定运行（当前 5V3A 快充头日常够用） |
| 散热外壳 + 风扇 | — | 满载烤机前必装 |
