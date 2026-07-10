# CLAUDE.md

边缘 AI 主线（YOLOv5s/YOLOv8n + RK3588 NPU INT8 部署）的硬件与部署细节，简历项目 #2。
跨项目背景（求职方向、简历项目全貌）见 `00base\resources.md` §零；本文件只放这个项目自己的事实。

## 硬件清单

| 设备 | 规格 | 角色 | 状态 |
|------|------|------|------|
| Orange Pi 5 V1.2 | RK3588S, 8GB, 三核 NPU 6TOPS | **NPU 推理主力**（INT8 模型部署、实时检测 demo） | ✅ 已验机（2026-06-11，¥990 闲鱼） |
| 树莓派 4B | Cortex-A72 4 核 | **CPU 基线对照**（不支持 RKNN，用于基准测试 CPU vs NPU） | 在手 |
| STM32 + X-CUBE-AI | — | **MCU 端 INT8**（RepVGG，6 月 CV 作业，简历项目 #1） | 在手 |
| 笔记本（拯救者 Y7000P 2024） | RTX 4060, Windows | **唯一主力机**：PyTorch 训练+导出、WSL2 跑完整 rknn-toolkit2（x86 Linux 才能转模型/量化）、移动办公、SSH、demo 演示 | 在手 |

> **笔记本死机排障（2026-07-09）**：连环死机 2 次（黑屏无 dump，非蓝屏），高度怀疑长期闲置的 VMware Workstation 16.2.5 驱动与 WSL2 抢虚拟化资源；详见 `00base\笔记本连环死机排障复盘20260709.md`。

## Orange Pi 5 速查（已验机 + 已跑通实时检测 2026-06-14）

| 项目 | 值 |
|------|-----|
| SSH | `ssh orangepi@192.168.31.70`（小米路由 DHCP，主机名 `orangepi5`，走有线网） |
| 默认密码 | `orangepi` |
| SSH host key | `SHA256:d4e2rAgAC7BJeAZegEVBob90bPVxusfIIa2WB4hx89U`（新卡重刷后变更，旧 key 失效） |
| 系统 | Ubuntu 22.04 Server，内核 6.1.99-rockchip-rk3588 #1.2.2（官方镜像 1.2.2 jammy） |
| 系统盘 | 闪迪 SanDisk 32G A1（`/dev/mmcblk1p1`，29G 可用，2026-06-14 重刷）；旧 Netac 卡疑似假货，已退役 |
| NPU 环境 | rknn-toolkit-lite2 2.3.2 + librknnrt 2.3.0 + 驱动 v0.9.8 |
| **numpy 锁定** | **1.26.4，严禁升级到 2.x（opencv ABI 冲突）**；当前 opencv-python 4.11.0.86 |
| 摄像头 | GEMBIRD USB2.0 PC CAMERA，`/dev/video0`，640×480（已跑通实时检测） |
| NPU demo | `~/npu_demo/`（resnet18 推理 + 基准）；`~/classroom_demo/`（课堂人数统计实时检测，见下） |
| 供电 | 5V/3A USB-C 快充头，实测满足；想满载烤机再买官方 5V4A |
| 详细验机记录 | `00验机记录20260611.md`（本目录下） |
| GitHub SSH | 板子自己有一把 `ed25519` key（`ssh-ed25519 ...orangepi-rk3588`），已加进 GitHub 个人账号（2026-07-10，Authentication Key，⚠️ 账号级权限非仓库级，详见 `00base\resources.md` §三），可直接在板上 `git clone`/`pull` |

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

**简历项目 #2 已端到端跑通 ✅**：自己用 PC 端 rknn-toolkit2 把 yolov8n 转成 RKNN → scp 上板 → load + init 全通过 → 板端实时检测 demo **NPU 60.7 FPS**。即「PC 训练/转换 → INT8 量化 → scp → 板端推理」完整闭环亲手走通。

> **关键坑**：YOLOv8 导出用 airockchip 的 ultralytics_yolov8 分支，不要用官方原版（INT8 量化掉点严重）。
> ⚠️ **前沿更新(2026-07-10 发现)**：Ultralytics 2026-01-14 发布 **YOLO26**，官方原生支持 RKNN 导出(`model.export(format="rknn")`)，**这条坑对 YOLO26 已失效**——细节见 `01study\embAI\_学习资源与前沿追踪.md`。项目不用重做，但面试被问"知道最新进展吗"时能接得上。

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
