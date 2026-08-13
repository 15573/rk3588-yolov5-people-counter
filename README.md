# 智慧教室 · 边缘端实时人数统计（RK3588 NPU + YOLOv5s INT8）

> 在 Orange Pi 5（RK3588S）的 NPU 上，用 INT8 量化的 YOLOv5s 做纯板端、headless 的实时课堂人数统计，三核 NPU 实测 **40.8 FPS**（端到端）。
> 这是边缘 AI INT8 量化部署主线的落地件（IoT 课程交付）。
>
> 🔬 **完整基准与性能归因**（YOLOv8n / YOLO26n / YOLOv5s 多核扩展、输入格式代价、校准集效应）见
> [`rk3588-npu-benchmark`](https://github.com/15573/rk3588-npu-benchmark)。

![demo](assets/demo.gif)
![result](assets/result.jpg)

---

## 性能基准

| 模型 | NPU 核心配置 | 帧率/单帧耗时 | 说明 |
|------|-------------|---------------|------|
| YOLOv5s（COCO 80 类，640×640，INT8） | 三核 `NPU_CORE_0_1_2` | **40.8 FPS** / **24.5 ms**（端到端，含前后处理） | 纯推理 15.35 ms / 65.15 FPS，见 benchmark 仓库 |
| ResNet18（验机基准） | 三核并发 | 354.5 FPS / 2.82 ms | 见 `00验机记录20260611.md`，用于旁证 NPU 算力 |

---

## 硬件 & 软件

### 硬件

| 组件 | 说明 |
|------|------|
| 开发板 | Orange Pi 5 V1.2（RK3588S, 8 GB RAM，三核 NPU 6 TOPS） |
| 摄像头 | USB 摄像头（`/dev/video0`, 640×480） |

### 板端软件栈

| 软件 | 版本/描述 |
|------|-----------|
| rknn-toolkit-lite2 | 2.3.2 |
| librknnrt | 2.3.0 |
| RKNPU 驱动 | v0.9.8 |
| Python | 3.x |
| numpy | **1.26.4（锁定，禁止升级至 2.x）** |
| opencv-python | 4.x |
| 操作系统 | Ubuntu 22.04 Server（kernel 6.1.99-rockchip） |

---

## 部署流水线

本项目体现**完整的 PC → 板端 INT8 量化部署能力**，流程如下：

```
笔记本 WSL2 (rknn-toolkit2)  ──转换+INT8量化──>  scp  ──>  Orange Pi 5 (rknn-toolkit-lite2 跑推理)
```

1. **PC 端（笔记本 WSL2, x86 Linux）**：使用 `rknn-toolkit2 2.3.2` 完成 ONNX→RKNN 转换并执行 INT8 量化。
2. **模型传输**：通过 `scp` 将生成的 `.rknn` 模型拷贝到 Orange Pi 5。
3. **板端推理**：Orange Pi 5 仅用 `rknn-toolkit-lite2` 加载模型并运行推理（板端不具备模型转换能力）。

> 同一套工具链已自主将 **YOLOv8n** 端到端转换并部署（PC 转换→INT8→上板→板端三核实测 **40.55 FPS**，完整基准见 [`rk3588-npu-benchmark`](https://github.com/15573/rk3588-npu-benchmark)）；本仓库演示的是 YOLOv5s 课堂人数统计 demo。

---

## 快速开始（板端）

1. **安装环境（推荐使用清华源）**
```bash
pip install rknn-toolkit-lite2==2.3.2 'numpy==1.26.4' opencv-python -i https://pypi.tuna.tsinghua.edu.cn/simple
```

2. **下载预转换 INT8 模型**
模型文件未直接入库（8.4 MB），请下载并放置在项目根目录：
[下载链接](https://raw.githubusercontent.com/airockchip/rknn-toolkit2/master/rknpu2/examples/rknn_yolov5_demo/model/RK3588/yolov5s-640-640.rknn)
MD5 校验：`7ec21e5874a3ec6f112b1f7a21febab9`

3. **运行人数统计**
```bash
python3 classroom_count.py 0 150
```
- 参数：`0` 为摄像头编号，`150` 为处理帧数。
- 程序运行于 **headless** 模式，输出全部写入 `/dev/shm/cdemo/out/`（内存文件系统）：
  - 带检测框的视频：`demo.avi`
  - 周期性抓拍：`snap_*.jpg`
- 板端无显示器时，可使用 `scp`/`pscp` 将输出文件拉回本地查看。

---

## 项目结构

```
.
├── classroom_count.py          # 主程序：实时检测 + 人数统计（headless）
├── classroom_stream.py         # 流式版本
├── detect_image.py             # 静态图检测
├── coco_80_labels_list.txt     # COCO 80 类标签
├── 00验机记录20260611.md       # Orange Pi 5 二手验机 + NPU 基准记录
├── assets/                     # 演示 gif 与结果图
│   ├── demo.gif
│   └── result.jpg
├── .gitignore                  # 排除 .rknn 模型、原始 .avi 等大文件
└── README.md
```
> `.rknn` 模型文件、原始 `*.avi` 视频不纳入版本控制。

---

## 工程要点 & 踩坑记录

以下均为**实际工程中踩过的坑**，体现了对 INT8 量化部署与 RKNPU 的深入理解。

1. **模型导出已内置 sigmoid，后处理严禁再次应用**
   YOLOv5s 在导出为 RKNN 时已融合 sigmoid 层，手写的 `decode()` 函数中**绝对不能再调用 sigmoid**。若误加，所有检测分数会被压缩至约 0.51，导致大量误检（全图大框）。

2. **RKNNLite 输入强制 4 维 `(1, H, W, 3)`**
   推理前需将单帧 `rgb` 数组扩展为 `rgb[None]`，补上 batch 维度，否则接口不认。

3. **OBJ_THRESH 设置需结合实际场景**
   阈值设为 `0.5`；若过低（如 0.3），桌面杂物（充电器、水杯等）易被误检为 `person`。

4. **将输出写入内存文件系统 `/dev/shm`**
   避免持续写入 TF 卡（劣质卡可能触发 I/O hang，导致系统崩溃）。程序输出路径硬编码为 `/dev/shm/cdemo/out/`。

5. **numpy 锁定 1.26.4，禁止升级**
   numpy 2.x 与 opencv-python 存在 ABI 冲突，升级后将导致推理进程崩溃。部署时务必强锁版本。

6. **启动时的模型警告可忽略**
   静态输入 shape 的模型在第一次加载时可能输出 `RKNN_ERR_MODEL_INVALID` 或类似 `query dynamic range` 的警告，属于正常现象，不影响推理。

---

## 致谢

YOLOv5s RKNN 预转换模型来自 [airockchip/rknn-toolkit2](https://github.com/airockchip/rknn-toolkit2)。

## License

MIT © ysx
