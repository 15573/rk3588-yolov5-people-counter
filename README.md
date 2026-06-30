# YOLOv8n + RK3588 NPU INT8 实时目标检测

## 硬件
- Orange Pi 5 V1.2 (RK3588S, 8GB, 3核 NPU 6TOPS)
- GEMBIRD USB2.0 摄像头 640×480

## 环境
- Ubuntu 22.04 Server, kernel 6.1.99
- rknn-toolkit-lite2 2.3.2, numpy 1.26.4, opencv 4.11

## 快速启动
cd ~/classroom_demo
python3 classroom_count.py 0 100

## 性能基准
NPU 三核 INT8: 推理 16.5ms, 60.7 FPS
