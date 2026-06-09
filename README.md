# YOLO_Track

基于 YOLO 的目标跟踪系统，支持 PID 控制和串口通信。

## 功能特性

- YOLO 目标检测与跟踪
- PID 控制器
- 串口通信 (MySerial)
- PyQt5 图形界面
- NCNN 模型支持

## 环境依赖

```
PyQt5
opencv-python
numpy
PyYAML
serial (pyserial)
```

## 目录结构

```
YOLO_Track/
├── YOLO_Track.py      # 主程序
├── main.py             # 入口文件
├── pid.py              # PID控制器
├── MySerial/           # 串口通信模块
├── weights/            # YOLO模型权重
└── prompt.png          # 界面截图
```

## 使用方法

```bash
python main.py
```

## 界面预览

![track](track.png)
