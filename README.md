# OpenCV Color Tracking Demo

这是一个基于 OpenCV 的颜色目标追踪学习项目。

## 功能

- 使用摄像头实时追踪指定颜色目标
- 支持红色、绿色、蓝色、黄色目标切换
- 计算目标中心点坐标
- 判断目标位于左侧、中间、右侧
- 根据目标面积粗略判断远近
- 生成简单控制指令
- 保存检测视频
- 保存 CSV 检测日志
- 将 CSV 日志绘制成轨迹图

## 项目结构

```text
opencv-color-tracking-demo/
├── color_tracking.py
├── color_tracking_v2.py
├── color_tracking_v3.py
├── color_tracking_v4.py
├── color_tracking_v5.py
├── color_tracking_v6.py
├── plot_tracking_log.py
├── requirements.txt
├── README.md
├── .gitignore
├── run_tracking.bat
└── run_plot.bat