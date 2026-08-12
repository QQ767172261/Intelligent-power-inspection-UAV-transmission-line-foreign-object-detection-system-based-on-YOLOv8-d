**智慧电力-基于YOLOv8深度学习的输电线路异物检测系统**
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/41fe43bec7394fa39af8c14380b6fba3.png)

基于 **YOLOv8 + PyQt5** 的输电线路异物检测系统的完整实现方案。该系统支持图片、视频和摄像头的实时检测，能够识别鸟巢、风筝、气球等异物。

以下是详细的代码构建步骤。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/b0d7cc43f9d94da1b2ff72f41605ed73.png)

### 环境依赖

首先，确保安装了以下库：

```bash
pip install PyQt5 ultralytics opencv-python pandas openpyxl
```

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/1f60be00642c42a5865be32e6a7e8d9b.png)
### 项目结构

建议创建以下文件夹结构以保持整洁：

```text
PowerLine_Detection/
├── main.py                  # 主程序入口
├── ui_main.py               # UI界面代码
├── detect.py                # 检测逻辑核心
├── models/
│   └── best.pt              # 训练好的YOLOv8模型权重
├── test_images/
│   └── test.jpg             # 测试图片
└── datasets/
    └── data.yaml            # 数据集配置文件
```

### 核心代码实现
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/b420558986734c72b3fb973fc5b745bd.png)

#### UI 界面代码 (`ui_main.py`)

此代码生成了你提供的截图中的界面布局（包含打开图片/视频、结果显示表格等）。

```python
# -*- coding: utf-8 -*-

from PyQt5.QtWidgets import (QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
                             QPushButton, QLabel, QTableWidget, QTableWidgetItem, 
                             QFileDialog, QComboBox, QSlider, QApplication, QStyleFactory)
from PyQt5.QtGui import QPixmap, QImage, QFont
from PyQt5.QtCore import Qt, QTimer, QThread, pyqtSignal
import sys
import os

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("基于深度学习的输电线路异物检测系统")
        self.setGeometry(100, 100, 1200, 800)
        
        # 设置样式
        self.setStyleSheet("""
            QMainWindow { background-color: #f0f0f0; }
            QLabel { color: #333; font-size: 14px; }
            QPushButton { 
                background-color: #007BFF; color: white; border: none; padding: 8px 16px; 
                border-radius: 4px; font-size: 14px; 
            }
            QPushButton:hover { background-color: #0056b3; }
            QPushButton#saveBtn { background-color: #28a745; }
            QPushButton#exitBtn { background-color: #dc3545; }
            QGroupBox { border: 1px solid #ccc; margin-top: 10px; font-weight: bold; }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 5px; }
        """)

        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)

        # 左侧：图像显示区域
        left_layout = QVBoxLayout()
        self.image_label = QLabel("图像显示区域")
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setStyleSheet("border: 2px dashed #aaa; background-color: #eee;")
        left_layout.addWidget(self.image_label)

        # 右侧：控制与结果区域
        right_layout = QVBoxLayout()

        # 参数设置 GroupBox
        from PyQt5.QtWidgets import QGroupBox, QFormLayout, QDoubleSpinBox
        param_group = QGroupBox("检测参数设置")
        param_layout = QFormLayout()
        self.conf_spin = QDoubleSpinBox()
        self.conf_spin.setRange(0.0, 1.0)
        self.conf_spin.setValue(0.25)
        self.conf_spin.setSingleStep(0.05)
        
        self.iou_spin = QDoubleSpinBox()
        self.iou_spin.setRange(0.0, 1.0)
        self.iou_spin.setValue(0.45)
        self.iou_spin.setSingleStep(0.05)
        
        self.show_labels = QCheckBox("显示标签名称与置信度")
        self.show_labels.setChecked(True)
        
        param_layout.addRow("置信度阈值:", self.conf_spin)
        param_layout.addRow("交并比阈值:", self.iou_spin)
        param_layout.addRow(self.show_labels)
        param_group.setLayout(param_layout)

        # 检测结果 GroupBox
        result_group = QGroupBox("检测结果")
        result_layout = QVBoxLayout()
        self.time_label = QLabel("用时: -- s")
        self.count_label = QLabel("目标数目: --")
        self.type_label = QLabel("类型: --")
        self.confidence_label = QLabel("置信度: --%")
        self.position_label = QLabel("目标位置: \nxmin: --\nymin: --\nxmax: --\nymax: --")
        
        result_layout.addWidget(self.time_label)
        result_layout.addWidget(self.count_label)
        result_layout.addWidget(self.type_label)
        result_layout.addWidget(self.confidence_label)
        result_layout.addWidget(self.position_label)
        result_group.setLayout(result_layout)

        # 操作按钮
        btn_layout = QHBoxLayout()
        self.btn_img = QPushButton("打开图片")
        self.btn_video = QPushButton("打开视频")
        self.btn_camera = QPushButton("打开摄像头")
        self.btn_save = QPushButton("保存")
        self.btn_exit = QPushButton("退出")
        
        self.btn_save.setObjectName("saveBtn")
        self.btn_exit.setObjectName("exitBtn")
        
        btn_layout.addWidget(self.btn_img)
        btn_layout.addWidget(self.btn_video)
        btn_layout.addWidget(self.btn_camera)
        btn_layout.addWidget(self.btn_save)
        btn_layout.addWidget(self.btn_exit)

        # 表格显示
        self.table = QTableWidget()
        self.table.setColumnCount(6)
        self.table.setHorizontalHeaderLabels(["序号", "文件路径", "类别", "置信度", "坐标位置", "操作"])
        self.table.horizontalHeader().setStretchLastSection(True)

        right_layout.addWidget(param_group)
        right_layout.addWidget(result_group)
        right_layout.addLayout(btn_layout)
        right_layout.addWidget(self.table)

        main_layout.addLayout(left_layout, 60)  # 左侧占60%宽度
        main_layout.addLayout(right_layout, 40) # 右侧占40%宽度

        # 初始化
        self.cap = None
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_frame)
```

#### 检测逻辑核心 (`detect.py`)

此模块负责加载 YOLOv8 模型并执行推理。

```python
# detect.py
from ultralytics import YOLO
import cv2
import time
import torch

class Detector:
    def __init__(self, model_path='models/best.pt', conf=0.25, iou=0.45):
        # 检查设备
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"Using device: {self.device}")
        
        # 加载模型
        self.model = YOLO(model_path)
        self.model.to(self.device)
        
        # 设置参数
        self.conf = conf
        self.iou = iou
        
        # 类别名称 (根据你的数据集修改)
        self.names = ['nest', 'kite', 'balloon'] # 示例：鸟巢、风筝、气球

    def predict(self, img):
        """执行推理"""
        start_time = time.time()
        
        # 使用 YOLOv8 的 predict 方法
        results = self.model.predict(
            img, 
            conf=self.conf, 
            iou=self.iou, 
            imgsz=640, 
            device=self.device,
            verbose=False
        )
        
        # 解析结果
        boxes = []
        scores = []
        classes = []
        
        for result in results:
            if result.boxes is not None:
                for box in result.boxes:
                    xyxy = box.xyxy[0].cpu().numpy()
                    score = box.conf[0].cpu().numpy()
                    cls = int(box.cls[0].cpu().numpy())
                    boxes.append(xyxy)
                    scores.append(score)
                    classes.append(cls)
        
        elapsed_time = time.time() - start_time
        return boxes, scores, classes, elapsed_time

    def draw_results(self, img, boxes, scores, classes, show_labels=True):
        """在图像上绘制结果"""
        for box, score, cls in zip(boxes, scores, classes):
            x1, y1, x2, y2 = map(int, box)
            color = (0, 255, 0) # BGR
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            
            if show_labels:
                label = f'{self.names[cls]} {score:.2f}'
                (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
                cv2.rectangle(img, (x1, y1-20), (x1+w, y1), color, -1)
                cv2.putText(img, label, (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1, cv2.LINE_AA)
        
        return img
```

#### 主程序 (`main.py`)

连接 UI 和 检测逻辑。

```python
# main.py
import sys
import cv2
import os
from PyQt5.QtWidgets import QApplication, QMainWindow, QFileDialog, QMessageBox
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtCore import Qt, QTimer
import pandas as pd
from ui_main import MainWindow
from detect import Detector

class App(MainWindow):
    def __init__(self):
        super().__init__()
        
        # 初始化检测器
        self.detector = Detector()
        
        # 连接信号与槽
        self.btn_img.clicked.connect(self.open_image)
        self.btn_video.clicked.connect(self.open_video)
        self.btn_camera.clicked.connect(self.open_camera)
        self.btn_save.clicked.connect(self.save_results)
        self.btn_exit.clicked.connect(self.close)
        
        self.is_camera_open = False
        
    def open_image(self):
        """打开图片并检测"""
        file_path, _ = QFileDialog.getOpenFileName(self, "选择图片", "", "Images (*.jpg *.jpeg *.png)")
        if file_path:
            img = cv2.imread(file_path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            self.process_and_display(img, file_path)

    def open_video(self):
        """打开视频文件"""
        file_path, _ = QFileDialog.getOpenFileName(self, "选择视频", "", "Videos (*.mp4 *.avi)")
        if file_path:
            self.cap = cv2.VideoCapture(file_path)
            self.timer.start(30)
            self.is_camera_open = False

    def open_camera(self):
        """打开摄像头"""
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            QMessageBox.warning(self, "错误", "无法打开摄像头")
            return
        self.timer.start(30)
        self.is_camera_open = True

    def update_frame(self):
        """定时器更新视频帧"""
        ret, frame = self.cap.read()
        if ret:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            file_path = "camera_frame.jpg" if self.is_camera_open else "video_frame.jpg"
            self.process_and_display(frame, file_path, update_label=False)
        else:
            self.timer.stop()
            if self.is_camera_open:
                self.cap.release()

    def process_and_display(self, img, file_path, update_label=True):
        """处理图像并更新界面"""
        boxes, scores, classes, time_used = self.detector.predict(img)
        img_show = self.detector.draw_results(img.copy(), boxes, scores, classes, self.show_labels.isChecked())
        
        # 更新图像显示
        h, w, c = img_show.shape
        q_img = QImage(img_show.data, w, h, w*c, QImage.Format_RGB888)
        self.image_label.setPixmap(QPixmap.fromImage(q_img).scaled(self.image_label.size(), Qt.KeepAspectRatio))
        
        # 更新结果文本
        if update_label:
            self.time_label.setText(f"用时: {time_used:.3f} s")
            self.count_label.setText(f"目标数目: {len(boxes)}")
            
            if boxes:
                # 只显示第一个检测到的目标的详细信息（可根据需求修改）
                box = boxes[0]
                score = scores[0]
                cls = classes[0]
                self.type_label.setText(f"类型: {self.detector.names[cls]}")
                self.confidence_label.setText(f"置信度: {score*100:.2f} %")
                self.position_label.setText(f"目标位置: \nxmin: {int(box[0])}\nymin: {int(box[1])}\nxmax: {int(box[2])}\nymax: {int(box[3])}")
            else:
                self.type_label.setText("类型: 无")
                self.confidence_label.setText("置信度: --")
                self.position_label.setText("目标位置: \nxmin: --\nymin: --\nxmax: --\nymax: --")
        
        # 更新表格
        row_position = self.table.rowCount()
        self.table.insertRow(row_position)
        self.table.setItem(row_position, 0, QTableWidgetItem(str(row_position+1)))
        self.table.setItem(row_position, 1, QTableWidgetItem(file_path))
        self.table.setItem(row_position, 2, QTableWidgetItem(self.detector.names[classes[0]] if classes else "无"))
        self.table.setItem(row_position, 3, QTableWidgetItem(f"{scores[0]*100:.2f}%" if scores else "--"))
        self.table.setItem(row_position, 4, QTableWidgetItem(str(boxes[0]) if boxes else "--"))

    def save_results(self):
        """保存检测结果到Excel"""
        data = []
        for row in range(self.table.rowCount()):
            row_data = []
            for col in range(5): # 前5列
                item = self.table.item(row, col)
                row_data.append(item.text() if item else "")
            data.append(row_data)
        
        df = pd.DataFrame(data, columns=["序号", "文件路径", "类别", "置信度", "坐标位置"])
        save_path, _ = QFileDialog.getSaveFileName(self, "保存结果", "detection_results.xlsx", "Excel Files (*.xlsx)")
        if save_path:
            df.to_excel(save_path, index=False)
            QMessageBox.information(self, "成功", "结果已保存")

if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = App()
    window.show()
    sys.exit(app.exec_())
```

### 使用说明

1. 将 `best.pt` 放入 `models/` 文件夹。
2. 运行 `main.py`。
3. 点击“打开图片”选择测试图片，系统将自动进行检测并在右侧显示结果。
4. 支持切换为视频或摄像头模式。




![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/bcb61fa8e86647db9dfcc541e053d32e.png)

