"""
@Project : YOLO_Track 
@File    : main.py
@IDE     : PyCharm 
@Author  : MaFukang
@Date    : 2025/5/21 下午3:20
"""
import os
import sys
import cv2
import time
import numpy as np
from PyQt5.QtGui import *
from PyQt5.QtCore import *
from PyQt5.QtWidgets import *
from queue import Queue
from ultralytics import YOLO

# 导入自定义库
from YOLO_Track import Ui_MainWindow
from MySerial.MySerial import Arm_Serial
from pid import PID

SET_ANGLE_CMD = "03"
RUN_GROUP_CMD = "06"
GET_ANGLE_CMD = "15"


# 自定义 QT 线程类
class MyThread(QThread):
    def __init__(self, function, parent=None):
        super(MyThread, self).__init__(parent)
        self.function = function
        self.start()

    def run(self):
        self.function()


def set_led(label: QLabel, color: int, size=20):
    # 清空标签文字
    label.setText("")
    # 设置最小和最大宽度高度
    min_width = f"min-width: {size}px;"
    min_height = f"min-height: {size}px;"
    max_width = f"max-width: {size}px;"
    max_height = f"max-height: {size}px;"
    # 设置边框形状及边框
    border_radius = f"border-radius: {size // 2}px;"
    border = "border: 1px solid black;"
    # 设置背景颜色
    background = "background-color: "
    if color == 1:
        background += "rgb(255, 0, 0);"  # 红色
    elif color == 2:
        background += "rgb(0, 255, 0);"  # 绿色
    # 设置样式表
    style_sheet = min_width + min_height + max_width + max_height + border_radius + border + background
    label.setStyleSheet(style_sheet)


def create_message_box(title, content, btn_y, btn_n):
    """
    显示提示消息
    @param title: 标题
    @param content: 提示内容
    @param btn_y: 确认
    @param btn_n: 取消
    @return: None
    """
    prompt_png = './images/prompt.png'
    message_box = QMessageBox()
    message_box.setWindowIcon(QIcon(prompt_png))
    message_box.setWindowTitle(title)
    message_box.setText(content)
    message_box.setStandardButtons(QMessageBox.Yes | QMessageBox.No)
    button_y = message_box.button(QMessageBox.Yes)
    button_y.setText(btn_y)
    button_n = message_box.button(QMessageBox.No)
    button_n.setText(btn_n)
    message_box.exec_()
    if message_box.clickedButton() == button_y:
        return True
    else:
        return False


def set_multi_servo(servo_id_list, servo_angle_list, time):
    cmd_str = ""
    # 使用hex()函数将整数转换为16进制字符串, 去掉'0x'前缀, 并补全4位
    time_str = hex(time)[2:].zfill(4)
    # 低两位在前, 高两位在后
    time_str = time_str[2:] + time_str[:-2]
    time_str = time_str.upper()
    servo_num = hex(len(servo_id_list))[2:].zfill(2)
    cmd_len = hex(5 + len(servo_id_list) * 3)[2:].zfill(2)
    for i in range(len(servo_id_list)):
        # 使用hex()函数将整数转换为16进制字符串, 去掉'0x'前缀, 并补全4位
        servo_angle = hex(servo_angle_list[i])[2:].zfill(4)
        # 格式化舵机ID
        servo_id = hex(servo_id_list[i])[2:].zfill(2)
        # 低两位在前, 高两位在后
        servo_angle = servo_angle[2:] + servo_angle[:-2]
        # 转换为大写
        cmd_str += (servo_id + servo_angle).upper()
    Arm_Serial.sendmsg("5555" + cmd_len + SET_ANGLE_CMD + servo_num + time_str + cmd_str)


class MyWindow(QMainWindow, Ui_MainWindow):
    signal_display_img = pyqtSignal(int, np.ndarray)

    def __init__(self):
        super(MyWindow, self).__init__()
        self.setupUi(self)
        self.setWindowFlags(Qt.FramelessWindowHint)  # 去掉标题栏和边框的代码

        self.camera = 1  # 摄像头编号
        self.cap = None
        Arm_Serial.sendmsg("555505060A0100")  # 机械臂归中

        # 各种标志位
        self.cap_flag = False  # 摄像头是否打开标志位
        self.is_shown = False  # 是否显示画面标志位
        self.track_flag = False  # 是否开始追踪标志位
        self.count_flag = True  # 是否开始计数标志位
        self.queue_put_flag = True

        # 初始化显示界面的变量
        self.showImage = None
        self.detect_img = Queue(maxsize=2)
        self.showImage_box = None
        self.arm_runtime = 40

        # 初始化 PID 参数
        self.pid_x = PID(0.05, 0.02, 0.2, setpoint=520, sample_time=1.2)

        # 跟随坐标点
        self.x, self.y = 0, 0
        self.detect_frame = None

        # 初始化机械臂舵机角度
        self.arm_angle = [0, 500, 500, 500, 500, 500, 500]
        # 机械臂舵机角度范围    # [100, 1000] 舵机 3 限位值  [80, 880]# 舵机 4 限位值
        self.arm_angle_range = [[0], [500, 500], [160, 880], [500, 1000], [500, 980], [110, 860], [100, 900]]

        self.model_path = './weights/best_ncnn_model'  # 模型路径
        # self.model_path = './weights/best_int8_ncnn_model'  # 模型路径
        self.model = YOLO(self.model_path, task="detect")  # 创建YOLOv8模型
        self.confidence = 0.5  # 置信度
        self.max_box = {"square": 0, "x": 0, "y": 0}  # 最大框

        self.signal_display_img.connect(self.display_img)

        # 创建摄像头实例
        self.cap = cv2.VideoCapture(self.camera)

        # 判断摄像头是否打开成功
        if not self.cap.isOpened():
            self.cap_flag = False
            # 打开失败弹窗提示
            create_message_box('提示', "打开摄像头失败！\n请检查摄像头连接！", '是', '否')

        # 开启摄像头画面显示线程
        self.show_thread = MyThread(self.show_frame)
        # 开启目标检测线程
        self.detect_thread = MyThread(self.detect)
        # 初始化 LED 指示灯
        set_led(self.label_status_led, 1)
        self.label_tip_status.setText("停止跟踪")

    def open_camera(self):
        """
        打开摄像头
        :return:
        """
        if self.cap_flag:
            create_message_box('提示', "摄像头已打开！", '是', '否')
            return
        # 判断摄像头是否打开
        self.cap_flag = True
        # 开始显示画面
        self.is_shown = True

    def close_camera(self):
        """
        关闭摄像头
        :return:
        """
        if not self.cap_flag:
            create_message_box('提示', "请先打开摄像头！！！", '是', '否')
            return
        self.label_video.clear()
        self.label_box.clear()
        self.cap_flag = False
        self.detect_frame = None

    def detect(self):
        while True:
            if self.detect_frame is not None:
                img = self.detect_frame
                transparent_img = np.ones((480, 640, 4), dtype=np.uint8)
                self.max_box["square"], self.max_box["x"], self.max_box["y"] = 0, 0, 0
                # 对帧进行推理，获取检测结果
                results = self.model.predict(img, imgsz=320)
                # 将检测结果转换为 NumPy 数组
                results_ = results[0].boxes.data.numpy()
                # 遍历每个检测结果
                for res in results_:
                    x1, y1, x2, y2, conf, cls = res  # 解包检测结果
                    x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))  # 将坐标转换为整数
                    square = abs((x2 - x1) * (y2 - y1))  # 计算矩形框的面积
                    if conf > self.confidence:
                        if self.max_box["square"] < square:
                            self.max_box["square"] = square
                            self.max_box["x"], self.max_box["y"] = int(x1 + (x2 - x1) / 2), int(y1 + (y2 - y1) / 2)
                        cv2.rectangle(transparent_img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0, 255), 2,
                                      lineType=cv2.LINE_AA)  # 绘制矩形框
                        # 组合标签内容
                        label = f"{self.model.names[cls]}:{conf:.2f}"
                        # 绘制文本
                        cv2.putText(transparent_img, label, (int(x1), int(y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                                    (0, 255, 0, 255), thickness=2, lineType=cv2.LINE_AA)
                # 返回结果
                x, y = self.max_box["x"], self.max_box["y"]
                if self.track_flag:
                    # 机械臂跟随
                    self.arm_track(x, y)
                # 将NumPy数组转换为QImage
                self.signal_display_img.emit(2, transparent_img)
            else:
                pass

    def show_frame(self):
        """
        显示摄像头画面
        :return:
        """
        while True:
            if self.cap_flag:
                # 记录开始时间
                # start_time = time.perf_counter()
                ret, frame = self.cap.read()  # 读取帧
                # frame = frame[0:480, 0:640]
                if not ret:
                    continue
                self.detect_frame = frame.copy()
                self.signal_display_img.emit(1, frame)

                # # 记录结束时间
                # end_time = time.perf_counter()

                # # 计算并打印耗时
                # duration = end_time - start_time
                # print(f"代码块执行耗时: {duration:.6f} 秒")
            else:
                self.signal_display_img.emit(0, np.array(1))
                time.sleep(1)

    def display_img(self, flag, img):
        """
        flag=0: 清空
        flag=1: camera拍摄的
        flag=2: 检测的框
        """
        if flag == 0:
            self.label_video.clear()
            self.label_box.clear()
        elif flag == 1:
            frame = img
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            show_image = QImage(img_rgb.data.tobytes(), img_rgb.shape[1], img_rgb.shape[0],
                                QImage.Format_RGB888)  # QImage显示
            self.label_video.setPixmap(QPixmap.fromImage(show_image))
        elif flag == 2:
            res_img = img
            # 将NumPy数组转换为QImage
            res_img = QImage(res_img.data.tobytes(), res_img.shape[1], res_img.shape[0], QImage.Format_RGBA8888)
            self.label_box.setPixmap(QPixmap.fromImage(res_img))

    def start_track(self):
        """
        开始跟踪
        :return:
        """
        if not self.cap_flag:
            # 开始跟踪失败弹窗提示
            create_message_box('提示', "请先打开摄像头", '是', '否')
            return
        if self.track_flag:
            # 跟踪中弹窗提示
            create_message_box('提示', "正在跟踪···", '是', '否')
            return
        # 发送机械臂准备跟随命令
        Arm_Serial.sendmsg("555505060B0100")
        # 更新机械臂舵机角度
        self.arm_angle = [0, 500, 500, 880, 860, 500, 500]
        # 设置指示灯状态=
        set_led(self.label_status_led, 2)
        self.label_tip_status.setText("开始跟踪")
        # 开启跟踪
        self.track_flag = True

    def end_track(self):
        """
        结束跟踪
        :return:
        """
        if not self.track_flag:
            # 跟踪中弹窗提示
            create_message_box('提示', "请先开启跟踪！！！", '是', '否')
            return
        self.track_flag = False
        # 设置指示灯状态
        set_led(self.label_status_led, 1)
        self.label_tip_status.setText("停止跟踪")
        # 更新舵机角度
        self.arm_angle = [0, 500, 500, 500, 500, 500, 500]
        # 发送机械臂停止跟随命令
        Arm_Serial.sendmsg("555505060A0100")

    def arm_track(self, x, y):
        """
        机械臂跟随
        :return:
        """
        if x == 0 and y == 0:
            print("未检测到手。")
            return
        # 机械臂跟随 ⬇⬇⬇
        if 0 < x < 640:
            pid_temp = self.pid_x(x)
            if self.pid_x.auto_mode:
                self.arm_angle[6] = int(self.arm_angle[6] + pid_temp)
            print(f"servo6 : {self.arm_angle[6]}, pid_temp : {pid_temp}")
        # 限制机械臂角度

        if self.arm_angle[6] > self.arm_angle_range[6][1]:
            self.arm_angle[6] = self.arm_angle_range[6][1]
            # 超出舵机运行范围,停止进行PID调节
            self.pid_x.auto_mode = False
        elif self.arm_angle[6] < self.arm_angle_range[6][0]:
            self.arm_angle[6] = self.arm_angle_range[6][0]
            self.pid_x.auto_mode = False
        else:
            # 在舵机调节范围内,继续进行PID调节
            self.pid_x.auto_mode = True
        # 发送机械臂角度
        set_multi_servo([6], [self.arm_angle[6]], self.arm_runtime)

    def close_app(self):
        """
        退出
        :return:
        """
        # 释放摄像头
        self.cap.release()
        cv2.destroyAllWindows()  # 关闭所有窗口
        os._exit(0)

    def mini_app(self):
        """
        最小化
        :return:
        """
        self.showMinimized()


if __name__ == '__main__':
    app = QApplication(sys.argv)
    MainWindow = MyWindow()
    MainWindow.show()
    sys.exit(app.exec_())
