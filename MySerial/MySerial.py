#!/usr/bin/python
import serial


class MySerial:
    def __init__(self, port, baudrate):
        self.recv_data = None
        self.port = serial.Serial(port, baudrate)
        if self.port.is_open:
            print(f"Successfully opened {self.port.portstr} serial port.")
        else:
            print("Failed to open the serial port.")

        self.recvmsg = ""
        # 设置标志以停止线程
        self.stop_thread = True

    def hexshow(self, data):
        hex_data = ''
        hLen = len(data)
        for i in range(hLen):
            hhex = '%02x' % data[i]
            hex_data += hhex
        return hex_data

    def hexsend(self, string_data):
        hex_data = bytes.fromhex(string_data)
        return hex_data

    def receivemsg(self):
        """接收数据"""
        while self.stop_thread:
            try:
                # 获取当前在缓冲区等待读取的数据量
                size = self.port.in_waiting
                # print(size)
                if size:
                    # 读取串口中所有的数据，放在recdata里，返回字节数组（bytes类型，以十六进制显示）
                    self.recv_data = self.port.read_all()
                    # print(self.recv_data)
                    i = 0
                    while i < len(self.recv_data):
                        # 判断开头是不是5555
                        if self.recv_data[i] == 0x55 and self.recv_data[i + 1] == 0x55:
                            data_len = self.recv_data[i + 3]
                            # 将接受的二进制数据转化为十六进制字符串
                            self.recvmsg = self.hexshow(self.recv_data[i: i + data_len + 2])
                            i = i + data_len + 2
                            # print(self.recvmsg)
                        else:
                            i += 1
                            continue
            except Exception as e:
                print(e)

    def sendmsg(self, sendData):
        senddata = self.hexsend(sendData)
        self.port.write(senddata)


Arm_Serial = MySerial('COM5', baudrate=9600)

