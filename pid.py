"""
@Project : YOLO_Track 
@File    : pid.py
@IDE     : PyCharm 
@Author  : MaFukang
@Date    : 2024/10/25 上午9:44 
"""


def _clamp(value, limits):
    lower, upper = limits
    if value is None:
        return None
    elif (upper is not None) and (value > upper):
        return upper
    elif (lower is not None) and (value < lower):
        return lower
    return value


class PID(object):
    """一个简单的PID控制器。"""

    def __init__(
            self,
            Kp=1.0,
            Ki=0.0,
            Kd=0.0,
            setpoint=0,
            sample_time=0.01,
            output_limits=(None, None),
            auto_mode=True,
            proportional_on_measurement=False,
            differential_on_measurement=True,
            error_map=None,
            time_fn=None,
            starting_output=0.0,
    ):
        """
        初始化新的PID控制器。

        :param Kp: 比例增益Kp的值
        :param Ki: 积分增益Ki的值
        :param Kd: 微分增益Kd的值
        :param setpoint: PID试图达到的初始设定点
        :param sample_time: 控制器生成新输出值的时间（秒）。PID在不断调用时工作最好（例如，在循环中），但采样时间应设置为每次更新之间的时间差（接近）恒定。如果设置为None，PID将在每次调用时计算新的输出值。
        :param output_limits: 初始输出限制，作为具有两个元素的可迭代对象，例如：(lower, upper)。输出永远不会低于下限或高于上限。任一限制也可以设置为None，以便在该方向上没有限制。设置输出限制还可以避免积分饱和，因为积分项将永远无法在限制之外增长。
        :param auto_mode: 控制器是否应启用（自动模式）或不启用（手动模式）
        :param proportional_on_measurement: 比例项是否应直接在输入上计算，而不是在误差上（这是传统方式）。使用测量上的比例可以避免某些类型系统的超调。
        :param differential_on_measurement: 微分项是否应直接在输入上计算，而不是在误差上（这是传统方式）。
        :param error_map: 将误差值转换为另一个约束值的函数。
        :param time_fn: 用于获取当前时间的函数，如果为None则使用默认值。该函数应不带参数并返回一个表示当前时间的数字。默认是使用time.monotonic()（如果可用），否则使用time.time()。
        :param starting_output: PID输出的起始点。如果您开始控制的系统已经在设定点，可以将其设置为您对PID应在第一次调用时输出的最佳猜测，以避免PID输出为零并使系统远离设定点。
        """
        self.Kp, self.Ki, self.Kd = Kp, Ki, Kd
        self.setpoint = setpoint
        self.sample_time = sample_time

        self._min_output, self._max_output = None, None
        self._auto_mode = auto_mode
        self.proportional_on_measurement = proportional_on_measurement
        self.differential_on_measurement = differential_on_measurement
        self.error_map = error_map

        self._proportional = 0
        self._integral = 0
        self._derivative = 0

        self._last_time = None
        self._last_output = None
        self._last_error = None
        self._last_input = None

        if time_fn is not None:
            # 使用用户提供的时间函数
            self.time_fn = time_fn
        else:
            import time

            try:
                # 获取单调时间以确保时间差始终为正
                self.time_fn = time.monotonic
            except AttributeError:
                # time.monotonic() 不可用（使用 Python < 3.3），回退到 time.time()
                self.time_fn = time.time

        self.output_limits = output_limits
        self.reset()

        # 设置控制器的初始状态
        self._integral = _clamp(starting_output, output_limits)

    def __call__(self, input_, dt=None):
        """
        更新PID控制器。

        使用*input_*调用PID控制器，并在sample_time秒过去后计算并返回控制输出。如果没有计算出新的输出，则返回之前的输出（如果还没有计算出值则返回None）。

        :param dt: 如果设置，则使用此值作为时间步长，而不是实际时间。这可以在模拟中使用，当模拟时间与实际时间不同。
        """
        if not self.auto_mode:
            return self._last_output

        now = self.time_fn()
        if dt is None:
            dt = now - self._last_time if (now - self._last_time) else 1e-16
        elif dt <= 0:
            raise ValueError('dt的值为负数 {}, 必须为正'.format(dt))

        if self.sample_time is not None and dt < self.sample_time and self._last_output is not None:
            # 仅在每sample_time秒更新
            return self._last_output

        # 计算误差项
        error = self.setpoint - input_
        d_input = input_ - (self._last_input if (self._last_input is not None) else input_)
        d_error = error - (self._last_error if (self._last_error is not None) else error)

        # 检查是否必须映射误差
        if self.error_map is not None:
            error = self.error_map(error)

        # 计算比例项
        if not self.proportional_on_measurement:
            # 常规比例-误差，仅设置比例项
            self._proportional = self.Kp * error
        else:
            # 将测量上的比例误差添加到误差总和中
            self._proportional -= self.Kp * d_input

        # 计算积分和微分项
        self._integral += self.Ki * error * dt
        self._integral = _clamp(self._integral, self.output_limits)  # 避免积分饱和

        if self.differential_on_measurement:
            self._derivative = -self.Kd * d_input / dt
        else:
            self._derivative = self.Kd * d_error / dt

        # 计算最终输出
        output = self._proportional + self._integral + self._derivative
        output = _clamp(output, self.output_limits)

        # 记录状态
        self._last_output = output
        self._last_input = input_
        self._last_error = error
        self._last_time = now

        return output

    def __repr__(self):
        return (
            '{self.__class__.__name__}('
            'Kp={self.Kp!r}, Ki={self.Ki!r}, Kd={self.Kd!r}, '
            'setpoint={self.setpoint!r}, sample_time={self.sample_time!r}, '
            'output_limits={self.output_limits!r}, auto_mode={self.auto_mode!r}, '
            'proportional_on_measurement={self.proportional_on_measurement!r}, '
            'differential_on_measurement={self.differential_on_measurement!r}, '
            'error_map={self.error_map!r}'
            ')'
        ).format(self=self)

    @property
    def components(self):
        """
        上次计算的P、I和D项作为单独组件的元组。对可视化控制器的作用或调节难以调节的系统非常有用。
        """
        return self._proportional, self._integral, self._derivative

    @property
    def tunings(self):
        """控制器使用的调节值，作为元组：(Kp, Ki, Kd)。"""
        return self.Kp, self.Ki, self.Kd

    @tunings.setter
    def tunings(self, tunings):
        """设置PID调节值。"""
        self.Kp, self.Ki, self.Kd = tunings

    @property
    def auto_mode(self):
        """控制器当前是否启用（自动模式）或不启用。"""
        return self._auto_mode

    @auto_mode.setter
    def auto_mode(self, enabled):
        """启用或禁用PID控制器。"""
        self.set_auto_mode(enabled)

    def set_auto_mode(self, enabled, last_output=None):
        """
        启用或禁用PID控制器，选择性地设置最后的输出值。

        如果某些系统已经手动控制，并且PID应接管，则此操作非常有用。在这种情况下，将自动模式设置为False以禁用PID，然后在PID应再次开启时，传递最后的输出变量（控制变量），它将在PID设置为自动模式时作为起始I项。

        :param enabled: 是否应启用自动模式，True或False
        :param last_output: 上一次输出或控制变量，当从手动模式切换到自动模式时，PID应从该值开始。PID已经处于自动模式时没有效果。
        """
        if enabled and not self._auto_mode:
            # 从手动模式切换到自动模式，重置
            self.reset()

            self._integral = last_output if (last_output is not None) else 0
            self._integral = _clamp(self._integral, self.output_limits)

        self._auto_mode = enabled

    @property
    def output_limits(self):
        """
        当前输出限制作为2元组：(lower, upper)。

        参见：PID.__init__中的*output_limits*参数。
        """
        return self._min_output, self._max_output

    @output_limits.setter
    def output_limits(self, limits):
        """设置输出限制。"""
        if limits is None:
            self._min_output, self._max_output = None, None
            return

        min_output, max_output = limits

        if (None not in limits) and (max_output < min_output):
            raise ValueError('下限必须小于上限')

        self._min_output = min_output
        self._max_output = max_output

        self._integral = _clamp(self._integral, self.output_limits)
        self._last_output = _clamp(self._last_output, self.output_limits)

    def reset(self):
        """
        重置PID控制器内部状态。

        这将每个项设置为0，并清除积分项、最后输出和最后输入（用于微分计算）。
        """
        self._proportional = 0
        self._integral = 0
        self._derivative = 0

        self._integral = _clamp(self._integral, self.output_limits)

        self._last_time = self.time_fn()
        self._last_output = None
        self._last_input = None
