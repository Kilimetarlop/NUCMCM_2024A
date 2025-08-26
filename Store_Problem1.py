import numpy as np
import matplotlib.pyplot as plt
from openpyxl import load_workbook
from scipy import integrate  # 用于计算螺线弧长
import pandas as pd


class SpiralEuclideanPoints:
    def __init__(self, a=0, b=0.5, start_theta=15 * np.pi):
        """
        初始化阿基米德螺线参数

        参数:
        a -- 螺线方程参数 (r = a + bθ)
        b -- 螺线方程参数，决定螺线间距
        start_theta -- 起始点对应的角度
        """
        self.a = a
        self.b = b/(2*np.pi)
        self.start_theta = start_theta

        # 存储速度和角度相关信息
        self.velocities = []  # 各点的速度大小
        self.velocity_directions = []  # 各点的速度方向（角度）
        self.line_directions = []  # 各点连线的方向（角度）
        self.angle_velocity_line = []  # 速度方向与连线的夹角
        self.angle_between_lines = []  # 相邻连线之间的夹角

    def _radius(self, theta):
        """根据角度计算半径 r = a + bθ"""
        return self.a + self.b * theta

    def get_position(self, theta):
        """根据角度计算笛卡尔坐标"""
        r = self._radius(theta)
        x = r * np.cos(theta)
        y = r * np.sin(theta)
        return x, y

    def euclidean_distance(self, theta1, theta2):
        """计算两个角度对应的点之间的欧氏距离"""
        x1, y1 = self.get_position(theta1)
        x2, y2 = self.get_position(theta2)
        return np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)

    def _arc_length_element(self, theta):
        """螺线弧长元素 ds = sqrt(r² + (dr/dθ)²) dθ"""
        r = self._radius(theta)
        dr_dtheta = self.b  # 阿基米德螺线的导数
        return np.sqrt(r ** 2 + dr_dtheta ** 2)

    def calculate_arc_length(self, theta_start, theta_end):
        """计算从theta_start到theta_end沿螺线的曲线距离（弧长）"""
        # 确保积分区间正确（theta_end > theta_start时为正距离）
        if theta_end > theta_start:
            theta_start, theta_end = theta_end, theta_start
            sign = -1
        else:
            sign = 1

        # 数值积分计算弧长
        length, _ = integrate.quad(self._arc_length_element, theta_start, theta_end)
        return sign * length

    def find_theta_from_arc_distance(self, ref_theta, distance):
        """
        找到从参考角度ref_theta沿螺线移动指定曲线距离后的角度

        参数:
        ref_theta -- 参考角度（起点）
        distance -- 沿螺线的曲线距离（正数表示向外移动，负数表示向内）

        返回:
        移动后的角度
        """

        # 定义目标函数：当前弧长与目标距离的差
        def arc_length_diff(theta):
            return self.calculate_arc_length(ref_theta, theta) - distance

        # 根据距离方向设置搜索范围
        if distance > 0:  # 向外移动（theta增大）
            left = ref_theta
            right = ref_theta + 0.1  # 初始小范围
            # 扩展范围直到找到足够的弧长
            while arc_length_diff(right) < 0:
                right *= 2
                if right > ref_theta + 1000:
                    raise ValueError("无法找到满足弧长要求的角度")
        else:  # 向内移动（theta减小）
            left = ref_theta - 1000  # 足够小的初始值
            right = ref_theta
            # 扩展范围直到找到足够的弧长
            while arc_length_diff(left) > 0:
                left *= 2
                if left < ref_theta - 1000:
                    raise ValueError("无法找到满足弧长要求的角度")

        # 二分法精确求解
        for _ in range(100):
            mid = (left + right) / 2
            diff = arc_length_diff(mid)

            if abs(diff) < 1e-6:
                return mid
            elif diff < 0:
                left = mid
            else:
                right = mid

        return (left + right) / 2

    def find_next_theta(self, current_theta, target_distance):
        """
        找到从当前角度出发，沿螺线向外移动，使得欧氏距离为目标距离的角度
        约束：
        1. 两点极径差不大于螺距（螺距 = 2πb，阿基米德螺线相邻圈的径向距离）
        2. 快速计算（通过限制搜索范围实现）
        """
        # 计算螺距（相邻两圈的径向距离）：阿基米德螺线每旋转2π，极径增加b*2π
        pitch = 2 * np.pi * self.b  # 螺距值

        def distance_diff(theta):
            return self.euclidean_distance(current_theta, theta) - target_distance

        # 极径差 = r_next - r_current = b*(theta_next - current_theta)
        # 约束极径差 ≤ 螺距 → theta_next - current_theta ≤ 2π → theta_next ≤ current_theta + 2π
        max_theta = current_theta + 2 * np.pi  # 角度上限（确保极径差不超螺距）
        left = current_theta
        right = current_theta + 0.1  # 初始搜索右边界

        # 扩展右边界，但不超过max_theta（避免极径差超限）
        while distance_diff(right) < 0:
            # 每次扩展1/4圈（π/2），平衡速度与精度
            right = min(right + np.pi / 2, max_theta)
            if right >= max_theta:
                # 已达角度上限仍不满足距离，说明在约束范围内无解
                raise ValueError(f"在极径差≤螺距（{pitch:.2f}）的范围内，无法找到欧氏距离为{target_distance}的点")

        # 二分法在[left, max_theta]内精确求解（范围小，迭代快）
        for _ in range(50):  # 50次迭代足以达到1e-15精度，比原100次更快
            mid = (left + right) / 2
            diff = distance_diff(mid)

            if abs(diff) < 1e-9:  # 精度提升，减少迭代次数
                return mid
            elif diff < 0:
                left = mid
            else:
                right = mid

        return (left + right) / 2

    def get_tangent_direction(self, theta):
        """计算螺线在指定角度处的切线方向角"""
        r = self._radius(theta)
        dr_dtheta = self.b  # 阿基米德螺线的导数

        # 计算切线方向角
        tangent_angle = np.arctan2(r, dr_dtheta) + theta
        return tangent_angle

    def get_line_direction(self, theta1, theta2):
        """计算两点连线的方向角（从theta1到theta2）"""
        x1, y1 = self.get_position(theta1)
        x2, y2 = self.get_position(theta2)
        return np.arctan2(y2 - y1, x2 - x1)

    def angle_difference(self, angle1, angle2):
        """计算两个角度之间的最小夹角（弧度），范围在[0, π]"""
        diff = np.abs(angle1 - angle2)
        return np.min([diff, 2 * np.pi - diff])

    def calculate_angles(self, thetas):
        """计算所有需要的角度关系"""
        # 计算各点的速度方向：
        # - 第一个点：螺线切线方向
        # - 其他点：与前一个点的连线方向（即从当前点指向前一个点的反方向）
        self.velocity_directions = []
        if thetas:  # 确保有至少一个点
            # 第一个点的速度方向：螺线切线方向
            self.velocity_directions.append(self.get_tangent_direction(thetas[0]))

            # 从第二个点开始，速度方向也为螺线切线方向
            for i in range(1, len(thetas)):
                line_dir = self.get_tangent_direction(thetas[i])
                self.velocity_directions.append(line_dir)

        # 计算各点连线的方向（从当前点到下一个点）
        self.line_directions = []
        for i in range(len(thetas) - 1):
            line_dir = self.get_line_direction(thetas[i], thetas[i + 1])
            self.line_directions.append(line_dir)

        # angle_velocity_line_fore=[I]中的序号表示第I块板子

        # 计算速度方向与连线的夹角（板子前一个点的速度方向与当前连线）
        self.angle_velocity_line_fore = []
        for i in range(len(self.velocity_directions) - 1):
            angle = self.angle_difference(self.velocity_directions[i], self.line_directions[i])
            self.angle_velocity_line_fore.append(angle)

        # 计算速度方向与连线的夹角（板子后点的速度方向与前一段连线）
        self.angle_velocity_line_after = []
        for i in range(1, len(self.velocity_directions)):
            angle = self.angle_difference(self.velocity_directions[i], self.line_directions[i - 1])
            self.angle_velocity_line_after.append(angle)

        # # 计算相邻连线和速度之间的夹角
        # self.angle_between_lines = []
        # for i in range(1, len(self.line_directions)):
        #     angle = self.angle_difference(self.line_directions[i], self.line_directions[i - 1])
        #     self.angle_between_lines.append(angle)

    def calculate_velocities(self, first_velocity):
        """
        根据递推关系计算各点的速度

        参数:
        first_velocity -- 第一个点的速度大小
        """
        # 初始化速度列表，第一个点的速度已知
        self.velocities = [first_velocity]

        # # 计算第二个点的速度（使用第一个点的速度方向与AB连线的夹角）
        # if len(self.angle_velocity_line_fore) > 0:
        #     # 这里是递推关系的位置
        #     angle1 = self.angle_velocity_line_fore[0] # A点切线与AB连线的夹角
        #     angle2 = self.angle_velocity_line_after[0] # AB点连线与BC连线的夹角
        #     # 示例：请替换为实际递推公式
        #     v2 = self.velocities[0] * (np.cos(angle1)/np.cos(angle2))
        #     self.velocities.append(v2)

        # 计算第三个及以后点的速度（使用连线之间的夹角）
        for i in range(1, len(self.angle_velocity_line_fore)):
            # 这里是递推关系的位置
            angle_before = self.angle_velocity_line_fore[i]
            angle = self.angle_velocity_line_after[i]
            # 示例：请替换为实际递推公式
            vi = self.velocities[i - 1] * (np.cos(angle_before) / np.cos(angle))
            self.velocities.append(vi)

    def generate_points_with_velocities(self, num_points, first_velocity, t):
        """生成指定数量的点并计算各点速度"""
        if num_points < 3:
            raise ValueError("点的数量必须不少于3个")

        points = []
        thetas = [self.start_theta]  # 第一个点的角度
        # 计算第一个点：距离参考点（start_theta）沿螺线曲线距离x的位置
        first_theta = self.find_theta_from_arc_distance(self.start_theta, -t)
        thetas.append(first_theta)
        x0, y0 = self.get_position(first_theta)
        points.append((x0, y0))
        # # 计算第一个点
        # x0, y0 = self.get_position(self.start_theta)
        # points.append((x0, y0))

        # 计算第二个点（距离2.86m）
        theta2 = self.find_next_theta(first_theta, 2.86)
        thetas.append(theta2)
        x2, y2 = self.get_position(theta2)
        points.append((x2, y2))

        # 计算后续点（距离1.65m）
        current_theta = theta2
        for _ in range(2, num_points):
            next_theta = self.find_next_theta(current_theta, 1.65)
            thetas.append(next_theta)
            x, y = self.get_position(next_theta)
            points.append((x, y))
            current_theta = next_theta

        # 计算所有角度关系
        self.calculate_angles(thetas)

        # 根据递推关系计算速度
        self.calculate_velocities(first_velocity)

        return points, thetas, self.velocities


def write_data_to_worksheet(data_list, wb, sheet_name, start_row=2, start_col=2, is_velocity=False):
    """
    通用函数：将数据写入指定工作表

    参数:
    data_list -- 要写入的数据列表
    wb -- 工作簿对象
    sheet_name -- 目标工作表名称
    start_row -- 开始行号
    start_col -- 开始列号
    is_velocity -- 是否为速度数据（速度只有单值，非x,y对）
    """
    # 切换到目标工作表，不存在则创建
    if sheet_name in wb.sheetnames:
        ws = wb[sheet_name]
    else:
        ws = wb.create_sheet(title=sheet_name)

    current_col = start_col
    for t_idx, data in enumerate(data_list, start=1):
        current_row = start_row

        # 写入当前t的所有数据
        for item_idx, item in enumerate(data, start=1):
            if is_velocity:
                # 速度数据：每个点一个值
                ws.cell(row=current_row, column=current_col, value=float(item))
                # 第一列添加标签
                if ws.cell(row=current_row, column=1).value is None:
                    ws.cell(row=current_row, column=1, value=f"点{item_idx}_速度")
                current_row += 1  # 每个速度占一行
            else:
                # 坐标数据：每个点包含x,y
                x, y = item
                ws.cell(row=current_row, column=current_col, value=float(x))
                ws.cell(row=current_row + 1, column=current_col, value=float(y))
                # 第一列添加标签
                if ws.cell(row=current_row, column=1).value is None:
                    ws.cell(row=current_row, column=1, value=f"点{item_idx}_x")
                if ws.cell(row=current_row + 1, column=1).value is None:
                    ws.cell(row=current_row + 1, column=1, value=f"点{item_idx}_y")
                current_row += 2  # x,y各占一行

        # 第一行添加t标签
        if ws.cell(row=1, column=current_col).value is None:
            ws.cell(row=1, column=current_col, value=f"t={t_idx}")

        current_col += 1
    return wb


def write_to_preset_table(all_coordinates, all_velocities, preset_file,
                          coords_sheet="位置", vel_sheet="速度",
                          start_row=2, start_col=2):
    """
    将坐标和速度分别写入预设表格的不同工作表

    参数:
    all_coordinates -- 所有循环的坐标列表
    all_velocities -- 所有循环的速度列表
    preset_file -- 预设表格路径
    coords_sheet -- 坐标数据工作表名称
    vel_sheet -- 速度数据工作表名称
    """
    try:
        # 加载预设表格
        wb = load_workbook(preset_file)

        # 写入坐标数据
        wb = write_data_to_worksheet(
            all_coordinates, wb, coords_sheet,
            start_row, start_col, is_velocity=False
        )

        # 写入速度数据
        wb = write_data_to_worksheet(
            all_velocities, wb, vel_sheet,
            start_row, start_col, is_velocity=True
        )

        # 保存修改
        wb.save(preset_file)
        print(f"数据已成功写入预设表格: {preset_file}")
        print(f"坐标数据存储在工作表: {coords_sheet}")
        print(f"速度数据存储在工作表: {vel_sheet}")

    except Exception as e:
        raise ValueError(f"处理表格时出错: {str(e)}")


def main():
    # 初始化螺线实例
    spiral = SpiralEuclideanPoints(a=0, b=0.55, start_theta=16 * 2 * np.pi)
    num_points = 224
    first_velocity = 1.0
    t_range = range(0, 301)  # t从1到300

    # 预设表格路径
    preset_excel_path = "result1.xlsx"

    # 生成所有数据
    all_coordinates = []
    all_velocities = []
    for t in t_range:
        try:
            points, _, velocities = spiral.generate_points_with_velocities(
                num_points, first_velocity, t
            )
            all_coordinates.append(points)
            all_velocities.append(velocities)

            if t % 50 == 0:
                print(f"已生成 t={t}/300 的数据")
        except Exception as e:
            print(f"生成t={t}数据失败: {str(e)}")
            continue

    # 写入预设表格
    if all_coordinates and all_velocities:
        write_to_preset_table(
            all_coordinates,
            all_velocities,
            preset_excel_path,
            coords_sheet="位置",  # 可自定义工作表名称
            vel_sheet="速度"  # 可自定义工作表名称
        )
    else:
        print("没有可写入的数据")


if __name__ == "__main__":
    # 确保SpiralEuclideanPoints类已在环境中定义
    main()
