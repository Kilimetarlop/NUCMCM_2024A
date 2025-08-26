import numpy as np
import matplotlib.pyplot as plt
from openpyxl import load_workbook
from scipy import integrate
import matplotlib
import pandas as pd  # 用于保存Excel
from matplotlib.animation import FuncAnimation, FFMpegWriter
from tqdm import tqdm  # 1. 导入进度条库tqdm

# 后端设置（兼顾动画和图片保存）
matplotlib.use('TkAgg')
# 设置中文字体
plt.rcParams["font.family"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

class SpiralEuclideanPoints:
    def __init__(self, a=0, b=0.5, start_theta=15 * np.pi,R=4.5):
        """初始化阿基米德螺线参数"""
        self.a = a
        self.b = b / (2 * np.pi)  # 转换为每弧度的增长
        self.start_theta = start_theta  # 起始角度
        self.R=R
        # 存储速度和角度相关信息
        self.velocities = []  # 各点的速度大小
        self.velocity_directions = []  # 各点的速度方向（角度）
        self.line_directions = []  # 各点连线的方向（角度）
        self.angle_velocity_line_fore = []  # 前点速度与连线夹角
        self.angle_velocity_line_after = []  # 后点速度与连线夹角

        # 路径相关属性
        self.circle_radius = None  # 圆半径R
        self.H = None  # 交点H
        self.L = None  # 交点L
        self.H_theta=None
        self.L_theta=None
        self.path_segments = []  # 完整路径分段：螺线到H、S曲线(H->L)、L到螺线
        self.current_segment = 0  # 当前路径段索引
        self.current_segment_pos = 0.0  # 在当前段中的位置（0到1）

        # S曲线相关
        self.s_curve = []  # S形曲线上的点
        self.s_curve_length = 0.0  # S曲线总长度（直线距离累加）
        self.s_curve_cum_lengths = []  # S曲线上各点的累积长度

        # 螺线相关
        self.spiral_to_H = []  # 从当前位置到H点的螺线段
        self.spiral_from_L = []  # 从L点向外的螺线段

    def _radius(self, theta):
        """根据角度计算半径 r = a + bθ（阿基米德螺线公式）"""
        return self.a + self.b * theta

    def get_position(self, theta):
        """根据角度计算笛卡尔坐标"""
        r = self._radius(theta)
        x = r * np.cos(theta)
        # 处理负角度的y坐标计算
        y = r * np.sin(theta) if theta > 0 else -r * np.sin(theta)
        return x, y

    def euclidean_distance(self, point1, point2):
        """计算两点之间的欧氏距离（直线距离）"""
        x1, y1 = point1
        x2, y2 = point2
        return np.sqrt((x2 - x1) **2 + (y2 - y1)** 2)

    def _arc_length_element(self, theta):
        """螺线弧长元素 ds = sqrt(r² + (dr/dθ)²) dθ（曲线距离元素）"""
        r = self._radius(theta)
        dr_dtheta = self.b  # 阿基米德螺线的导数
        return np.sqrt(r **2 + dr_dtheta** 2)

    def calculate_arc_length(self, theta_start, theta_end):
        """计算从theta_start到theta_end沿螺线的曲线距离（弧长，积分结果）"""
        if theta_end > theta_start:
            theta_start, theta_end = theta_end, theta_start
            sign = -1
        else:
            sign = 1

        # 积分计算曲线距离
        length, _ = integrate.quad(self._arc_length_element, theta_start, theta_end)
        return sign * length

    # 新增S曲线定位辅助方法（放在类中其他方法之后）
    def _get_s_curve_point_by_cumulative(self, distance_from_h):
        """
        根据从H点出发的累积距离，在S曲线上定位点（仅适用于H到L方向）
        :param distance_from_h: 从H点开始沿S曲线移动的距离
        :return: 对应点的(x, y)坐标
        """
        if distance_from_h < 0:
            return self.H  # 距离为负时返回H点
        if distance_from_h >= self.s_curve_length:
            return self.L  # 超过总长度时返回L点

        # 遍历S曲线累积长度找到对应区间
        for i in range(1, len(self.s_curve_cum_lengths)):
            prev_len = self.s_curve_cum_lengths[i - 1]
            curr_len = self.s_curve_cum_lengths[i]
            if prev_len <= distance_from_h <= curr_len:
                # 线性插值计算精确坐标
                ratio = (distance_from_h - prev_len) / (curr_len - prev_len)
                x = self.s_curve[i - 1][0] + ratio * (self.s_curve[i][0] - self.s_curve[i - 1][0])
                y = self.s_curve[i - 1][1] + ratio * (self.s_curve[i][1] - self.s_curve[i - 1][1])
                return (x, y)

        # 兜底返回（应对浮点误差）
        return self.L

    def find_theta_from_arc_distance(self, ref_theta, distance):
        """找到从参考角度ref_theta沿螺线移动指定曲线距离后的角度，优化搜索逻辑"""

        def arc_length_diff(theta):
            return self.calculate_arc_length(ref_theta, theta) - distance

        # 线性搜索步长（基于螺距的合理值）
        PITCH = 2 * np.pi * self.b  # 螺距
        STEP = PITCH if PITCH > 1e-6 else 0.1  # 避免螺距为0时的无效步长
        MAX_ITER = 10000  # 最大搜索迭代次数
        iter_count = 0

        if distance > 0:  # 向外移动（theta增大）
            left = ref_theta
            right = ref_theta + STEP
            while arc_length_diff(right) < 0:
                right += STEP
                iter_count += 1
                if iter_count >= MAX_ITER:
                    raise ValueError(f"超过最大迭代次数，无法找到距离{distance}对应的角度")
        else:  # 向内移动（theta减小）
            left = ref_theta - STEP
            right = ref_theta
            while arc_length_diff(left) > 0:
                left -= STEP
                iter_count += 1
                if iter_count >= MAX_ITER:
                    raise ValueError(f"超过最大迭代次数，无法找到距离{distance}对应的角度")

        # 二分法精确求解
        for _ in range(200):
            mid = (left + right) / 2
            diff = arc_length_diff(mid)
            if abs(diff) < 1e-8:
                return mid
            elif diff < 0:
                left = mid
            else:
                right = mid
        return (left + right) / 2

    def solve_theta_from_radius(self, R, s_curve_points=50, r1=2.25):
        """
        根据半径R求解对应的theta值，找到两个交点H、L
        并初始化完整路径：螺线到H -> S曲线(H->L) -> L到螺线
        """
        self.circle_radius = R

        if self.b == 0:
            if abs(self.a - R) < 1e-6:  # 当b=0且a=R时，所有角度都是解
                # 取两个对称点作为H和L
                theta_h = np.pi / 4  # 任意角度
                theta_l = theta_h + np.pi  # 相差π的角度
                self.H = self.get_position(theta_h)
                self.L = self.get_position(theta_l)
            else:
                raise ValueError("当b=0时，只有a=R时有解")
        else:
            # 基本解：theta = (R - a) / b
            base_theta = (R - self.a) / self.b

            # 阿基米德螺线与圆的两个交点，相差π
            self.H_theta = base_theta
            self.L_theta = -base_theta

            self.H = self.get_position(self.H_theta)
            self.L = self.get_position(self.L_theta )

        # 生成S形曲线（H到L）并计算长度
        self._generate_s_curve(s_curve_points, r1)

        # 初始化路径段（修正为螺线到H -> S曲线 -> L到螺线）
        self._initialize_path_segments()

        return self.H, self.L,self.L_theta,self.H_theta

    def _generate_s_curve(self, num_points=50, r1=2.25):
        """生成S形曲线（从H到L）并计算各点的累积长度（直线距离累加）"""
        if self.H is None or self.L is None:
            raise ValueError("请先确定H和L点")

        # 计算H到L的向量和长度
        HL_vector = np.array(self.L) - np.array(self.H)
        HL_length = np.linalg.norm(HL_vector)  # H到L的直线距离
        unit_direction = HL_vector / HL_length  # H到L方向的单位向量

        # 计算r2，满足r1 + r2 = 0.5 * HL_length
        r2 = 0.5 * HL_length - r1
        if r2 <= 0:
            raise ValueError(f"r1={r1}过大，导致r2={r2}≤0，请确保r1 < {0.5 * HL_length}")

        # -------------------------- 关键修改：保存r1/r2的圆心 --------------------------
        self.C1 = np.array(self.H) + r1 * unit_direction  # r1段圆弧的圆心（O1）
        self.C2 = np.array(self.L) - r2 * unit_direction  # r2段圆弧的圆心（O2）
        # ------------------------------------------------------------------------------

        # 计算垂直于HL的单位向量
        perp_direction = np.array([-unit_direction[1], unit_direction[0]])

        # 生成曲线点集（r1段：H→切点；r2段：切点→L）
        points_per_circle = max(1, num_points // 2)
        theta1 = np.linspace(np.pi, 0, points_per_circle)
        circle1_points = self.C1 + r1 * (  # 使用self.C1而非局部变量
                np.cos(theta1)[:, np.newaxis] * unit_direction +
                np.sin(theta1)[:, np.newaxis] * perp_direction)

        theta2 = np.linspace(0, np.pi, num_points - points_per_circle)
        circle2_points = self.C2 + r2 * (  # 使用self.C2而非局部变量
                np.cos(theta2)[:, np.newaxis] * (-unit_direction) +
                np.sin(theta2)[:, np.newaxis] * -perp_direction)

        # 组合S曲线并计算累积长度（原有逻辑不变）
        self.s_curve = np.vstack([circle1_points[:-1], circle2_points])
        self.s_curve_cum_lengths = [0.0]
        for i in range(1, len(self.s_curve)):
            dist = self.euclidean_distance(self.s_curve[i - 1], self.s_curve[i])
            self.s_curve_cum_lengths.append(self.s_curve_cum_lengths[-1] + dist)
        self.s_curve_length = self.s_curve_cum_lengths[-1]


    def _get_point_on_spiral(self, current_theta, distance,current_point):
        """在螺线上根据直线距离获取下一个点"""
        next_theta = self.find_next_theta(current_theta, distance,current_point)
        return self.get_position(next_theta), next_theta

    def _get_point_on_s_curve(self, current_pos, distance):
        """在S曲线上根据直线距离获取下一个点"""
        # current_pos是0到1之间的位置比例
        current_dist = current_pos * self.s_curve_length
        target_dist = current_dist + distance

        # 如果目标距离超出S曲线长度，返回剩余距离和终点L
        if target_dist >= self.s_curve_length:
            remaining = target_dist - self.s_curve_length
            return self.L, 1.0, remaining

        # 找到目标距离对应的点
        for i in range(len(self.s_curve_cum_lengths)):
            if self.s_curve_cum_lengths[i] >= target_dist:
                if i == 0:
                    return self.s_curve[0], 0.0, 0.0

                # 线性插值找到精确点
                ratio = (target_dist - self.s_curve_cum_lengths[i - 1]) / \
                        (self.s_curve_cum_lengths[i] - self.s_curve_cum_lengths[i - 1])
                x = self.s_curve[i - 1][0] + ratio * (self.s_curve[i][0] - self.s_curve[i - 1][0])
                y = self.s_curve[i - 1][1] + ratio * (self.s_curve[i][1] - self.s_curve[i - 1][1])
                new_pos = target_dist / self.s_curve_length
                return (x, y), new_pos, 0.0

        return self.L, 1.0, 0.0

    def find_next_theta(self, current_theta, target_distance, current_point):
        """寻找螺线上与当前点满足欧氏距离（直线距离）的角度"""
        pitch = 2 * np.pi * self.b  # 螺距

        # 计算当前点到原点的距离
        current_r = np.linalg.norm(current_point)

        def distance_diff(theta):
            # 根据当前点到原点的距离选择参考点
            if current_r < self.R:
                # 当前点到原点距离小于self.R时，使用current_point作为参考点
                reference_point = current_point
            else:
                # 否则使用current_theta对应的螺线上的点作为参考点
                reference_point = self.get_position(current_theta)

            # 计算参考点与待求角度对应点的欧氏距离差
            return self.euclidean_distance(reference_point, self.get_position(theta)) - target_distance

        max_theta = current_theta + 2 * np.pi
        left = current_theta
        right = current_theta + 0.1

        # 扩展搜索范围直到找到合适的区间
        while distance_diff(right) < 0:
            right = min(right + np.pi / 2, max_theta)
            if right >= max_theta:
                raise ValueError(f"在极径差≤螺距（{pitch:.2f}）的范围内，无法找到欧氏距离为{target_distance}的点")

        # 二分法精确求解
        for _ in range(50):
            mid = (left + right) / 2
            diff = distance_diff(mid)

            if abs(diff) < 1e-9:
                return mid
            elif diff < 0:
                left = mid
            else:
                right = mid

        return (left + right) / 2

    def _initialize_path_segments(self):
        """修正路径段：0-螺线到H、1-S曲线(H->L)、2-L外螺线"""
        self.path_segments = []
        self.current_segment = 0
        self.current_segment_pos = 0.0  # S曲线中用索引，不再用比例

        # 修正路径段定义（按“螺线→H→S曲线→L→螺线”顺序）
        self.path_segments = [
            {'type': 'spiral_to_H', 'start': None, 'end': self.H, 'end_theta': self.H_theta},  # 0: 螺线到H
            {'type': 's_curve', 'start': self.H, 'end': self.L, 'points': self.s_curve},  # 1: S曲线(H→L)
            {'type': 'spiral_from_L', 'start': self.L, 'end': None, 'start_theta': self.L_theta}  # 2: L外螺线
        ]

    def _get_point_on_spiral_by_arc(self, current_theta, arc_distance):
        """根据弧长（曲线距离）在螺线上获取下一个点"""
        next_theta = self.find_theta_from_arc_distance(current_theta, arc_distance)
        return self.get_position(next_theta), next_theta

    def find_next_point(self, current_point, current_theta, target_distance):
        """
        修正后逻辑：按状态0/1/2处理，目标距离为欧氏距离
        状态0：螺线到H → 增加角度找欧氏距离匹配点
        状态1：S曲线 → 序号二分查找；不足则转H外螺线
        状态2：L外螺线 → 先判与L点的曲/欧距离，再决定是否转S曲线
        """
        remaining_distance = target_distance
        while remaining_distance > 1e-6:
            if self.current_segment >= len(self.path_segments):
                raise ValueError("已到达路径终点，无法继续寻找下一个点")

            current_path = self.path_segments[self.current_segment]
            ###########################################################################
            # 状态0：螺线到H点（沿螺线增加角度，按欧氏距离找下一点）
            ###########################################################################
            if current_path['type'] == 'spiral_to_H':
                next_point, next_theta = self._get_point_on_spiral(current_theta, remaining_distance,current_point)
                return next_point, next_theta, False
            ###########################################################################
            # 状态1：S曲线（H→L）→ 序号二分查找
            ###########################################################################
            elif current_path['type'] == 's_curve':
                # 找到当前点在S曲线中的索引
                x, y = current_point
                if x ** 2 + y ** 2 <= (self.R) ** 2:
                    current_idx = self._get_s_curve_current_idx(current_point)
                else:
                    current_idx = self._get_s_curve_current_idx(self.L)
                # 计算当前点到H点（S曲线起点）的欧氏距离
                dist_to_H = self.euclidean_distance(current_point, self.H)
                # 1. 若当前点到H的距离 > 剩余距离：在S曲线内二分找对应点
                if dist_to_H <= remaining_distance :
                    # print('不足到达H点：先到H，剩余距离转H外螺线')
                    # 2. 不足到达H点：先到H
                    self.current_segment = 0  # 切换到H外螺线段
                    current_theta = self.H_theta
                    # print('dist_to_H',dist_to_H)
                    continue

                else:
                    match_idx, actual_dist = self._find_s_curve_idx_by_distance(current_idx, remaining_distance,
                                                                                current_point)
                    next_point = tuple(self.s_curve[match_idx])
                    self.current_segment_pos = match_idx  # 更新S曲线索引
                    return next_point, None, False  # S曲线无theta


            ###########################################################################
            # 状态2：L外螺线 → 先判L点距离，再决定路径
            ###########################################################################
            elif current_path['type'] == 'spiral_from_L':
                # 计算当前点到L点的曲线距离（弧长）和欧氏距离
                arc_to_L = abs(self.calculate_arc_length(current_theta, current_path['start_theta']))
                euclid_to_L = self.euclidean_distance(current_point, current_path['start'])

                # 1. 两者均小于剩余距离：转S曲线查找
                if (arc_to_L < remaining_distance + 1e-6 and
                        euclid_to_L < remaining_distance + 1e-6):
                    self.current_segment = 1  # 切换到S曲线段
                    self.current_segment_pos = len(self.s_curve) - 1  # S曲线终点（L点）索引
                    continue

                # 2. 否则：在L外螺线增加角度找欧氏距离匹配点
                next_point, next_theta = self._get_point_on_spiral(current_theta, remaining_distance,current_point)
                return next_point, next_theta, False

        # 剩余距离极小，返回当前点
        return current_point, current_theta, False

    def _find_s_curve_idx_by_distance(self, current_idx, target_dist, current_point):
        """
        S曲线序号二分查找：在[1, current_idx]范围内找与current_idx点欧氏距离=target_dist的索引
        :param current_idx: S曲线中当前点的索引
        :param target_dist: 目标欧氏距离
        :return: 匹配点的索引、实际距离
        """
        # 边界处理：确保搜索范围有效
        left = 0
        right = current_idx
        best_idx = current_idx  # 默认为当前点

        # 二分查找核心逻辑（从当前点向起点方向搜索）
        while left <= right:
            mid = (left + right) // 2
            # 计算当前索引点与mid点的欧氏距离
            dist = self.euclidean_distance(current_point, self.s_curve[mid])

            if abs(dist - target_dist) < 1e-6:
                return mid, dist  # 精确匹配
            elif dist < target_dist:
                # 距离不足，需要向更远处（索引更小的方向）搜索
                right = mid - 1
            else:
                # 距离超出，记录当前较优点并向近处搜索
                best_idx = mid
                left = mid + 1

        # 若未找到精确匹配，返回最接近的点
        return best_idx, self.euclidean_distance(current_point, self.s_curve[best_idx])

    def _get_s_curve_current_idx(self, current_point):
        """
        倒序搜索：从S曲线终点L向起点H遍历，找到与当前点最接近的索引
        :param current_point: 当前待匹配的点 (x, y)
        :return: S曲线上最接近点的索引（误差超阈值则返回0）
        """
        min_dist = float('inf')
        current_idx = 0  # 默认起点索引

        # 倒序遍历：从最后一个点（L附近）到第一个点（H点）
        for i in range(len(self.s_curve) - 1, -1, -1):
            pt = self.s_curve[i]
            dist = self.euclidean_distance(current_point, pt)

            # 找到更近的点时更新
            if dist < min_dist:
                min_dist = dist
                current_idx = i

                # 提前退出：若找到距离为0的精确匹配，无需继续搜索
                if min_dist < 1e-9:
                    break

        # 误差判断：超过阈值认为不在S曲线上，返回起点索引
        return current_idx if min_dist < 0.01 else 0

    def get_tangent_direction(self, theta_or_point, is_on_circle=False):
        """计算切线方向角，区分圆上和螺线上的点
        关键优化：S曲线上的点按总长度比例区分r1段（前2/3）和r2段（后1/3），使用对应圆心（C1/C2）计算切线
        """
        if is_on_circle:
            # -------------------------- S曲线上点的切线计算（核心修改） --------------------------
            point = np.array(theta_or_point)  # 当前点坐标（S曲线上的点）
            split_ratio = 2 / 3  # 划分比例：前2/3为r1段，后1/3为r2段
            split_length = split_ratio * self.s_curve_length  # 分段长度阈值

            # 1. 找到当前点在S曲线上的累积距离（从H点出发）
            min_dist_to_pt = float('inf')
            curr_cum_length = 0.0
            for i, curve_pt in enumerate(self.s_curve):
                dist = self.euclidean_distance(point, curve_pt)
                if dist < min_dist_to_pt:
                    min_dist_to_pt = dist
                    curr_cum_length = self.s_curve_cum_lengths[i]
                if min_dist_to_pt < 1e-6:  # 浮点误差容忍，找到精确匹配点
                    break
            if min_dist_to_pt > 0.01:  # 校验：确保点在S曲线上
                raise ValueError(f"点{point.round(2)}不在S曲线上，无法计算切线")

            # 2. 区分r1段（C1圆心）和r2段（C2圆心）
            if curr_cum_length <= split_length:
                center = self.C1  # r1段：使用C1圆心
            else:
                center = self.C2  # r2段：使用C2圆心

            # 3. 计算“圆心→当前点”的半径向量（核心：避免用原点）
            radius_vec = point - center  # 圆心指向点的向量
            unit_radius = radius_vec / np.linalg.norm(radius_vec)  # 单位半径向量

            # 4. 确定切线方向：垂直于半径向量，且符合S曲线走向（H→L）
            # 候选切线方向：垂直于半径向量的两个方向
            tangent1 = np.array([-unit_radius[1], unit_radius[0]])  # 顺时针转90°
            tangent2 = np.array([unit_radius[1], -unit_radius[0]])  # 逆时针转90°

            # 5. 匹配S曲线走向（用当前点与下一点的向量判断方向）
            curr_idx = np.argmin([self.euclidean_distance(point, pt) for pt in self.s_curve])
            if curr_idx < len(self.s_curve) - 1:
                trend_vec = self.s_curve[curr_idx + 1] - point  # 下一点走向
            else:
                trend_vec = point - self.s_curve[curr_idx - 1]  # 最后一点（L）用前一点反方向
            unit_trend = trend_vec / np.linalg.norm(trend_vec)

            # 选择与走向一致的切线（点积最大的候选方向）
            if np.dot(tangent1, unit_trend) > np.dot(tangent2, unit_trend):
                unit_tangent = tangent1
            else:
                unit_tangent = tangent2

            # 转换为0~2π的角度
            tangent_angle = np.arctan2(unit_tangent[1], unit_tangent[0])
            return tangent_angle if tangent_angle >= 0 else tangent_angle + 2 * np.pi

        else:
            # -------------------------- 原有逻辑：螺线上点的切线计算（不变） --------------------------
            theta = theta_or_point
            r = self._radius(theta)
            dr_dtheta = self.b

            dx_dtheta = dr_dtheta * np.cos(theta) - r * np.sin(theta)
            # 保持与get_position一致的y轴逻辑（负角度处理）
            if theta > 0:
                dy_dtheta = dr_dtheta * np.sin(theta) + r * np.cos(theta)
            else:
                dy_dtheta = - (dr_dtheta * np.sin(theta) + r * np.cos(theta))

            # 转换为0~2π的角度
            tangent_angle = np.arctan2(dy_dtheta, dx_dtheta)
            return tangent_angle if tangent_angle >= 0 else tangent_angle + 2 * np.pi

    def get_line_direction(self, point1, point2):
        """计算两点连线的方向角"""
        x1, y1 = point1
        x2, y2 = point2
        return np.arctan2(y2 - y1, x2 - x1)

    def angle_difference(self, angle1, angle2):
        """计算两个角度之间的最小夹角"""
        diff = np.abs(angle1 - angle2)
        return np.min([diff, 2 * np.pi - diff])

    def calculate_angles(self, points, thetas=None):
        """计算所有需要的角度关系，区分圆上和螺线上的点，并根据距离修正角度"""
        self.velocity_directions = []
        self.line_directions = []
        # 标记每个点是否在S曲线上
        is_s_curve_point = [False] * len(points)
        if len(self.s_curve) > 0:
            for i, point in enumerate(points):
                for curve_point in self.s_curve:
                    if np.allclose(point, curve_point, atol=1e-6):
                        is_s_curve_point[i] = True
                        break

        # 计算速度方向
        for i in range(len(points)):
            point = points[i]
            if is_s_curve_point[i] or (self.H is not None and np.allclose(point, self.H, atol=1e-6)) or \
                    (self.L is not None and np.allclose(point, self.L, atol=1e-6)):
                # S曲线上点的切线方向（圆上点）
                vel_dir = self.get_tangent_direction(point, is_on_circle=True)


            else:
                # 螺线上点的切线方向
                # print(thetas[i],'thetas[i]')
                if thetas[i] is not None:
                    vel_dir = self.get_tangent_direction(thetas[i], is_on_circle=False)

                else:
                    vel_dir = 0  # 应该不会出现这种情况
            self.velocity_directions.append(vel_dir)
        # print('\n')
        # print("velocity_directions", self.velocity_directions)
        # 计算连线方向
        for i in range(len(points) - 1):
            line_dir = self.get_line_direction(points[i], points[i + 1])
            if line_dir < 0:
                line_dir=line_dir+np.pi
            self.line_directions.append(line_dir)
        # print("line_directions",self.line_directions)
        # 计算速度与连线的夹角
        self.angle_velocity_line_fore = []
        for i in range(len(self.velocity_directions) - 1):
            angle = self.angle_difference(self.velocity_directions[i], self.line_directions[i])

            self.angle_velocity_line_fore.append(angle)
        # print("angle_velocity_line_fore", self.angle_velocity_line_fore)
        self.angle_velocity_line_after = []
        for i in range(1, len(self.velocity_directions)):
            angle = self.angle_difference(self.velocity_directions[i], self.line_directions[i - 1])
            self.angle_velocity_line_after.append(angle)
        # print("angle_velocity_line_after", self.angle_velocity_line_after)
    def calculate_velocities(self, first_velocity):
        """计算各点的速度，考虑圆上和螺线上的不同切线"""
        self.velocities = [first_velocity]

        for i in range(1,len(self.angle_velocity_line_fore)+1):  #从第二块板子开始
            angle_before = self.angle_velocity_line_fore[i-1]  #index表示板子的序号
            angle = self.angle_velocity_line_after[i-1]
            #下列index表示点的序号，这需要区分好
            vi = np.abs(self.velocities[i - 1] * (np.cos(angle_before) / np.cos(angle)))
            self.velocities.append(vi)

    def generate_points_with_velocities(self, num_points, first_velocity, t, R, s_curve_points=50, r1=2.25):
        """生成指定数量的点，按区间逻辑定位第一个点"""
        if num_points < 3:
            raise ValueError("点的数量必须不少于3个")

        # 1. 初始化关键参数（H/L点、S曲线）
        self.solve_theta_from_radius(R, s_curve_points, r1)
        # 螺线从起始角度到H点的弧长（曲线距离，取绝对值）
        spiral_to_H_arc = abs(self.calculate_arc_length(self.start_theta, self.H_theta))

        # S曲线总长度（H到L的曲线距离）
        s_total = self.s_curve_length
        # 螺线到H + S曲线总长度（判断是否到L外的阈值）
        total_threshold = spiral_to_H_arc + s_total

        points = []
        thetas = []
        current_point = None
        current_theta = None

        # 2. 按区间逻辑定位第一个点
        if t <= spiral_to_H_arc:
            # 区间1：第一个点在【螺线到H】的螺线上
            self.current_segment = 0
            # 从start_theta向内移动t距离（distance为负）
            first_theta = self.find_theta_from_arc_distance(self.start_theta, -t)
            current_point = self.get_position(first_theta)
            thetas.append(first_theta)
            current_theta = first_theta
        elif spiral_to_H_arc < t <= total_threshold:
            # 区间2：第一个点在【S曲线】上（H到L方向）
            self.current_segment = 1
            # 计算从H点沿S曲线移动的距离
            s_move = t - spiral_to_H_arc
            # 沿S曲线定位点（自定义方法，基于累积长度）
            current_point = self._get_s_curve_point_by_cumulative(s_move)
            thetas.append(self.H_theta)  # S曲线上无螺线角度
            current_theta = self.H_theta
        else:
            # 区间3：第一个点在【L外的螺线】上
            self.current_segment = 2
            # 计算从L点向外移动的距离
            l_outer_move = -(t - total_threshold)
            # 从L点theta向外移动（distance为正）
            first_theta = self.find_theta_from_arc_distance(self.L_theta, l_outer_move)
            current_point = self.get_position(first_theta)
            thetas.append(first_theta)
            current_theta = first_theta

        points.append(current_point)

        # 3. 生成后续点（沿用修正方向后的路径逻辑）
        for i in range(1, num_points):
            target_distance = 2.86 if i == 1 else 1.65  # 保持原距离参数
            next_point, next_theta, _ = self.find_next_point(current_point, current_theta, target_distance)
            points.append(next_point)
            thetas.append(next_theta)
            current_point = next_point
            if next_theta is not None:
                current_theta = next_theta

        # 4. 计算角度和速度
        self.calculate_angles(points, thetas)
        self.calculate_velocities(first_velocity)

        return points, thetas, self.velocities




if __name__ == "__main__":
    ###########################################################################
    # 1. 核心参数配置（用户可根据需求修改）
    ###########################################################################
    # 螺线基础参数
    spiral_params = {
        "a": 0,
        "b": 1.5,
        "start_theta": 16 * 2 * np.pi,  # 起始角度
        "R":4.5
    }
    # 点生成参数
    num_points = 224 # 每个t对应的总点数
    first_velocity = 1.0   # 初始速度
    R = 4.5  # 圆半径
    s_curve_points = 1600 * 4  # S曲线采样点数量
    r1 = R*2/3  # S曲线参数（需满足r1 < 0.5*HL长度）
    # t区间遍历参数（关键：设置你需要的t范围和步长）
    t=1164.15
    t_start = -100+t  # t起始值
    t_end = +100+t    # t终止值
    t_step = 0.5      # t步长（步长越小，动画越流畅）
    t_list = np.arange(t_start, t_end + t_step, t_step)  # 生成t遍历列表
    # 动画参数
    animation_fps = 3  # 动画帧率
    animation_duration = len(t_list) / animation_fps  # 动画总时长（秒）
    animation_save_path = "spiral_animation.mp4"  # 动画保存路径
    # Excel保存路径
    excel_save_path = "spiral_velocity_data.xlsx"

    ###########################################################################
    # 2. 初始化Excel数据容器（用于保存所有t的速度数据）
    ###########################################################################
    # 定义Excel列：t值、点序号、X坐标、Y坐标、速度
    excel_data = []
    excel_columns = ["t值", "点序号", "X坐标", "Y坐标", "速度(m/s)"]

    ###########################################################################
    # 3. 初始化动画画布（1行2列子图：路径图 + 速度图）
    ###########################################################################
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 10))
    # 固定速度图y轴范围（0~2.2）
    ax2.set_ylim(0, 2.2)
    ax2.set_xlabel("点序号", fontsize=12)
    ax2.set_ylabel("速度 (m/s)", fontsize=12)
    ax2.set_title(f"各点速度分布（y轴限制：0~2.2）", fontsize=14)
    ax2.grid(True, alpha=0.5)

    # 初始化静态元素（仅绘制一次，不随t更新）
    # 3.1 绘制固定螺线（正负角度范围）
    plot_thetas_pos = np.linspace(0, 16 * 2 * np.pi, 2000)  # 正角度螺线
    plot_thetas_neg = np.linspace(-16 * 2 * np.pi, 0, 2000)  # 负角度螺线
    plot_xs_pos = [SpiralEuclideanPoints(**spiral_params).get_position(theta)[0] for theta in plot_thetas_pos]
    plot_ys_pos = [SpiralEuclideanPoints(**spiral_params).get_position(theta)[1] for theta in plot_thetas_pos]
    plot_xs_neg = [SpiralEuclideanPoints(**spiral_params).get_position(theta)[0] for theta in plot_thetas_neg]
    plot_ys_neg = [SpiralEuclideanPoints(**spiral_params).get_position(theta)[1] for theta in plot_thetas_neg]
    ax1.plot(plot_xs_pos, plot_ys_pos, 'b-', alpha=0.5, label='阿基米德螺线（正角度）')
    ax1.plot(plot_xs_neg, plot_ys_neg, 'r-', alpha=0.5, label='阿基米德螺线（负角度）')
    # 3.2 绘制固定圆
    circle = plt.Circle((0, 0), R, fill=False, color='k', linestyle='--', label=f'圆（半径{R}）')
    ax1.add_patch(circle)
    # 3.3 初始化H/L点（螺线与圆交点，参数固定则H/L固定）
    temp_spiral = SpiralEuclideanPoints(**spiral_params)
    temp_spiral.solve_theta_from_radius(R, s_curve_points, r1)
    # if temp_spiral.H and temp_spiral.L:
    #     ax1.plot(temp_spiral.H[0], temp_spiral.H[1], 'go', markersize=8, label='H点（固定）')
    #     ax1.plot(temp_spiral.L[0], temp_spiral.L[1], 'mo', markersize=8, label='L点（固定）')
    ax1.axis('equal')
    ax1.grid(True)
    ax1.legend()

    # 初始化动态元素容器（随t更新）
    dynamic_elements = {
        "path_points": None,    # 路径点（红色圆点）
        "path_lines": None,     # 路径连线（绿色线段）
        "head_point": None,     # 龙头（黄色圆点）
        "s_curve": None,        # S曲线（青色线段）
        "vel_line": None,       # 速度折线（橙色）
        "max_vel_mark": None,   # 最高速度标记（红色圆点）
        "max_vel_annot": None   # 最高速度标注（文本框）
    }

    ###########################################################################
    # 4. 进度条初始化（2. 关键：创建tqdm进度条，绑定t_list的长度）
    ###########################################################################
    # total：总任务数（即t_list的长度），desc：进度条描述文字
    pbar = tqdm(total=len(t_list), desc="生成动画帧 & 保存数据", unit="帧")

    ###########################################################################
    # 5. 动画更新函数（核心：每帧对应一个t值，更新动态元素 + 进度条）
    ###########################################################################
    def update_animation(current_t):
        # 清除上一帧的动态元素
        for elem in dynamic_elements.values():
            if elem is not None:
                # 区分Line2D对象和Annotation对象
                if isinstance(elem, list):
                    for e in elem:
                        e.remove()
                else:
                    try:
                        elem.remove()
                    except:
                        pass
        # 重置动态元素容器
        dynamic_elements.update({k: None for k in dynamic_elements.keys()})

        #######################################################################
        # 5.1 生成当前t对应的螺线数据（点、角度、速度）
        #######################################################################
        spiral = SpiralEuclideanPoints(**spiral_params)
        # 计算当前t对应的点和速度（注意：t是曲线距离，这里用t_start + current_t_offset）
        points, thetas, velocities = spiral.generate_points_with_velocities(
            num_points=num_points,
            first_velocity=first_velocity,
            t=current_t,
            R=R,
            s_curve_points=s_curve_points,
            r1=r1
        )

        #######################################################################
        # 5.2 更新路径图（子图1）
        #######################################################################
        # 提取坐标
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        # 绘制路径点（红色圆点）
        dynamic_elements["path_points"] = ax1.scatter(xs, ys, c='red', s=20, label='路径点')
        # 绘制路径连线（绿色线段）
        lines = []
        for i in range(1, len(points)):
            line, = ax1.plot([xs[i-1], xs[i]], [ys[i-1], ys[i]], 'g-', alpha=0.7)
            lines.append(line)
        dynamic_elements["path_lines"] = lines
        # 绘制龙头（黄色圆点）
        dynamic_elements["head_point"] = ax1.scatter(xs[0], ys[0], c='red', s=80, label='龙头', zorder=5)
        # 绘制S曲线（青色线段）
        if len(spiral.s_curve) > 0:
            s_xs = spiral.s_curve[:, 0]
            s_ys = spiral.s_curve[:, 1]
            dynamic_elements["s_curve"], = ax1.plot(s_xs, s_ys, 'c-', alpha=0.7, label='S曲线(H->L)')
        # 更新路径图标题
        ax1.set_title(f'螺线路径（t={current_t:.1f}）', fontsize=14)

        #######################################################################
        # 5.3 更新速度图（子图2）
        #######################################################################
        point_indices = list(range(1, len(points)+1)) # 点序号（1~num_points）
        # 绘制速度折线
        dynamic_elements["vel_line"], = ax2.plot(
            point_indices, velocities, 'orange', linewidth=2, marker='o', markersize=5, label='当前t速度'
        )
        # 计算并标注最高速度
        max_vel = max(velocities)
        max_vel_idx = velocities.index(max_vel) + 1  # 点序号（+1是因为序号从1开始）
        # 最高速度标记（红色圆点）
        dynamic_elements["max_vel_mark"] = ax2.scatter(max_vel_idx, max_vel, c='red', s=60, zorder=5)
        # 最高速度文本标注
        dynamic_elements["max_vel_annot"] = ax2.annotate(
            f'最高速度: {max_vel:.7f}\n点序号: {max_vel_idx}',
            xy=(max_vel_idx, max_vel),
            xytext=(max_vel_idx + 0.5, max_vel + 0.1),
            fontsize=9,
            bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7),
            arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0.2')
        )
        # 重置速度图图例（避免重复）
        ax2.legend(['当前t速度', '最高速度'], loc='upper right')

        #######################################################################
        # 5.4 保存当前t的数据到Excel（追加）
        #######################################################################
        for i in range(len(points)-1):
            excel_data.append([
                current_t,          # t值
                i + 1,              # 点序号（1开始）
                round(points[i][0], 4),  # X坐标（保留4位小数）
                round(points[i][1], 4),  # Y坐标（保留4位小数）
                round(velocities[i], 7)  # 速度（保留7位小数）
            ])

        #######################################################################
        # 3. 关键：每处理完一帧，更新进度条（+1）
        #######################################################################
        pbar.update(1)

        return [v for v in dynamic_elements.values() if v is not None]

    ###########################################################################
    # 6. 生成动画并保存
    ###########################################################################
    # 创建动画（frames为t遍历列表，interval为帧间隔）
    anim = FuncAnimation(
        fig,
        update_animation,
        frames=t_list,
        interval=1000 / animation_fps,  # 帧间隔（毫秒）
        blit=False,  # 多子图建议关闭blit，避免显示异常
        repeat=False  # 不重复播放
    )
    # 保存动画（需安装ffmpeg）
    writer = matplotlib.animation.FFMpegWriter(
        fps=animation_fps,
        metadata=dict(artist='Spiral Animation'),
        bitrate=1800  # 视频比特率（越高越清晰）
    )
    anim.save(animation_save_path, writer=writer)
    print(f"\n动画已保存至：{animation_save_path}")  # \n避免与进度条重叠

    ###########################################################################
    # 7. 保存Excel数据 + 关闭进度条
    ###########################################################################
    # 转换为DataFrame并保存
    df = pd.DataFrame(excel_data, columns=excel_columns)
    df.to_excel(excel_save_path, index=False, engine='openpyxl')
    print(f"速度数据已保存至：{excel_save_path}")

    # 4. 关键：所有任务完成后，关闭进度条（释放资源）
    pbar.close()
