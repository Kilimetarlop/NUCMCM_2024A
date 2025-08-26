import numpy as np
import matplotlib.pyplot as plt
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
        # 定义距离阈值和修正系数（可根据实际需求调整）
        self.DISTANCE_THRESHOLD = 0.1  # 距离阈值，小于此值时进行修正
        self.ANGLE_COEFFICIENT = 1.2 # 角度修正系数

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
                if thetas[i] is not None:
                    vel_dir = self.get_tangent_direction(thetas[i], is_on_circle=False)

                else:
                    vel_dir = 0  # 应该不会出现这种情况
            self.velocity_directions.append(vel_dir)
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
            thetas.append(None)  # S曲线上无螺线角度
            current_theta = None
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


# 示例用法（修改后，仅保留新增/修改代码）
if __name__ == "__main__":
    # -------------------------- 1.参数配置 --------------------------
    MAX_ALLOWED_VEL = 2.0  # 速度阈值：所有点速度必须小于此值
    # t遍历范围（覆盖用户关心的t区间，步长可调整）
    start_t_base = 1164.15  # 基础起始t值（用户原参数）
    t_range = np.arange(start_t_base+15, start_t_base + 30, 1)  # t从1144.15到1194.15，步长2.5
    # 螺线与点生成基础参数（复用用户原参数）
    spiral_params = {
        "a": 0,
        "b": 1.5,
        "start_theta": 16 * 2 * np.pi,
        "num_points": 5,
        "R": 4.5,
        "s_curve_points": 1600 * 4,
        "r1": 3
    }
    # 二分法参数
    LOW_VEL = 1.1  # 最小初始速度
    HIGH_VEL = 1.8  # 初始最大搜索速度
    BINARY_ITER = 50  # 二分法迭代次数

    # -------------------------- 2. 新增：有效性校验函数（判断当前first_velocity是否合法） --------------------------
    def is_valid_first_velocity(candidate_vel, t_list, spiral_cfg):
        """
        校验候选初始速度是否合法：所有t对应的所有点速度均小于阈值
        :param candidate_vel: 待校验的初始速度（first_velocity）
        :param t_list: 需遍历的t值列表
        :param spiral_cfg: 螺线配置参数（a, b, start_theta等）
        :return: 合法返回True，否则False
        """
        for t in t_list:
            # 每次校验新建螺线实例（避免历史数据干扰）
            spiral = SpiralEuclideanPoints(
                a=spiral_cfg["a"],
                b=spiral_cfg["b"],
                start_theta=spiral_cfg["start_theta"]
            )
            try:
                # 生成当前t对应的点和速度
                _, _, velocities = spiral.generate_points_with_velocities(
                    num_points=spiral_cfg["num_points"],
                    first_velocity=candidate_vel,
                    t=t,
                    R=spiral_cfg["R"],
                    s_curve_points=spiral_cfg["s_curve_points"],
                    r1=spiral_cfg["r1"]
                )
                # 检查当前t的所有点速度是否超阈值
                if any(vel >= MAX_ALLOWED_VEL + 1e-8 for vel in velocities):  # 1e-8避免浮点误差
                    return False
            except ValueError:
                # 若生成点失败（如超出迭代次数），视为当前速度不合法
                return False
        # 所有t均满足速度要求，合法
        return True

    # -------------------------- 3. 二分法外层循环（查找最大合法first_velocity） --------------------------
    max_valid_vel = LOW_VEL  # 初始化最大合法速度
    for _ in range(BINARY_ITER):
        mid_vel = (LOW_VEL + HIGH_VEL) / 2  # 二分中间值
        if is_valid_first_velocity(mid_vel, t_range, spiral_params):
            # 中间值合法：更新最大合法速度，继续搜索更大值
            max_valid_vel = mid_vel
            LOW_VEL = mid_vel
        else:
            # 中间值不合法：搜索更小值
            HIGH_VEL = mid_vel

    # -------------------------- 4. 新增：结果输出与验证（修改部分） --------------------------
    print("=" * 80)
    print(f"二分法搜索完成！")
    print(f"速度阈值：{MAX_ALLOWED_VEL} m/s")
    print(f"遍历t范围：{t_range.min():.2f} ~ {t_range.max():.2f}（共{len(t_range)}个点）")
    print(f"最大合法初始速度（first_velocity）：{max_valid_vel:.8f} m/s")
    print("=" * 80)

    # 新增：寻找所有t中速度最大的时刻
    max_speed = -1
    max_speed_t = t_range[0]
    all_velocities = []

    for t in t_range:
        temp_spiral = SpiralEuclideanPoints(
            a=spiral_params["a"],
            b=spiral_params["b"],
            start_theta=spiral_params["start_theta"]
        )
        _, _, velocities = temp_spiral.generate_points_with_velocities(
            num_points=spiral_params["num_points"],
            first_velocity=max_valid_vel,
            t=t,
            R=spiral_params["R"],
            s_curve_points=spiral_params["s_curve_points"],
            r1=spiral_params["r1"]
        )
        current_max = max(velocities)
        all_velocities.append((t, velocities))
        if current_max > max_speed:
            max_speed = current_max
            max_speed_t = t

    # 验证最大速度时刻的速度分布
    print(f"\n速度最大时刻为 t={max_speed_t:.2f}，此时最大速度为 {max_speed:.8f} m/s")
    print("该时刻的速度分布：")
    # 找到对应t的速度数据
    for t, velocities in all_velocities:
        if t == max_speed_t:
            final_spiral = SpiralEuclideanPoints(
                a=spiral_params["a"],
                b=spiral_params["b"],
                start_theta=spiral_params["start_theta"]
            )
            points, _, _ = final_spiral.generate_points_with_velocities(
                num_points=spiral_params["num_points"],
                first_velocity=max_valid_vel,
                t=t,
                R=spiral_params["R"],
                s_curve_points=spiral_params["s_curve_points"],
                r1=spiral_params["r1"]
            )
            for i in range(len(points) - 1):
                x, y = points[i]
                vel = velocities[i]
                print(f"点{i + 1}：坐标({x:.2f}, {y:.2f})，速度：{vel:.8f} m/s（<{MAX_ALLOWED_VEL}：{vel < MAX_ALLOWED_VEL}）")
            break

    # -------------------------- 5. 用于可视化最后一次结果--------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 10))

    # 子图1：路径图（复用原逻辑，基于最后一次t的结果）
    # 绘制螺线
    plot_thetas = np.linspace(0, 16 * 2 * np.pi, 2000)
    plot_thetas2 = np.linspace(-16 * 2 * np.pi, 0, 2000)
    plot_xs = [final_spiral.get_position(theta)[0] for theta in plot_thetas]
    plot_ys = [final_spiral.get_position(theta)[1] for theta in plot_thetas]
    plot_xs2 = [final_spiral.get_position(theta)[0] for theta in plot_thetas2]
    plot_ys2 = [final_spiral.get_position(theta)[1] for theta in plot_thetas2]
    ax1.plot(plot_xs, plot_ys, 'b-', alpha=0.5, label='阿基米德螺线')
    ax1.plot(plot_xs2, plot_ys2, 'r-', alpha=0.5)

    # 绘制圆、H/L点、S曲线
    circle = plt.Circle((0, 0), spiral_params["R"], fill=False, color='k', linestyle='--', label=f'半径为{spiral_params["R"]}的圆')
    ax1.add_patch(circle)
    if final_spiral.H and final_spiral.L:
        ax1.plot(final_spiral.H[0], final_spiral.H[1], 'go', markersize=8, label='H点')
        ax1.plot(final_spiral.L[0], final_spiral.L[1], 'mo', markersize=8, label='L点')
    if len(final_spiral.s_curve) > 0:
        ax1.plot(final_spiral.s_curve[:, 0], final_spiral.s_curve[:, 1], 'c-', alpha=0.7, label='S形曲线(H->L)')

    # 绘制生成的点和连线
    points0_x, points0_y = points[0]
    ax1.plot(points0_x, points0_y, 'yo', markersize=8, label='龙头')
    for i in range(len(points)):
        x, y = points[i]
        ax1.plot(x, y, 'ro', markersize=4)
    for i in range(1, len(points)):
        x1, y1 = points[i - 1]
        x2, y2 = points[i]
        ax1.plot([x1, x2], [y1, y2], 'g-', alpha=0.7)

    ax1.axis('equal')
    ax1.grid(True)
    ax1.legend()
    ax1.set_title(f'最大合法初始速度：{max_valid_vel:.8f} m/s（t={t_range[-1]:.2f}）')

    # 子图2：速度分布图（复用原逻辑）
    point_indices = list(range(1, len(points)+1))
    point_velocities = velocities
    ax2.plot(point_indices, point_velocities, 'orange', linewidth=2, marker='o', markersize=3, label='各点速度')

    max_vel = max(point_velocities)
    max_vel_idx = point_velocities.index(max_vel) + 1
    ax2.plot(max_vel_idx, max_vel, 'ro', markersize=6, label=f'最高速度')
    ax2.annotate(
        f'最高速度: {max_vel:.8f} m/s\n点序号: {max_vel_idx}',
        xy=(max_vel_idx, max_vel),
        xytext=(max_vel_idx + 0.5, max_vel + 0.05),
        fontsize=10,
        bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7),
        arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0.2')
    )

    ax2.grid(True, alpha=0.5)
    ax2.legend()
    ax2.set_xlabel('点序号', fontsize=12)
    ax2.set_ylabel('速度 (m/s)', fontsize=12)
    ax2.set_title(f'速度分布（阈值：{MAX_ALLOWED_VEL} m/s）', fontsize=14)

    plt.tight_layout()
    plt.show()