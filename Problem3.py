import numpy as np
import matplotlib.pyplot as plt
from scipy import integrate  # 用于计算螺线弧长
import numpy as np
import matplotlib.pyplot as plt # 设置中文字体，解决中文显示问题
plt.rcParams["font.family"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False # 解决负号显示问题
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
        self.b = b / (2 * np.pi)
        self.start_theta = start_theta

        # 存储速度和角度相关信息
        self.velocities = []  # 各点的速度大小
        self.velocity_directions = []  # 各点的速度方向（角度）
        self.line_directions = []  # 各点连线的方向（角度）
        self.angle_velocity_line = []  # 速度方向与连线的夹角
        self.angle_between_lines = []  # 相邻连线之间的夹角

        # 存储矩形角点
        self.rectangle_corners = None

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


        max_theta = current_theta + np.pi  # 角度上限（确保极径差不超螺距）
        left = current_theta
        right = current_theta + 0.1  # 初始搜索右边界

        # 扩展右边界，但不超过max_theta（避免极径差超限）
        while distance_diff(right) <= 0:
            # 每次扩展1/4圈（π/2），平衡速度与精度
            right = min(right + np.pi / 2, max_theta)
            if right >= max_theta:
                # 已达角度上限仍不满足距离，说明在约束范围内无解
                raise ValueError(f"在极径差≤螺距（{pitch:.2f}）的范围内，无法找到欧氏距离为{target_distance}的点")

        # 二分法在[left, max_theta]内精确求解（范围小，迭代快）
        for _ in range(50):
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

    def calculate_velocities(self, first_velocity):
        """
        根据递推关系计算各点的速度

        参数:
        first_velocity -- 第一个点的速度大小
        """
        # 初始化速度列表，第一个点的速度已知
        self.velocities = [first_velocity]

        # 计算第三个及以后点的速度（使用连线之间的夹角）
        for i in range(1, len(self.angle_velocity_line_fore)):
            # 这里是递推关系的位置
            angle_before = self.angle_velocity_line_fore[i]
            angle = self.angle_velocity_line_after[i]
            # 示例：请替换为实际递推公式
            vi = self.velocities[i - 1] * (np.cos(angle_before) / np.cos(angle))
            self.velocities.append(vi)

    def calculate_rectangle_corners(self, A, B, length=3.41, width=0.3):
        """
        计算以AB为长轴的矩形的四个角点，AB位于矩形中心

        参数:
        A -- 点A的坐标 (x, y)
        B -- 点B的坐标 (x, y)
        length -- 矩形的长度（默认使用AB的实际长度）
        width -- 矩形的宽度

        返回:
        四个角点的坐标列表 [P1, P2, P3, P4]
        """
        # 计算AB的方向向量
        ab_dx = B[0] - A[0]
        ab_dy = B[1] - A[1]

        # 计算AB的实际长度
        ab_actual_length = np.sqrt(ab_dx ** 2 + ab_dy ** 2)

        # 如果未指定长度，使用AB的实际长度
        if length is None:
            length = ab_actual_length

        # 标准化AB方向向量（单位向量）
        ab_unit_dx = ab_dx / ab_actual_length
        ab_unit_dy = ab_dy / ab_actual_length

        # 计算垂直于AB的单位向量
        perp_unit_dx = -ab_unit_dy  # 垂直方向1
        perp_unit_dy = ab_unit_dx

        # 计算从AB中点向两端延伸的半长（长度的一半）
        half_length = length / 2
        # 计算宽度的一半
        half_width = width / 2

        # 计算AB的中点
        midpoint = ((A[0] + B[0]) / 2, (A[1] + B[1]) / 2)

        # 计算矩形的四个角点
        # P1: 中点 + 半长方向 + 半宽垂直方向
        P1 = (
            midpoint[0] + ab_unit_dx * half_length + perp_unit_dx * half_width,
            midpoint[1] + ab_unit_dy * half_length + perp_unit_dy * half_width
        )

        # P2: 中点 + 半长方向 - 半宽垂直方向
        P2 = (
            midpoint[0] + ab_unit_dx * half_length - perp_unit_dx * half_width,
            midpoint[1] + ab_unit_dy * half_length - perp_unit_dy * half_width
        )

        # P3: 中点 - 半长方向 - 半宽垂直方向
        P3 = (
            midpoint[0] - ab_unit_dx * half_length - perp_unit_dx * half_width,
            midpoint[1] - ab_unit_dy * half_length - perp_unit_dy * half_width
        )

        # P4: 中点 - 半长方向 + 半宽垂直方向
        P4 = (
            midpoint[0] - ab_unit_dx * half_length + perp_unit_dx * half_width,
            midpoint[1] - ab_unit_dy * half_length + perp_unit_dy * half_width
        )

        self.rectangle_corners = [P1, P2, P3, P4]
        return self.rectangle_corners

    def generate_points_with_velocities(self, num_points, first_velocity, t):
        """生成指定数量的点并计算各点速度和矩形角点"""
        if num_points < 3:
            raise ValueError("点的数量必须不少于3个")

        points = []
        thetas = [self.start_theta]  # 第一个点的角度
        # 计算第一个点：距离参考点（start_theta）沿螺线曲线距离x的位置
        first_theta = self.find_theta_from_arc_distance(self.start_theta, -t)
        thetas.append(first_theta)
        x0, y0 = self.get_position(first_theta)
        points.append((x0, y0))

        # 计算第二个点（距离2.86m）
        theta2 = self.find_next_theta(first_theta, 2.86)
        thetas.append(theta2)
        x2, y2 = self.get_position(theta2)
        points.append((x2, y2))

        # 计算矩形的四个角点（A为第一个点，B为第二个点）
        A = points[0]
        B = points[1]
        self.calculate_rectangle_corners(A, B)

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

        return points, thetas, self.velocities, self.rectangle_corners

def point_to_segment_distance(point, seg_start, seg_end):
    """
    计算点到线段的最短距离
    参数:
        point: 目标点坐标 (x, y)
        seg_start: 线段起点坐标 (x, y)
        seg_end: 线段终点坐标 (x, y)
    返回:
        点到线段的最短距离
    """
    x, y = point
    x1, y1 = seg_start
    x2, y2 = seg_end

    # 向量计算
    dx = x2 - x1  # 线段x方向分量
    dy = y2 - y1  # 线段y方向分量
    px = x - x1   # 点到线段起点的x向量
    py = y - y1   # 点到线段起点的y向量

    # 计算点在直线上的投影比例（t=0→起点，t=1→终点）
    dot_product = px * dx + py * dy  # 向量点积
    if dot_product <= 0:
        # 投影在起点外侧，距离为点到起点的距离
        return np.hypot(px, py)

    # 线段长度的平方
    segment_len_sq = dx**2 + dy**2
    if dot_product >= segment_len_sq:
        # 投影在终点外侧，距离为点到终点的距离
        return np.hypot(x - x2, y - y2)

    # 投影在线段上，计算垂直距离
    t = dot_product / segment_len_sq  # 投影比例
    proj_x = x1 + t * dx  # 投影点x坐标
    proj_y = y1 + t * dy  # 投影点y坐标
    return np.hypot(x - proj_x, y - proj_y)


def process_corner_points(points, corn_points, n):
    """
    处理四个角点，找到每个角点最近的n个点，并计算角点到这些点连线的距离
    参数:
        points: 螺线上的点列表 [(x0,y0), (x1,y1), ...]
        corn_points: 四个角点列表 [A, B, C, D]
        n: 需要选取的最近点数量
    返回:
        结果字典，结构为：
        {
            "corner_index": 角点索引（0-3对应A-D）,
            "corner_coords": 角点坐标 (x,y),
            "nearest_points_indices": 最近n个点在points中的索引（按原顺序排序）,
            "segments": 连线的线段列表 [((x1,y1),(x2,y2)), ...],
            "distances_to_segments": 角点到各线段的距离列表 [d1, d2, ...]
        }
    """
    results = []
    if n < 2:
        raise ValueError("n必须大于等于2，否则无法形成线段")
    if len(points) < n:
        raise ValueError(f"points的数量({len(points)})小于n({n})，无法选取足够的点")

    for corner_idx, corner in enumerate(corn_points):
        # 1. 计算角点到points中所有点的距离
        distances = []
        for i, p in enumerate(points):
            if i in [0, 1]:
                continue
            dist = np.hypot(corner[0] - p[0], corner[1] - p[1])
            distances.append((i, dist))  # 存储(点索引, 距离)

        # 2. 按距离排序，取最近的n个点的索引
        distances_sorted = sorted(distances, key=lambda x: x[1])
        nearest_indices = [d[0] for d in distances_sorted[:n]]

        # 3. 按points中的原始顺序（索引从小到大）排序最近点，确保连线顺序正确
        nearest_indices_sorted = sorted(nearest_indices)

        # 4. 生成线段（相邻点连线）
        segments = []
        for i in range(len(nearest_indices_sorted) - 1):
            p1_idx = nearest_indices_sorted[i]
            p2_idx = nearest_indices_sorted[i + 1]
            segments.append((points[p1_idx], points[p2_idx]))

        # 5. 计算角点到每条线段的距离
        distances_to_segments = [
            point_to_segment_distance(corner, seg[0], seg[1])
            for seg in segments
        ]

        # 存储结果
        results.append({
            "corner_index": corner_idx,
            "corner_coords": corner,
            "nearest_points_indices": nearest_indices_sorted,
            "segments": segments,
            "distances_to_segments": distances_to_segments
        })

    return results


def find_max_valid_t(a=0, b=0.55, start_theta=16 * 2 * np.pi,
                     num_points=224, first_velocity=1.0, n=5,
                     d_threshold=0.0, t_initial=412.0,
                     search_range=1000.0, eps=1e-6, max_iter=100):
    """
    使用二分法找到最大的t值，使得所有角点到线段的距离都大于d_threshold

    参数:
    - a, b, start_theta: 螺旋线参数
    - num_points: 生成的点数量
    - first_velocity: 初始速度
    - n: 每个角点考虑的最近点数量
    - d_threshold: 距离阈值
    - t_initial: 初始t值作为参考
    - search_range: 搜索范围的一半
    - eps: 收敛精度
    - max_iter: 最大迭代次数

    返回:
    - 满足条件的最大t值
    """

    # 定义检查函数：判断给定t值是否满足所有距离约束
    def is_valid(t):
        try:
            # 生成螺旋线上的点
            spiral = SpiralEuclideanPoints(a=a, b=b, start_theta=start_theta)
            points, thetas, velocities, corn_points = spiral.generate_points_with_velocities(
                num_points, first_velocity, t)

            # 处理角点并计算距离
            corner_results = process_corner_points(points, corn_points, n)

            # 检查所有距离是否都大于阈值
            for res in corner_results:
                for distance in res['distances_to_segments']:
                    if distance <= d_threshold:
                        return False
            return True
        except Exception as e:
            print(f"计算过程中出错: {e}")
            return False

    # 确定初始搜索区间
    # 先找到一个有效的下界和无效的上界
    t_low = t_initial
    # 确保下界有效
    while not is_valid(t_low):
        t_low -= search_range
        if t_low < 0:  # 防止t为负值
            t_low = 0.01
            if not is_valid(t_low):
                raise ValueError("即使在极小的t值下也无法满足距离约束")

    # 找到一个无效的上界
    t_high = t_initial
    while is_valid(t_high):
        t_high += search_range
        # 防止搜索范围无限扩大
        if t_high > t_initial + search_range * 10:
            print("警告: 搜索范围已大幅扩展，可能所有t值都满足约束")
            return t_high

    # 二分法搜索
    for _ in range(max_iter):
        t_mid = (t_low + t_high) / 2

        if is_valid(t_mid):
            # 当前t有效，尝试更大的值
            t_low = t_mid
        else:
            # 当前t无效，尝试更小的值
            t_high = t_mid

        # 检查是否达到收敛精度
        if t_high - t_low < eps:
            break

    # 返回满足条件的最大t值
    return t_low


if __name__ == "__main__":
    # spiral = SpiralEuclideanPoints(a=0, b=0.55, start_theta=16 * 2 * np.pi)
    # num_points = 224
    # first_velocity = 1.0
    # n=5  #检测可能碰撞线段的端点精度
    # t=find_max_valid_t(a=0, b=0.55, start_theta=16 * 2 * np.pi,
    #                  num_points=224, first_velocity=1.0, n=n,
    #                  d_threshold=0.15, t_initial=412.0,
    #                  search_range=20.0, eps=1e-6, max_iter=100)
    # print(t)
    # # t = 412.0
    # points, thetas, velocities,corn_points = spiral.generate_points_with_velocities(num_points, first_velocity, t)
    # print(corn_points)
    #
    # print(f"生成了 {len(points)} 个点:")
    # for i in range(len(points)):
    #     x, y = points[i]
    #     print(f"点 {i + 1}: 坐标({x:.2f}, {y:.2f}), 速度: {velocities[i]:.7f} m/s")
    #
    # # 处理角点：找到每个角点最近的5个点，并计算距离
    #
    # try:
    #     corner_results = process_corner_points(points, corn_points, n)
    #
    #     # 打印结果（示例：打印第一个角点的信息）
    #     for res in corner_results:
    #         print(f"\n角点 {res['corner_index']} 坐标: {res['corner_coords']}")
    #         print(f"最近的{n}个点在points中的索引: {res['nearest_points_indices']}")
    #         print(f"到各线段的距离: {[round(d, 6) for d in res['distances_to_segments']]}")
    # except ValueError as e:
    #     print(f"错误: {e}")
    #
    # # 绘制图形
    # max_theta = max(thetas)
    # plot_thetas = np.linspace(0, max_theta, 2000)
    # plot_xs = [spiral.get_position(theta)[0] for theta in plot_thetas]
    # plot_ys = [spiral.get_position(theta)[1] for theta in plot_thetas]
    #
    # plt.figure(figsize=(12, 12))
    # plt.plot(plot_xs, plot_ys, 'b-', alpha=0.5, label='阿基米德螺线')
    #
    # # 绘制点和速度矢量
    # for i in range(len(points)):
    #     x, y = points[i]
    #     plt.plot(x, y, 'ro')
    # for i in range(len(corn_points)):
    #     x, y = corn_points[i]
    #     plt.plot(x, y, 'bo')
    # # 绘制点之间的连线
    # for i in range(1, len(points)):
    #     x1, y1 = points[i - 1]
    #     x2, y2 = points[i]
    #     plt.plot([x1, x2], [y1, y2], 'g-', alpha=0.7)
    #
    # plt.axis('equal')
    # plt.grid(True)
    # plt.legend()
    # plt.title(f'螺线上的{num_points}个点及其速度方向')
    # plt.show()

    # 定义b的区间和样本数量
    b_start = 0.40  # 区间起始值
    b_end = 0.50 # 区间结束值
    num_b_samples = 200  # 样本点数量

    # 生成b值区间
    b_values = np.linspace(b_start, b_end, num_b_samples)

    # 存储结果
    results = []

    # 固定参数
    a = 0
    start_theta = 16 * 2 * np.pi
    num_points = 224
    first_velocity = 1.0
    n = 3  # 检测可能碰撞线段的端点精度
    d_threshold = 0.15
    t_initial = 300
    search_range = 100.0
    eps = 1e-6
    max_iter = 100

    # 遍历每个b值
    for b in b_values:
        try:
            # 创建螺旋线对象
            spiral = SpiralEuclideanPoints(a=a, b=b, start_theta=start_theta)

            # 找到当前b对应的最大t
            t = find_max_valid_t(
                a=a, b=b, start_theta=start_theta,
                num_points=num_points, first_velocity=first_velocity, n=n,
                d_threshold=d_threshold, t_initial=t_initial,
                search_range=search_range, eps=eps, max_iter=max_iter
            )

            # 生成点
            points, thetas, velocities, corn_points = spiral.generate_points_with_velocities(
                num_points, first_velocity, t
            )

            # 计算第一个点到原点的距离
            first_point = points[0]
            x, y = first_point  # 假设first_point是二维坐标(x, y)
            distance = np.sqrt(x ** 2 + y ** 2)

            # 存储结果
            results.append({
                'b': b,
                'max_t': t,
                'first_point_distance': distance
            })

            print(f"b = {b:.4f}, 最大t = {t:.4f}, 第一个点距离 = {distance:.4f}")

        except Exception as e:
            print(f"处理b = {b}时出错: {str(e)}")

    # 将结果转换为numpy数组以便绘图
    b_values = np.array([res['b'] for res in results])
    distances = np.array([res['first_point_distance'] for res in results])
    max_t_values = np.array([res['max_t'] for res in results])

    # 绘制b与第一个点距离的关系图
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(b_values, distances, 'o-', color='b')
    plt.xlabel('b值')
    plt.ylabel('第一个点到原点的距离')
    plt.title('b值与第一个点距离的关系')
    plt.grid(True)

    # 绘制b与最大t的关系图
    plt.subplot(1, 2, 2)
    plt.plot(b_values, max_t_values, 'o-', color='r')
    plt.xlabel('b值')
    plt.ylabel('最大t值')
    plt.title('b值与最大t的关系')
    plt.grid(True)

    plt.tight_layout()
    plt.show()

    # 如果需要保存结果
    np.savetxt('spiral_results.csv',
               np.column_stack((b_values, max_t_values, distances)),
               header='b, max_t, first_point_distance',
               delimiter=',',
               comments='')
