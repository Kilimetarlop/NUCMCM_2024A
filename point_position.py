import numpy as np
import matplotlib.pyplot as plt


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
        self.b = b
        self.start_theta = start_theta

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

    def find_next_theta(self, current_theta, target_distance):
        """
        找到从当前角度出发，沿螺线向外移动，使得欧氏距离为目标距离的角度

        参数:
        current_theta -- 当前点的角度
        target_distance -- 目标欧氏距离

        返回:
        下一个点的角度
        """

        # 定义目标函数：距离差
        def distance_diff(theta):
            return self.euclidean_distance(current_theta, theta) - target_distance

        # 初始搜索范围
        left = current_theta
        right = current_theta + 0.1  # 初始小范围

        # 扩展搜索范围直到找到符号变化（确保有解）
        while distance_diff(right) < 0:
            right *= 2
            # 防止无限循环
            if right > current_theta + 1000:
                raise ValueError("无法找到满足距离要求的点")

        # 二分法求解
        for _ in range(100):
            mid = (left + right) / 2
            diff = distance_diff(mid)

            if abs(diff) < 1e-6:
                return mid
            elif diff < 0:
                left = mid
            else:
                right = mid

        return (left + right) / 2

    def generate_points(self, num_points):
        """
        生成指定数量的点，第一个点到第二个点距离为2.86m，其余为1.65m

        参数:
        num_points -- 点的总数，至少为3

        返回:
        points -- 点的列表，每个元素是(x, y)坐标
        thetas -- 每个点对应的角度
        """
        if num_points < 3:
            raise ValueError("点的数量必须不少于3个")

        points = []
        thetas = [self.start_theta]  # 第一个点的角度

        # 计算第一个点
        x0, y0 = self.get_position(self.start_theta)
        points.append((x0, y0))

        # 计算第二个点（特殊距离2.86m）
        theta2 = self.find_next_theta(self.start_theta, 2.86)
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

        return points, thetas


# 示例用法
if __name__ == "__main__":
    # 创建螺线生成器实例
    spiral = SpiralEuclideanPoints(a=0, b=0.55, start_theta=16*2 * np.pi)

    # 设置要生成的点数量（不少于3个）
    num_points = 224  # 可以修改这个值生成不同数量的点

    # 生成点
    points, thetas = spiral.generate_points(num_points)
    print(f"生成了 {len(points)} 个点:")
    for i in range(len(points)):
        x, y = points[i]
        print(f"点 {i + 1}: ({x:.2f}, {y:.2f})，角度: {thetas[i]:.2f} 弧度")

        # 打印与前一个点的距离（验证）
        if i > 0:
            dist = spiral.euclidean_distance(thetas[i - 1], thetas[i])
            print(f"   与点 {i} 的距离: {dist:.2f}米")

    # 绘制螺线和生成的点
    # 生成螺线用于绘图
    max_theta = max(thetas)  # 稍微超出最后一个点的角度
    plot_thetas = np.linspace(0, max_theta, 2000)
    plot_xs = [spiral.get_position(theta)[0] for theta in plot_thetas]
    plot_ys = [spiral.get_position(theta)[1] for theta in plot_thetas]

    plt.figure(figsize=(10, 10))
    plt.plot(plot_xs, plot_ys, 'b-', alpha=0.5, label='阿基米德螺线')

    # 绘制生成的点
    for i, (x, y) in enumerate(points):
        plt.plot(x, y, 'ro')
        # plt.text(x, y, f'点 {i + 1}', fontsize=9)

    # 绘制点之间的连线（展示欧氏距离）
    for i in range(1, len(points)):
        x1, y1 = points[i - 1]
        x2, y2 = points[i]
        plt.plot([x1, x2], [y1, y2], 'g--', alpha=0.7)

    plt.axis('equal')
    plt.grid(True)
    plt.legend()
    plt.title(f'阿基米德螺线上的{num_points}个点（基于欧氏距离）')
    plt.show()
