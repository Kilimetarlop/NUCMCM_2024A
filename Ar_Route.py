import numpy as np
import matplotlib.pyplot as plt


def archimedean_spiral(a=0, b=1, theta_min=-16*np.pi,theta_max=10 * np.pi, num_points=1000):
    """
    生成阿基米德螺线的坐标点

    参数:
    a -- 起始点到极点的距离
    b -- 控制螺线旋转时远离极点的速度
    theta_max -- 最大角度(弧度)
    num_points -- 生成的点数

    返回:
    x, y -- 螺线的笛卡尔坐标
    """
    # 生成角度数组
    theta = np.linspace(theta_min, theta_max, num_points)

    # 计算极坐标中的r
    r = a + b * theta

    # 转换为笛卡尔坐标
    x = r * np.cos(theta)
    y = r * np.sin(theta)

    return x, y


def plot_spiral(x, y, title="阿基米德螺线"):
    """绘制阿基米德螺线"""
    plt.figure(figsize=(8, 8))
    plt.plot(x, y, 'b-', linewidth=2)
    plt.title(title, fontsize=14)
    plt.axis('equal')  # 等比例显示
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.show()


if __name__ == "__main__":
    # 生成并绘制阿基米德螺线
    # 可以通过调整a和b参数来改变螺线的形状
    x, y = archimedean_spiral(a=0, b=0.55, theta_max=16 *2* np.pi)
    # x2, y2 = archimedean_spiral(a=0, b=-0.55, theta_max=16 * 2 * np.pi)
    plt.figure(figsize=(8, 8))
    plt.plot(x, y, 'b-', linewidth=2)
    # plt.plot(x2, y2, 'r-', linewidth=2)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.show()

