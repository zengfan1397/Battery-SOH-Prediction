import os
import matplotlib
import numpy as np
import scipy.io
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr

matplotlib.use('TkAgg')  # 切换到 TkAgg 后端
plt.rcParams['font.sans-serif'] = ['Times New Roman']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

# 转换时间格式，将字符串转换成 datatime 格式
def convert_to_time(hmm):
    year, month, day, hour, minute, second = int(hmm[0]), int(hmm[1]), int(hmm[2]), int(hmm[3]), int(hmm[4]), int(hmm[5])
    return datetime(year=year, month=month, day=day, hour=hour, minute=minute, second=second)


# 加载 mat 文件
def loadMat(matfile):
    data = scipy.io.loadmat(matfile)
    filename = matfile.split("/")[-1].split(".")[0]
    col = data[filename]
    col = col[0][0][0][0]
    size = col.shape[0]

    data = []
    for i in range(size):
        k = list(col[i][3][0].dtype.fields.keys())
        d1, d2 = {}, {}
        if str(col[i][0][0]) != 'impedance':
            for j in range(len(k)):
                t = col[i][3][0][0][j][0];
                l = [t[m] for m in range(len(t))]
                d2[k[j]] = l
        d1['type'], d1['temp'], d1['time'], d1['data'] = str(col[i][0][0]), int(col[i][1][0]), str(convert_to_time(col[i][2][0])), d2
        data.append(d1)
    return data


# 提取锂电池容量
def getBatteryDiscapacity(Battery):
    cycle, capacity = [], []
    i = 1
    for Bat in Battery:
        if Bat['type'] == 'discharge':
            capacity.append(Bat['data']['Capacity'][0])
            cycle.append(i)
            i += 1
    return [cycle, capacity]


# 获取锂电池充电或放电时的测试数据
def getBatteryValues(Battery, Type='charge'):
    data=[]
    for Bat in Battery:
        if Bat['type'] == Type:
            data.append(Bat['data'])
    return data


def calculate_charge_capacity(data):
    time = np.array(data['Time']) / 3600  # 将秒转换为小时
    current = np.array(data['Current_measured'])
    capacity = np.trapezoid(current, time)  # 使用梯形法进行积分计算容量
    return capacity


def calculate_cumulative_charge(time, current):
    # 重置时间为相对值，从0开始
    # time = np.array(time) - time[0]
    delta_time = np.diff(time) / 3600  # 转换为小时
    current_adjusted = np.abs(current[:-1])  # 处理电流符号
    cumulative_charge = np.cumsum(current_adjusted * delta_time)
    return np.concatenate(([0], cumulative_charge))


def calculate_ic_curve(voltage_measured, current_measured, time_measured,
                       V_start=3.8, V_end=4.1, delta_V=0.03):
    # 生成参考电压序列
    num_points = int(round((V_end - V_start) / delta_V)) + 1
    v_ref = np.linspace(V_start, V_end, num_points, endpoint=True)
    v_ref = np.round(v_ref, decimals=3)  # 避免浮点误差

    # 初始化IC序列
    IC = np.zeros_like(v_ref)

    # 计算时间差和dQ（单位：Ah）
    delta_time = np.diff(time_measured)
    dQ = current_measured[:-1] * delta_time / 3600
    print(f"dQ: {dQ}")
    for i in range(len(voltage_measured) - 1):
        V = voltage_measured[i]
        # 找到最近的参考电压索引
        idx = np.argmin(np.abs(v_ref - V))
        # 仅当匹配误差小于delta_V/2时累加
        IC[idx] += dQ[i]
    # 按delta_V缩放（单位：Ah/V）
    IC = IC / delta_V
    return v_ref, IC


# ---------------------------
# 新增功能：绘制全生命周期IC曲线
# ---------------------------
def plot_lifetime_ic_curves(ic_curves_dict, battery_name='B0005', cycles_to_plot=None):
    """
    绘制指定电池全生命周期的IC曲线（带滤波处理）

    参数：
        ic_curves_dict: 存储IC曲线的字典
        battery_name: 电池名称 (默认'B0005')
        cycles_to_plot: 要绘制的周期列表 (默认自动选择6个代表性周期)
    """
    # 获取数据
    all_ic = ic_curves_dict[battery_name]

    # 颜色和样式设置
    cmap = plt.get_cmap('viridis')
    colors = cmap(np.linspace(0, 1, len(cycles_to_plot)))
    line_styles = ['-', '--', '-.', ':'] * 2  # 循环使用线型

    # 创建画布
    plt.figure(figsize=(12, 8))

    # 遍历每个要绘制的周期
    for idx, cycle_num in enumerate(cycles_to_plot):
        # 获取数据
        try:
            V_ref, IC = all_ic[cycle_num]
        except IndexError:
            print(f"警告：周期 {cycle_num} 超出数据范围，已跳过")
            continue

        # 数据校验
        if len(V_ref) == 0 or len(IC) == 0:
            print(f"警告：周期 {cycle_num} 数据为空，已跳过")
            continue

        # 绘图
        plt.plot(V_ref,
                 IC,
                 color=colors[idx],
                 linestyle=line_styles[idx],
                 linewidth=2,
                 alpha=0.8,
                 label=f'Cycle {cycle_num}')

    # 图表装饰
    plt.title(f'Incremental Capacity Curves ({battery_name})\n', fontsize=14)
    plt.xlabel('Voltage (V)', fontsize=12)
    plt.ylabel('dQ/dV (Ah/V)', fontsize=12)
    plt.xlim(3.7, 4.2)  # 统一电压范围
    plt.grid(True, alpha=0.3)

    # 智能图例位置
    if len(cycles_to_plot) > 5:
        plt.legend(bbox_to_anchor=(1.02, 1),
                   loc='upper left',
                   borderaxespad=0.,
                   ncol=2)
    else:
        plt.legend(loc='best')

    plt.tight_layout()
    plt.savefig(f'{battery_name}_Lifetime_IC_Curves.png', dpi=300, bbox_inches='tight')
    plt.show()


def extract_health_features(V_ref, IC, V_start=3.8, V_end=4.1):
    mask = (V_ref >= V_start) & (V_ref <= V_end)
    assert sum(mask) == 11, f"特征点数量应为11，实际得到{sum(mask)}"  # 验证逻辑
    HI = IC[mask]

    return HI

def moving_average_filter(data, window_size=3):
    """对一维数据执行移动平均滤波（边界保留原始值）"""
    filtered = np.zeros_like(data)
    half_window = window_size // 2

    for i in range(len(data)):
        # 处理边界情况
        start = max(0, i - half_window)
        end = min(len(data), i + half_window + 1)

        # 窗口实际大小可能小于设定值（边界处）
        actual_window = end - start
        filtered[i] = np.sum(data[start:end]) / actual_window

    return filtered

def plot_health_features(HI_matrix, V_ref, battery_name):
    """集成滤波的4-4-3分图绘制"""
    group_config = [
        {"indices": range(0,4), "title": "3.80V-3.89V"},
        {"indices": range(4,8), "title": "3.92V-4.01V"},
        {"indices": range(8,11), "title": "4.04V-4.10V"}
    ]

    fig, axs = plt.subplots(3, 1, figsize=(12,10))
    fig.suptitle(f'Health Feature Evolution for {battery_name} (Smoothed)', y=1.05)

    for idx, (ax, config) in enumerate(zip(axs, group_config)):
        for col in config["indices"]:
            # 获取原始数据并滤波
            raw_data = HI_matrix[1:, col]
            smoothed = moving_average_filter(raw_data, 3)

            # 绘制双曲线
            ax.plot(raw_data, '-',  linewidth=1,label=f'H{col+1}')  # 原始数据
            # ax.plot(smoothed, '-', linewidth=2, label=f'H{col+1}')  # 滤波数据

        # 坐标轴设置
        ax.set(ylabel='dQ/dV (Ah/V)', title=config["title"])
        ax.grid(True)
        ax.legend(loc='upper right', fontsize=8)
        # 仅最后一个子图显示xlabel
        ax.set(xlabel='Cycle Number' if idx==2 else '')
    plt.tight_layout()
    plt.show()


# ---------------------------
# 对齐健康特征与充入容量
# ---------------------------
def align_features_with_charge_capacity(health_features_dict, charge_capacity_dict, battery_name):
    """
    精确对齐健康特征与充入容量索引（严格验证周期对应关系）
    """
    # 获取原始数据
    HI_matrix = np.array(health_features_dict[battery_name])  # 健康特征矩阵 (N_cycles x 11)
    capacities = charge_capacity_dict[battery_name]  # 充入容量列表 (N_cycles)

    # 截断容量数据以匹配健康特征（capacities[1:]对应HI_matrix[0:]）
    aligned_HI = HI_matrix[1:-1, :]
    aligned_cap = capacities[1:-1]  # 从第2个周期开始

    # 最终长度验证
    if len(aligned_cap) != aligned_HI.shape[0]:
        raise ValueError(f"对齐后长度不一致: HI={aligned_HI.shape[0]}, cap={len(aligned_cap)}")

    return aligned_HI, aligned_cap


# ---------------------------
#  绘制特征与容量关系
# ---------------------------

def plot_HI_vs_charge_capacity(HI, capacity, battery_name='B0005'):
    """
    绘制全部11个健康特征与充入容量的关系
    """
    plt.figure(figsize=(4.5, 3))
    cmap = plt.get_cmap('tab20')  # 使用支持更多颜色的色系
    num_features = HI.shape[1]

    # 生成电压标签 (3.8V ~ 4.1V, 步长0.03V)
    voltage_labels = [f"{3.8 + i * 0.03:.2f}V" for i in range(num_features)]

    # 为每个特征绘制子图
    plt.subplots_adjust(right=0.85)  # 为图例留出空间

    # 绘制所有特征
    for col in range(num_features):
        hi_values = HI[:, col]
        r, _ = pearsonr(hi_values, capacity)

        # 散点图
        plt.scatter(hi_values, capacity,
                    color=cmap(col / num_features),  # 颜色按比例分配
                    alpha=0.6,
                    marker='o' if col < 6 else 's',  # 前6个用圆形，后5个用方形
                    s=40,
                    edgecolor='w',
                    linewidth=0.5,
                    label=f'HI{col + 1} ({voltage_labels[col]})\nr={r:.2f}')

        # 趋势线
        z = np.polyfit(hi_values, capacity, 1)
        plt.plot(hi_values, np.poly1d(z)(hi_values),
                 color=cmap(col / num_features),
                 linestyle='--',
                 linewidth=1,
                 alpha=0.7)

    # 图表装饰
    plt.title(f'All Health Features vs Charge Capacity ({battery_name})\n', fontsize=14)
    plt.xlabel('Health Feature Value (dQ/dV in Ah/V)', fontsize=11)
    plt.ylabel('Charge Capacity (Ah)', fontsize=11)
    plt.grid(alpha=0.3)

    # 图例优化
    leg = plt.legend(bbox_to_anchor=(1.02, 1),
                     loc='upper left',
                     borderaxespad=0.,
                     ncol=2,  # 分两列显示
                     title="Feature (Voltage) | Pearson's r")
    leg.get_frame().set_alpha(0.9)

    plt.tight_layout()
    plt.savefig(f'{battery_name}_All_HI_vs_Capacity.png', dpi=300, bbox_inches='tight')
    plt.show()





Battery_list = ['B0005', 'B0006', 'B0007', 'B0018'] # 4 个数据集的名字

discapacity, charge, discharge, charge_capacity, terminal_voltage = {}, {}, {}, {}, {}  # 4 个数据集的容量数据
for name in Battery_list:
    data = loadMat('./data/' + name + '.mat')
    discapacity[name] = getBatteryDiscapacity(data)              # 放电时的容量数据
    charge[name] = getBatteryValues(data, 'charge')        # 充电数据
    discharge[name] = getBatteryValues(data, 'discharge')  # 放电数据

# 计算并打印充入容量
for name in Battery_list:
    capacities = []
    for charge_data in charge[name]:
        capacity = calculate_charge_capacity(charge_data)
        capacities.append(capacity)
    charge_capacity[name] = capacities
    abnormal_idx = 32
    if len(capacities) > abnormal_idx and len(capacities) > abnormal_idx - 1:
        if capacities[abnormal_idx] < 0.1:  # 阈值可根据实际情况调整
            print(f"修正 {name} 的异常周期索引 {abnormal_idx}")
            # 用前一周期的值替换
            charge_capacity[name][abnormal_idx] = charge_capacity[name][abnormal_idx - 1]

### 6. 锂电池充电电流、电压、电量关系曲线
battery_name = 'B0005'
data = loadMat('./data/' + battery_name + '.mat')
# 提取充电数据
charge_data = getBatteryValues(data, 'charge')
# 需要提取的充电周期
cycles_to_plot = [1, 30, 60, 90, 120, 160]
fig1, ax1 = plt.subplots(1, figsize=(12, 8))
fig2, ax2 = plt.subplots(1, figsize=(12, 8))
color_list = ['b', 'orange', 'g', 'r', 'm', 'k']
c = 0
for cycle_index in cycles_to_plot:
    cycle = charge_data[cycle_index]
    time = np.array(cycle['Time'])
    current = np.array(cycle['Current_measured'])
    voltage = np.array(cycle['Voltage_measured'])
    # 计算累积电量
    cumulative_charge = calculate_cumulative_charge(time, current)
    # 绘制关系曲线
    color = color_list[c]
    ax1.plot(time, cumulative_charge, color, label=f'Cycle {cycle_index}')
    ax2.plot(voltage,cumulative_charge,  color, label=f'Cycle {cycle_index}')
    c += 1
# 设置第一个图的标签和标题
ax1.set(xlabel='time (s)', ylabel='Charge (Ah)', title='Cumulative Charge vs. Time for B0005')
ax1.legend()
# 设置第二个图的标签和标题
ax2.set(xlabel='Voltage (V)', ylabel='Charge (Ah)', title='Voltage vs. Cumulative Charge for B0005')
ax2.set_xlim(3.4, 4.2)
ax2.set_ylim(0, 1.6)
ax2.legend()
# plt.show()

# 存储IC曲线和健康特征
ic_curves = {}  # 存储IC曲线
health_features = {}  # 存储健康特征

name = 'B0005'
all_ic = []
all_hi = []

for idx, cycle_data in enumerate(charge[name]):
    # 获取原始数据
    time = np.array(cycle_data['Time'])
    current = np.array(cycle_data['Current_measured'])
    voltage = np.array(cycle_data['Voltage_measured'])

    # 检查并修复数据
    mask = (voltage >= 3.8) & (voltage <= 4.1)
    time_in_range = time[mask]
    current_in_range = current[mask]
    voltage_in_range = voltage[mask]

    # 如果电压范围内没有数据，尝试使用邻近周期的数据
    if len(voltage_in_range) < 11:
        print(f"Cycle {idx}: 电压范围内满足条件的数据不足，尝试使用邻近周期的数据。")

        replaced = False  # 标记是否成功替换
        if idx > 0:  # 使用上一周期的数据
            print(f"Cycle {idx}: Replacing with data from previous cycle.")
            prev_cycle_data = charge[name][idx - 1]
            prev_voltage = np.array(prev_cycle_data['Voltage_measured'])
            prev_current = np.array(prev_cycle_data['Current_measured'])
            prev_time = np.array(prev_cycle_data['Time'])

            # 筛选上一周期的有效数据
            mask_prev = (prev_voltage >= 3.8) & (prev_voltage <= 4.1)
            voltage_in_range = prev_voltage[mask_prev]
            current_in_range = prev_current[mask_prev]
            time_in_range = prev_time[mask_prev]
            replaced = len(voltage_in_range) > 0

        if not replaced and idx < len(charge[name]) - 1:  # 使用下一周期的数据
            print(f"Cycle {idx}: Replacing with data from next cycle.")
            next_cycle_data = charge[name][idx + 1]
            next_voltage = np.array(next_cycle_data['Voltage_measured'])
            next_current = np.array(next_cycle_data['Current_measured'])
            next_time = np.array(next_cycle_data['Time'])

            # 筛选下一周期的有效数据
            mask_next = (next_voltage >= 3.8) & (next_voltage <= 4.1)
            voltage_in_range = next_voltage[mask_next]
            current_in_range = next_current[mask_next]
            time_in_range = next_time[mask_next]
            replaced = len(voltage_in_range) > 0

        if not replaced:
            print(f"Cycle {idx}: Skipping due to lack of adjacent cycle data.")
            continue

    # 校验替换后的数据长度和一致性
    if len(voltage_in_range) < 11:
        print(f"Cycle {idx}: Warning! Replaced data is still incomplete.")
        continue


    # 计算 IC 曲线（使用 30mV 间隔）
    V_ref, IC = calculate_ic_curve(voltage_in_range, current_in_range, time_in_range,
                                   V_start=3.8, V_end=4.1, delta_V=0.03)

    # 提取健康特征
    HI = extract_health_features(V_ref, IC)


    # 保存结果
    all_ic.append((V_ref, IC))
    all_hi.append(HI)

# 存储IC曲线和健康特征
ic_curves[name] = all_ic
health_features[name] = all_hi

### 7. 绘制 IC 曲线
selected_cycles = [1, 30, 60, 90, 120, 160]
# 调用绘图函数
plot_lifetime_ic_curves(ic_curves,
                       battery_name='B0005',
                       cycles_to_plot=selected_cycles)

### 8. 健康特征演化曲线
name = 'B0005'
HI_matrix = np.array(health_features[name])
V_ref = ic_curves[name][0][0]  # 获取电压参考序列
# 执行绘图
plot_health_features(HI_matrix, V_ref, name)


HI_aligned, charge_cap_aligned = align_features_with_charge_capacity(health_features, charge_capacity, name)

plot_HI_vs_charge_capacity(HI_aligned, charge_cap_aligned, battery_name=name)

plt.figure(figsize=(10,6))
plt.scatter(HI_aligned[:,10], charge_cap_aligned, alpha=0.5, c='r', label='H11 (4.10V)')
plt.xlabel('Health Feature Value (dQ/dV in Ah/V)')
plt.ylabel('Charge Capacity (Ah)')
plt.title('H11 vs Capacity Correlation')
plt.grid(True)
plt.legend()
# plt.show()





