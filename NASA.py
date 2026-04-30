import os
import matplotlib
import numpy as np
import scipy.io
from datetime import datetime
import matplotlib.pyplot as plt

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
    time = np.array(time) - time[0]
    delta_time = np.diff(time) / 3600  # 转换为小时
    current_adjusted = np.abs(current[:-1])  # 处理电流符号
    cumulative_charge = np.cumsum(current_adjusted * delta_time)
    return np.concatenate(([0], cumulative_charge))

if __name__ == "__main__":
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
    
    capacity_06 = np.array(charge_capacity['B0006'])




    ### 3. 容量 v.s. 充放电次数 曲线
    fig, ax = plt.subplots(figsize=(6, 4))
    color_list = ['b', 'g', 'r', 'c']
    c = 0
    for name in Battery_list:
        data = discapacity[name]
        color = color_list[c]
        ax.plot(data[0], data[1], color, label=name)
        c += 1
    ax.set_xlabel('Cycle', fontsize=12)
    ax.set_ylabel('Capacity (Ah)', fontsize=12)
    ax.tick_params(labelsize=12)
    plt.legend(fontsize=12)
    plt.show()

    import matplotlib.pyplot as plt

    ### 4. 充电电流 v.s. 充电时间 曲线
    name = 'B0005'  # 查看的电池号
    time = [1, 30, 60, 90, 120, 160]  # 查看的充电次数
    # 画图
    fig, ax = plt.subplots(1, figsize=(4.5, 3))
    color_list = ['b', 'g', 'r', 'c', 'y', 'k']
    c = 0
    for t in time:
        Battery = charge[name][t]
        color = color_list[c]
        ax.plot(Battery['Time'], Battery['Current_measured'], color, label='cycle: ' + str(t))
        c += 1
    ax.set_xlabel('Time (s)', fontsize=11)
    ax.set_ylabel('Current (A)', fontsize=11)
    ax.set_xlim(right=7000)
    plt.legend(fontsize=11,loc='best')
    ax.tick_params(labelsize=11)
    plt.tight_layout()
    plt.show()

    ### 5. 充电电压 v.s. 充电时间 曲线
    name = 'B0005'  # 查看的电池号
    time = [1, 30, 60, 90, 120, 160]  # 查看的放电次数
    # 画图
    fig, ax = plt.subplots(1, figsize=(4.5,3))
    color_list = ['b', 'g', 'r', 'c', 'y', 'k']
    c = 0
    for t in time:
        Battery = charge[name][t]
        color = color_list[c]
        ax.plot(Battery['Time'], Battery['Voltage_measured'], color, label='cycle: ' + str(t))
        c += 1
    ax.set_xlabel('Time (s)', fontsize=11)
    ax.set_xlim(right=7000)
    ax.set_ylabel('Voltage (V)', fontsize=11)
    plt.legend(fontsize=11,loc='best')
    ax.tick_params(labelsize=11)
    plt.tight_layout()
    plt.show()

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


    initial_capacity = discapacity[name][1][0]
    print(f'Initial capacity of {name}: {initial_capacity} Ah')
    current_capacities = discapacity[name][1]
    SOH = [c / initial_capacity for c in current_capacities]
    print(f'State of health of {name}: {SOH}')
    fig, ax = plt.subplots(1, figsize=(12, 8))
    ax.plot(range(len(SOH)), SOH, 'b', label=name)
    ax.set(xlabel='cycle', ylabel='SOH')
    plt.legend()
    plt.show()













