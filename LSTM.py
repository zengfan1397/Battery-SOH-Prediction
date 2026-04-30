import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
matplotlib.use('TkAgg')

df = pd.read_csv('HI_05.csv')

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
scaler = MinMaxScaler(feature_range=(0, 1))

df[['Hl3','Hl4','Hl5',
    'Hl6','Hl7','Hl8', 'Tcv', 'Tcc', 'Tav_c', 'Tav_v']] = scaler.fit_transform(df[['Hl3','Hl4','Hl5','Hl6'
    ,'Hl7','Hl8', 'Tcv', 'Tcc', 'Tav_c', 'Tav_v']])

x = df[['Hl3','Hl4','Hl5','Hl6','Hl7','Hl8', 'Tcv', 'Tcc', 'Tav_c', 'Tav_v']].values
y = df['SOH'].values


def seq_data(x, y, sequence_length):
  x_seq = []
  y_seq = []
  for i in range(len(x) - sequence_length):
    x_seq.append(x[ i : i + sequence_length])
    y_seq.append(y[i + sequence_length])

  return torch.FloatTensor(x_seq).to(device), torch.FloatTensor(y_seq).to(device).view(-1, 1)


split = int(0.7 * len(x))
sequence_length = 5
x_seq, y_seq = seq_data(x, y, sequence_length)

# 划分训练集和测试集
x_train_seq = x_seq[:split]
y_train_seq = y_seq[:split]

x_test_seq = x_seq[split:]
y_test_seq = y_seq[split:]

print(x_train_seq.shape, y_train_seq.size())
print(x_test_seq.size(), y_test_seq.size())

print(x_seq)

train = torch.utils.data.TensorDataset(x_train_seq, y_train_seq)
test = torch.utils.data.TensorDataset(x_test_seq, y_test_seq)

batch_size = 32
train_loader = torch.utils.data.DataLoader(dataset=train, batch_size=batch_size, shuffle=True)
test_loader = torch.utils.data.DataLoader(dataset=test, batch_size=batch_size)


class LSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, device):
        super(LSTM, self).__init__()
        self.device = device
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        # LSTM层
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True
        )

        # 全连接层
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 32),  # 输入维度=32（LSTM隐藏单元数）
            nn.ReLU(),  # 添加激活函数
            nn.Linear(32, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        # 初始化隐藏状态
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(self.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(self.device)

        # LSTM前向传播
        out, (hn, cn) = self.lstm(x, (h0, c0))  # out形状: (batch_size, seq_len, hidden_size)
        last_time_step_out = out[:, -1, :]  # 取最后一个时间步 → (batch_size, hidden_size)

        # 全连接层预测
        output = self.fc(last_time_step_out)  # 输入维度=32 → 输出=1
        return output

# 参数设置
input_size = 10
hidden_size = 32
num_layers = 1

model = LSTM(input_size = input_size,
             hidden_size=hidden_size,
             num_layers = num_layers,
             device=device).to(device)

criterion = nn.MSELoss()
num_epochs = 1000
optimizer = optim.Adam(model.parameters(), lr=5e-3)

loss_graph = []
n = len(train_loader)

train_losses, test_losses = [], []
predictions = []
actuals = []

for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    for data in train_loader:
        seq, target = data
        optimizer.zero_grad()
        output = model(seq)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    train_loss = running_loss / len(train_loader)
    train_losses.append(train_loss)

    # 验证步骤
    model.eval()
    test_loss = 0.0
    with torch.no_grad():
        for data in test_loader:
            seq, target = data
            output = model(seq)
            test_loss += criterion(output, target).item()
    test_loss /= len(test_loader)

    if epoch % 100 == 99:
        print(f'Epoch {epoch}: Train Loss {train_loss:.4f}, Test Loss {test_loss:.4f}')

with torch.no_grad():
    predicted = model(x_train_seq.to(device)).to('cpu').numpy()
    predicted_test = model(x_test_seq.to(device)).to('cpu').numpy()
    y_train_seq = y_train_seq.cpu().numpy()
    y_test_seq = y_test_seq.cpu().numpy()


plt.figure(figsize=(12, 6))
# plt.plot(range(len(y_train_seq)), y_train_seq, color='blue')
# plt.plot(range(len(y_train_seq)), predicted, color='orange')
# 绘制测试集的实际值和预测值
plt.plot(range(len(y_train_seq), len(y_train_seq) + len(y_test_seq)), y_test_seq, label='Actual (Test)', color='b')
plt.plot(range(len(y_train_seq), len(y_train_seq) + len(y_test_seq)), predicted_test, label='Predicted (Test)', color='red')
plt.xlabel('cycle')
plt.ylabel('SOH')
plt.legend()
plt.xlim(len(y_train_seq), len(y_train_seq) + len(y_test_seq))  # 设置x轴范围


# 计算RMSE 均方根误差
rmse_train = np.sqrt(np.mean((predicted - y_train_seq) ** 2))
rmse_test = np.sqrt(np.mean((predicted_test - y_test_seq) ** 2))
print(f'RMSE on Train set: {rmse_train:.4f}')
print(f'RMSE on Test set: {rmse_test:.4f}')

# 计算MSE 均方误差
mse_train = np.mean((predicted - y_train_seq) ** 2)
mse_test = np.mean((predicted_test - y_test_seq) ** 2)
print(f'MSE on Train set: {mse_train:.4f}')
print(f'MSE on Test set: {mse_test:.4f}')

# MAPE 平均绝对百分比误差
mape_train = np.mean(np.abs((predicted - y_train_seq) / y_train_seq)) * 100
mape_test = np.mean(np.abs((predicted_test - y_test_seq) / y_test_seq)) * 100
print(f'MAPE on Train set: {mape_train:.4f}%')
print(f'MAPE on Test set: {mape_test:.4f}%')

# 相对误差
relative_error_test = ((predicted_test - y_test_seq) / y_test_seq) * 100
plt.figure(figsize=(12, 6))
plt.scatter(range(len(y_train_seq), len(y_train_seq) + len(y_test_seq)), relative_error_test, label='Relative Error (Test)', color='red')
plt.xlabel('cycle')
plt.ylabel('Relative Error(%)')
plt.legend()
plt.show()

# torch.save(model.state_dict(), 'lstm_model_v2.pth')  # 保存模型


# 加载新电池数据
new_df = pd.read_csv('HI_05.csv')
print(new_df.columns)

# 使用训练时的scaler对新数据进行归一化
new_df[['Hl3', 'Hl4', 'Hl5',
        'Hl6', 'Hl7', 'Hl8', 'Tcv', 'Tcc', 'Tav_c', 'Tav_v' ]] = scaler.transform(
            new_df[['Hl3', 'Hl4', 'Hl5',
                    'Hl6', 'Hl7', 'Hl8', 'Tcv', 'Tcc', 'Tav_c', 'Tav_v' ]]
        )

# 生成序列数据
new_x = new_df[['Hl3', 'Hl4', 'Hl5',
                'Hl6', 'Hl7', 'Hl8', 'Tcv', 'Tcc', 'Tav_c', 'Tav_v' ]].values
new_y = new_df['SOH'].values  # 假设有真实SOH
new_x_seq, new_y_seq = seq_data(new_x, new_y, sequence_length)

# 加载训练好的模型权重
model.load_state_dict(torch.load('lstm_model_v2.pth'))
model.eval()

# 预测
with torch.no_grad():
    predictions_new = model(new_x_seq.to(device)).cpu().numpy()
    new_y = new_y_seq.cpu().numpy()
    new_y_seq = new_y_seq.cpu().numpy()

# 可视化
plt.figure(figsize=(12, 6))
plt.plot(range(len(new_y_seq)), new_y, label='Actual SOH', color='blue')  # 真实SOH
plt.plot(range(len(new_y_seq)), predictions_new, label='Predicted SOH', color='red')  # 预测SOH
plt.xlabel('cycle')
plt.ylabel('SOH')
plt.legend()
plt.show()

# 计算误差（如果有真实值）
rmse_new = np.sqrt(np.mean((predictions_new - new_y_seq) ** 2))
print(f'RMSE on New Battery: {rmse_new:.4f}')

# MSE
mse_new = np.mean((predictions_new - new_y_seq) ** 2)
print(f'MSE on New Battery: {mse_new:.5f}')

# MAPE
mape_train = np.mean(np.abs((predictions_new - new_y_seq) / new_y_seq)) * 100
print(f'MAPE on New Battery: {mape_train:.4f}%')

# 计算相对误差
relative_error_new = ((predictions_new - new_y_seq) / new_y_seq) * 100
plt.figure(figsize=(12, 6))
plt.scatter(range(len(new_y_seq)), relative_error_new, label='Relative Error', color='red')
plt.xlabel('cycle')
plt.ylabel('Relative Error(%)')
plt.legend()
plt.show()

