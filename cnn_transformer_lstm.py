import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib
import matplotlib.pyplot as plt
from torch.nn import TransformerEncoder, TransformerEncoderLayer
from sklearn.preprocessing import MinMaxScaler

matplotlib.use('TkAgg')

# 设备
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

# 读取数据
df = pd.read_csv('HI_05.csv')

# 归一化
scaler = MinMaxScaler(feature_range=(0, 1))
df[['Hl3', 'Hl4', 'Hl5', 'Hl6', 'Hl7', 'Hl8', 'Tcv', 'Tcc', 'Tav_c', 'Tav_v']] = scaler.fit_transform(
    df[['Hl3', 'Hl4', 'Hl5', 'Hl6', 'Hl7', 'Hl8', 'Tcv', 'Tcc', 'Tav_c', 'Tav_v']])

x = df[['Hl3', 'Hl4', 'Hl5', 'Hl6', 'Hl7', 'Hl8', 'Tcv', 'Tcc', 'Tav_c', 'Tav_v']].values
y = df['SOH'].values


# 数据转换函数
def seq_data(x, y, sequence_length):
    x_seq, y_seq = [], []
    for i in range(len(x) - sequence_length):
        x_seq.append(x[i: i + sequence_length])
        y_seq.append(y[i + sequence_length])
    return torch.FloatTensor(x_seq).to(device), torch.FloatTensor(y_seq).to(device).view(-1, 1)


# 设置序列长度
sequence_length = 30
split = int(0.7 * len(x))

x_seq, y_seq = seq_data(x, y, sequence_length)
x_train_seq, y_train_seq = x_seq[:split], y_seq[:split]
x_test_seq, y_test_seq = x_seq[split:], y_seq[split:]


# CNN + Transformer + LSTM 预测模型
class CNNTransformerLSTM(nn.Module):
    def __init__(self, input_dim, embed_dim, num_heads, ff_dim, num_layers, lstm_hidden, lstm_layers, dropout=0.1):
        super(CNNTransformerLSTM, self).__init__()

        # 卷积层进行多尺度特征提取
        self.conv1 = nn.Conv1d(in_channels=input_dim, out_channels=64, kernel_size=3, padding=1)


        # 线性映射到Transformer维度
        self.embedding = nn.Linear(64, embed_dim)

        # Transformer编码层
        encoder_layers = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads, dim_feedforward=ff_dim,
                                                    dropout=dropout)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers=num_layers)

        # LSTM层
        self.lstm = nn.LSTM(embed_dim, lstm_hidden, lstm_layers, batch_first=True, dropout=dropout)

        # 全连接层
        self.fc = nn.Sequential(
            nn.Linear(lstm_hidden, 32),
            nn.ReLU(),
            nn.Linear(32, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        x_conv = x.permute(0, 2, 1)  # 调整维度以适应卷积层
        x_conv = nn.ReLU()(self.conv1(x_conv))
        x_conv = x_conv.permute(0, 2, 1)  # 调整维度以适应Transformer层

        x_embed = self.embedding(x_conv)  # 线性映射到Transformer维度
        x_transformer = self.transformer_encoder(x_embed)  # Transformer编码

        x_lstm, _ = self.lstm(x_transformer)  # LSTM处理
        x_out = self.fc(x_lstm[:, -1, :])  # 取最后一个时间步

        return x_out


# 模型参数
input_dim = 10  # 特征数
embed_dim = 64  # Transformer 维度
num_heads = 2
ff_dim = 128
num_layers = 2
lstm_hidden = 128
lstm_layers = 1
dropout = 0.25

# 初始化模型
model = CNNTransformerLSTM(input_dim, embed_dim, num_heads, ff_dim, num_layers, lstm_hidden, lstm_layers, dropout).to(
    device)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.0015)

# 训练
epochs = 100
batch_size = 32

for epoch in range(epochs):
    model.train()
    permutation = torch.randperm(x_train_seq.size(0))
    epoch_loss = 0

    for i in range(0, x_train_seq.size(0), batch_size):
        indices = permutation[i:i + batch_size]
        batch_x, batch_y = x_train_seq[indices], y_train_seq[indices]

        optimizer.zero_grad()
        y_pred = model(batch_x)
        loss = criterion(y_pred, batch_y)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()

    print(f"Epoch {epoch + 1}/{epochs}, Loss: {epoch_loss / (x_train_seq.size(0) // batch_size):.6f}")

# 测试
model.eval()
with torch.no_grad():
    predicted = model(x_train_seq.to(device)).to('cpu').numpy()
    predicted_test = model(x_test_seq.to(device)).to('cpu').numpy()
    y_train_seq = y_train_seq.cpu().numpy()
    y_test_seq = y_test_seq.cpu().numpy()

plt.figure(figsize=(12, 6))
plt.plot(range(len(y_train_seq), len(y_train_seq) + len(y_test_seq)), y_test_seq, label='Actual (Test)', color='b')
plt.plot(range(len(y_train_seq), len(y_train_seq) + len(y_test_seq)), predicted_test, label='Predicted (Test)',
         color='red')
plt.xlabel('cycle')
plt.ylabel('SOH')
plt.legend()
plt.xlim(len(y_train_seq), len(y_train_seq) + len(y_test_seq))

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
plt.scatter(range(len(y_train_seq), len(y_train_seq) + len(y_test_seq)), relative_error_test,
            label='Relative Error (Test)', color='red')
plt.xlabel('cycle')
plt.ylabel('Relative Error(%)')
plt.legend()
plt.show()

# 保存模型
# torch.save(model.state_dict(), 'cnn_transformer_lstm_model_v2.pth')

# 加载新电池数据
new_df = pd.read_csv('HI_07.csv')

# 使用训练时的scaler对新数据进行归一化
new_df[['Hl3', 'Hl4', 'Hl5', 'Hl6', 'Hl7', 'Hl8', 'Tcv', 'Tcc', 'Tav_c', 'Tav_v']] = scaler.transform(
    new_df[['Hl3', 'Hl4', 'Hl5', 'Hl6', 'Hl7', 'Hl8', 'Tcv', 'Tcc', 'Tav_c', 'Tav_v']]
)

# 生成序列数据
new_x = new_df[['Hl3', 'Hl4', 'Hl5', 'Hl6', 'Hl7', 'Hl8', 'Tcv', 'Tcc', 'Tav_c', 'Tav_v']].values
new_y = new_df['SOH'].values  # 假设有真实SOH
new_x_seq, new_y_seq = seq_data(new_x, new_y, sequence_length)

# 加载训练好的模型权重
model.load_state_dict(torch.load('cnn_transformer_lstm_model_v2.pth'))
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

# 计算误差（如果有真实值）
rmse_new = np.sqrt(np.mean((predictions_new - new_y_seq) ** 2))
print(f'RMSE on New Battery: {rmse_new:.4f}')

# MSE
mse_new = np.mean((predictions_new - new_y_seq) ** 2)
print(f'MSE on New Battery: {mse_new:.5f}')

# MAPE
mape_new = np.mean(np.abs((predictions_new - new_y_seq) / new_y_seq)) * 100
print(f'MAPE on New Battery: {mape_new:.4f}%')

# 计算相对误差
relative_error_new = ((predictions_new - new_y_seq) / new_y_seq) * 100
plt.figure(figsize=(12, 6))
plt.scatter(range(len(new_y_seq)), relative_error_new, label='Relative Error', color='red')
plt.xlabel('cycle')
plt.ylabel('Relative Error(%)')
plt.legend()
plt.show()
