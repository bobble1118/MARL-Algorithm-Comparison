import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

class CTN(nn.Module):
    def __init__(self, state_dim, action_dim, device='cuda', lambda_h=0.9, lambda_l=0.1, clip_value=1.0):
        """
        CTN 模組，用於預測合作傾向值 C
        輸入：狀態向量 (state_dim)
        輸出：各 action 的合作傾向值 (範圍 [0,1])，維度等於 action_dim
        :param state_dim: 狀態維度 (例如 2)
        :param action_dim: 行動數量 (例如 4)
        """
        super(CTN, self).__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.input_dim = state_dim  # 只使用 state 作為輸入

        # 網路架構：將 state 先經過多層全連接，再輸出 action_dim 個值
        self.fc1 = nn.Linear(self.input_dim, 128)
        self.fc2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, 64)
        # 輸出層：直接輸出一個 action_dim 維向量，經 Sigmoid 限制在 [0,1]
        self.output_layer = nn.Linear(64, self.action_dim)
        nn.init.constant_(self.output_layer.bias, 5.0)

        # 定義 optimizer（使用 Adam 優化器）
        self.optimizer = optim.Adam(self.parameters(), lr=0.001)

        # 定義 λ：合作成功時與失敗時的權重
        self.lambda_h = lambda_h  # 成功時
        self.lambda_l = lambda_l  # 失敗時

        # 梯度剪裁
        self.clip_value = clip_value

        self.device = device
        self.to(self.device)

    def forward(self, x):
        # x 預期形狀為 (batch_size, state_dim)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = torch.sigmoid(self.output_layer(x))
        return x  # 輸出形狀 (batch_size, action_dim)

    def evaluate_C(self, states):
        """
        評估給定 state 下所有 action 的合作傾向值，不進行反向傳播
        :param states: 狀態向量，可為 (state_dim,) 或 (1, state_dim)
        :return: C 值，形狀為 (batch_size, action_dim)
        """
        if not isinstance(states, torch.Tensor):
            states = torch.tensor(states, dtype=torch.float32, device=self.device)
        else:
            states = states.to(self.device)
        
        if states.dim() == 1:
            states = states.view(1, -1)
        
        with torch.no_grad():
            c_values = self(states)  # (batch_size, action_dim)
        return c_values

    def train_step(self, states, action_index, fail):
        """
        執行一次訓練步驟，僅更新選擇的動作對應的合作傾向值 C
        :param states: 狀態資料，形狀為 (batch_size, state_dim)
        :param action_index: 選擇的動作索引，形狀為 (batch_size,)（數值範圍 0 ~ action_dim-1）
        :param fail: 是否合作失敗，形狀為 (batch_size, 1)，失敗為 1，成功為 0
        :return: loss (損失值)
        """

        # 以 state 為輸入，取得所有 action 的合作傾向預測值 (batch_size, action_dim)
        c_all = self(states)
        # 將 action_index 調整為 (batch_size, 1) 並轉為 long 類型
        action_index = action_index.view(-1, 1).long().to(self.device)
        # 使用 gather() 選擇出每個 sample 中所選動作的預測值 C
        C = torch.gather(c_all, dim=1, index=action_index)  # (batch_size, 1)

        # 根據 fail 決定 λ 與 K 的值：失敗時 (fail==1) K=0, λ=lambda_l；成功時 K=1, λ=lambda_h
        lambda_val = torch.where(fail.view(-1) == 1, self.lambda_l, self.lambda_h).view(-1, 1).to(self.device)
        K = torch.where(fail.view(-1) == 1,
                        torch.tensor(-1.0, device=self.device, dtype=torch.float32),
                        torch.tensor(1.0, device=self.device, dtype=torch.float32)).view(-1, 1)
        
        # 計算目標值：C_target = K + λ * C
        # C_target = (K*lambda_val + C*(1-lambda_val))/(2)
        C_target = C + lambda_val * K *((1 - K)*C / 2 + (1 + K) / 2*(1-C))
        
        # 使用均方誤差 (MSE) 損失函數 (除以 2 方便梯度計算)
        loss = torch.mean((C_target - C) ** 2) / 2.0 

        # 反向傳播與參數更新
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), self.clip_value)
        self.optimizer.step()

        return loss

if __name__ == '__main__':
    # 假設狀態格式為 [x, y] (2 維)，並且有 4 個可能的動作
    state_dim = 2
    action_dim = 4  # 修改為 4 種行動
    # 建立 CTN 模型 (會自動移至 'cuda' 裝置，如有 GPU)
    model = CTN(state_dim, action_dim, device='cuda')

    # 示範訓練過程
    epochs = 100
    batch_size = 4

    for epoch in range(epochs):
        # 隨機生成符合 shape 的訓練資料
        states = torch.rand(batch_size, state_dim).to(device='cuda')
        # 隨機產生 0 到 3 的動作索引
        action_index = torch.randint(0, action_dim, (batch_size,)).to(device='cuda')
        # 隨機設定合作失敗與否， (0 表示成功，1 表示失敗)
        fails = torch.ones((batch_size)).to(device='cuda').to(device='cuda')

        loss = model.train_step(states=states, action_index=action_index, fail=fails)

        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.6f}")

    # 示範評估：給定某個 state，網路直接回傳該 state 下各動作的合作傾向值
    test_state = [1.5, 0.5]  # 狀態 [x, y]
    C_value = model.evaluate_C(test_state)
    print(f"評估 C 值: {C_value}")
    action_i = C_value.argmax().item()
    print(f"所選的動作index是: {action_i}")
