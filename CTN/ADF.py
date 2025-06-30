import torch

def normalize(values):
    # 數值正規化 (避免除以 0，加入微小數值 epsilon)
    min, _ = values.min(dim=1, keepdim=True)
    max, _ = values.max(dim=1, keepdim=True)
    norm = (values - min) / (max - min + 1e-8)

    return norm
    
def action_decision_fun(Q_values, C_values, w=0.5):
    """
    輸入狀態 tensor (shape: [batch_size, action_dim])
    輸出每個行動的綜合評估值 ADF，先對 Q 值進行正規化，再做線性加權
    """
    # Q 值正規化 (避免除以 0，加入微小數值 epsilon)
    Q_norm = normalize(Q_values)
       
    # 計算 ADF： w * Q_norm + (1 - w) * C
    adf = w * Q_norm + (1 - w)* C_values
    return adf

if __name__ == "__main__":
    # 原始資料以 list 表示
    q_list = [0.3, 0.4, 0.1, 0.4]
    c_list = [0.5, 0.4, 0.1, 0.9]
    
    # 將 list 轉為 tensor，並調整形狀為 [1, 4] (batch size = 1)
    Q_norm = torch.tensor((q_list), dtype=torch.float32).unsqueeze(0)
    C_norm = torch.tensor((c_list), dtype=torch.float32).unsqueeze(0)

    print(f"Q 值: {Q_norm}")
    print(f"C 值: {C_norm}")
    
    # 計算 ADF 評估值
    adf = action_decision_fun(Q_norm, C_norm)
    print("ADF 評估值:", adf)
