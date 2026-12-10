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
    adf = (1-w) * Q_norm + w* C_values
    return adf

def ADFweightADjust(T_total, episode):
    # --- 超參數 ---
    T_peak_ratio = 0.15  # 達到峰值的時間佔比
    w_peak = 0.55         # 權重峰值
    w_end = 0.45         # 最終殘留權重

    T_peak = T_total * T_peak_ratio

    # --- 在每一步計算當前權重 w_coop ---
    current_step = episode
    if current_step > T_peak:
        # 第二階段：線性下降
        progress_after_peak = (current_step - T_peak) / (T_total - T_peak)
        ADF_weight = w_peak - progress_after_peak * (w_peak - w_end)
    else:
        ADF_weight = w_peak

    # 確保權重在合理範圍內
    ADF_weight = max(w_end, ADF_weight)
    return ADF_weight
