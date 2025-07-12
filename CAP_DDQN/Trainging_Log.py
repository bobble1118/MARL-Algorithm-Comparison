import os
import datetime

def get_log_filename(base="log_", extension=".txt", dir_pos="./CAP_DDQN/log"):
    """
    按照時間戳附加檔案名稱。
    """ 
    # 確保 log 目錄存在
    if not os.path.exists(dir_pos):
        os.makedirs(dir_pos)

    # 取得當前時間
    timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")

    # 以時間戳記標註檔案
    filename = dir_pos + f"/{base}{timestamp}{extension}" 

    return filename

def file_write(log_file, content = ''):
    log_file.write(content)
    log_file.flush()  # 寫入檔案
    print(content.strip())


if __name__ == '__main__':
    # 產生 log 檔名
    log_filename = get_log_filename()
    print(f"Training log will be saved to: {log_filename}")

    # 開啟 log 檔案寫入訓練紀錄
    log_file = open(log_filename, "w", encoding="utf-8")

    # 測試寫入功能
    file_write(log_file, 'test')

    log_file.close()
