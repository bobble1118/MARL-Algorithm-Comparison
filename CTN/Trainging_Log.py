import os
import datetime

def get_log_filename(base="log_", extension=".txt", dir_pos="./log"):
    """
    按照時間戳附加檔案名稱。
    """ 
    # dir_pos = "./log/" 

    # 取得當前時間
    timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")

    # 以時間戳記標註檔案
    filename = dir_pos + f"/{base}{timestamp}{extension}" 

    return filename

def file_write(log_file, content = ''):
    # 切換到指定目錄
    os.chdir("./log")
    log_file.write(content)
    log_file.flush()  # 寫入檔案
    print(content.strip())
    os.chdir("..")

if __name__ == '__main__':
    # 產生 log 檔名
    log_filename = get_log_filename()
    print(f"Training log will be saved to: {log_filename}")

    # 開啟 log 檔案寫入訓練紀錄
    log_file = open(log_filename, "w", encoding="utf-8")

    # 測試寫入功能
    file_write(log_file, 'test')

    log_file.close()
