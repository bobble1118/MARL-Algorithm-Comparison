import os
import datetime


def get_log_filename(base="log_", extension=".txt", dir_pos="./results/log"):
    """回傳 dir_pos/{base}{時間戳}{extension}，並確保目錄存在"""
    os.makedirs(dir_pos, exist_ok=True)
    return f"{dir_pos}/{base}{datetime.datetime.now():%Y%m%d-%H%M%S}{extension}"


def file_write(log_file, content=""):
    log_file.write(content)
    log_file.flush()
    print(content.strip())
