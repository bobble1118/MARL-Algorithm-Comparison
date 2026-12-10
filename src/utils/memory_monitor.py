import torch
import numpy as np
import psutil
import os


class MemoryMonitor:
    def __init__(self, agent_manager):
        self.manager = agent_manager

    # =========================
    # 🔹 系統記憶體
    # =========================
    def get_system_memory(self):
        process = psutil.Process(os.getpid())

        cpu_mem = process.memory_info().rss / 1024 / 1024  # MB

        if torch.cuda.is_available():
            gpu_alloc = torch.cuda.memory_allocated(self.manager.device) / 1024 / 1024
            gpu_reserved = torch.cuda.memory_reserved(self.manager.device) / 1024 / 1024
        else:
            gpu_alloc, gpu_reserved = 0, 0

        return cpu_mem, gpu_alloc, gpu_reserved

    # =========================
    # 🔹 Model 大小
    # =========================
    def get_model_size(self):
        total_params = 0

        for agent in self.manager.agents:
            total_params += sum(p.numel() for p in agent.online_network.parameters())
            total_params += sum(p.numel() for p in agent.target_network.parameters())

        size_mb = total_params * 4 / 1024 / 1024  # float32 = 4 bytes
        return size_mb


    # =========================
    # 🔹 CAP: C-table 大小
    # =========================
    def get_c_table_size(self):
        table1 = self.manager.C_table
        table2 = self.manager.Nu_table

        num_entries1 = len(table1)
        num_entries2 = len(table2)
        num_entries = num_entries1 + num_entries2
        

        # 粗略估算 memory
        approx_bytes = 0
        for k, v in table1.items():
            approx_bytes += (
                np.array(k[0]).nbytes +  # joint state
                np.array(k[1]).nbytes +  # joint action
                8  # float value
            )
        for k, v in table2.items():
            approx_bytes += (
                np.array(k[0]).nbytes +  
                np.array(k[1]).nbytes +  
                8  
            )

        size_mb = approx_bytes / 1024 / 1024

        return num_entries, size_mb

    # =========================
    # 🔹 總結輸出
    # =========================
    def report(self):
        cpu, gpu_alloc, gpu_reserved = self.get_system_memory()
        model_size = self.get_model_size()
        c_entries, c_size = self.get_c_table_size()

        print("\n========= Memory Report =========")
        print(f"CPU Memory        : {cpu:.2f} MB")
        print(f"GPU Allocated     : {gpu_alloc:.2f} MB")
        print(f"GPU Reserved      : {gpu_reserved:.2f} MB")
        print("--------------------------------")
        print(f"Model Size        : {model_size:.2f} MB")
        print("--------------------------------")
        print(f"C-table entries   : {c_entries}")
        print(f"C-table size      : {c_size:.2f} MB")
        print("================================\n")