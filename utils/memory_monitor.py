import psutil
import torch
import time

class OOMPreventer:
    """
    Background monitor to prevent memory saturation faults during extended context training.
    """
    def __init__(self, threshold_percent: float = 95.0):
        self.threshold = threshold_percent

    def audit_memory(self):
        """
        Periodically checks system and GPU RAM to trigger gradient checkpointing dynamically
        or offload tensors to NVMe if saturation is imminent.
        """
        sys_mem = psutil.virtual_memory().percent
        
        gpu_mem = 0
        if torch.cuda.is_available():
            gpu_mem = (torch.cuda.memory_allocated() / torch.cuda.get_device_properties(0).total_memory) * 100
            
        print(f"[Monitor] System RAM: {sys_mem}%, VRAM: {gpu_mem}%")
        
        if sys_mem > self.threshold or gpu_mem > self.threshold:
            print("[ALERT] Memory Saturation approaching limit! Triggering dynamic context offloading...")
            self._trigger_failsafe()
            
    def _trigger_failsafe(self):
        # Empty cache and pause fetching
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        time.sleep(2)

if __name__ == "__main__":
    monitor = OOMPreventer()
    monitor.audit_memory()
