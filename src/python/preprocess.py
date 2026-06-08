import cv2
import numpy as np
import os
import time
import image_processing

TARGET_SIZE = 1024  # 128 / 256 / 512 / 1024

base_dir = os.path.dirname(__file__)
data_dir = os.path.join(base_dir, "..", "sample_data")
result_dir = os.path.join(base_dir, "..", "result")

cpu_dir = os.path.join(result_dir, "cpu")
gpu_dir = os.path.join(result_dir, "gpu")
os.makedirs(cpu_dir, exist_ok=True)
os.makedirs(gpu_dir, exist_ok=True)

image_files = [f for f in os.listdir(data_dir) if f.lower().endswith((".jpg", ".png", ".jpeg"))]

cpu_times = []
gpu_times = []

print(f"Found {len(image_files)} images\n")

for name in image_files:
    path = os.path.join(data_dir, name)
    img = cv2.imread(path)

    if img is None:
        print(f"[SKIP] {name}")
        continue

    img = np.ascontiguousarray(img, dtype=np.uint8)

    start = time.perf_counter()
    cpu_result = image_processing.process_cpu(img,TARGET_SIZE)
    cpu_time = time.perf_counter() - start
    cpu_times.append(cpu_time)

    cv2.imwrite(os.path.join(cpu_dir, name), cpu_result)

    start = time.perf_counter()
    gpu_result = image_processing.process_image(img,TARGET_SIZE)
    gpu_time = time.perf_counter() - start
    gpu_times.append(gpu_time)

    cv2.imwrite(os.path.join(gpu_dir, name), gpu_result)

    print(f"{name} | CPU: {cpu_time:.4f}s | GPU: {gpu_time:.4f}s")

print("\n===== BENCHMARK SUMMARY =====")
print(f"Avg CPU time: {sum(cpu_times)/len(cpu_times):.4f}s")
print(f"Avg GPU time: {sum(gpu_times)/len(gpu_times):.4f}s")

speedup = (sum(cpu_times)/len(cpu_times)) / (sum(gpu_times)/len(gpu_times))
print(f"Speedup (CPU/GPU): {speedup:.2f}x")