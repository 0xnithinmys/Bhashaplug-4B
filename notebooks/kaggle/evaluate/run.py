"""Kaggle (T4): evaluate a released BhashaPlug-4B adapter on WebLoc-Bench (greedy, adapter alone).
ROUND=4 (default, repo root) or ROUND=2 (round2/ folder).
Output: /kaggle/working/bhashaplug-dpo<ROUND>.jsonl and .log."""
import os, subprocess, sys, time

REPO = "https://github.com/0xnithinmys/Bhashaplug-4B"
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "vllm", "peft", "sacrebleu"], check=False)
if not os.path.exists("/kaggle/working/repo"):
    subprocess.run(["git", "clone", "--depth", "1", REPO, "/kaggle/working/repo"], check=True)
os.chdir("/kaggle/working/repo")

# Kaggle images lack the libcuda.so dev symlink; FlashInfer's JIT link step needs it ("cannot find -lcuda").
import glob  # noqa: E402
libs = sorted(glob.glob("/usr/local/nvidia/lib64/libcuda.so*") + glob.glob("/usr/lib/x86_64-linux-gnu/libcuda.so*")
              + glob.glob("/usr/lib64/libcuda.so*"))
if not libs:
    libs = [l.split("=>")[-1].strip() for l in subprocess.run(["ldconfig", "-p"], capture_output=True, text=True).stdout.splitlines()
            if "libcuda.so" in l]
os.makedirs("/tmp/cudalink", exist_ok=True)
if libs and not os.path.exists("/tmp/cudalink/libcuda.so"):
    os.symlink(libs[0], "/tmp/cudalink/libcuda.so")
os.environ["LIBRARY_PATH"] = "/tmp/cudalink:" + os.environ.get("LIBRARY_PATH", "")
GPUS = max(1, subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.count("GPU "))

from huggingface_hub import snapshot_download  # noqa: E402

ROUND = os.environ.get("ROUND", "4")
sub = "" if ROUND == "4" else f"round{ROUND}/"
local = snapshot_download("Nithin9585/BhashaPlug-4B", allow_patterns=[f"{sub}adapter_*"], local_dir="/kaggle/working/adapter")
adapter = os.path.join(local, sub)
NAME = f"bhashaplug-dpo{ROUND}"
env = {**os.environ, "ADAPTER": adapter, "NAME": NAME, "OUT_DIR": "/kaggle/working", "CUDA_VISIBLE_DEVICES": "0"}
subprocess.run([sys.executable, "pipeline/evaluate/eval_adapter_gpu.py"], env=env, check=True)
print(open(f"/kaggle/working/{NAME}.log").read(), flush=True)
