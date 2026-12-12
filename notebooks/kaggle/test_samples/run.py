"""Kaggle (2x T4): 4 sampled answers per WebLoc-Bench test string, the candidates for checker-guided
best-of-N (pipeline/evaluate/eval_bestofn.py). Output: /kaggle/working/s0, s1, one shard per GPU."""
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

EXTRA = {"TEST_ONLY": "1"}

subprocess.run([sys.executable, "-m", "pipeline.rollouts.make_rollout_set"], check=True)
procs = []
for k in range(GPUS):  # one process per T4, each takes every GPUS-th row
    env = {**os.environ, **EXTRA, "OUT_DIR": f"/kaggle/working/s{k}", "SHARD": f"{k}/{GPUS}", "CUDA_VISIBLE_DEVICES": str(k)}
    procs.append(subprocess.Popen([sys.executable, "pipeline/rollouts/rollout_gpu.py"], env=env))
    time.sleep(60)  # stagger model loading
for p in procs:
    p.wait()
for k in range(GPUS):
    print(f"--- s{k} ---")
    print(open(f"/kaggle/working/s{k}/log.txt").read()[-1500:], flush=True)
# Merge the shards: cat /kaggle/working/s*/rollouts.jsonl > rollouts.jsonl
