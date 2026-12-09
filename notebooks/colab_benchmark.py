# %% [markdown]
# # Folio official benchmark run (Colab or Kaggle, one T4)
#
# Follows `docs/benchmarking.md`. Open this file in Colab as a notebook with
# `jupytext --to ipynb notebooks/colab_benchmark.py`, set a T4 runtime, and run every cell.
# Results are copied to Google Drive after each rate, so a disconnect loses at most one rate:
# rerun the notebook and `--skip-existing` picks up where it stopped.

# %% Parameters: the only cell you edit
COMMIT = "main"  # the tag or commit to measure, e.g. "v0.6"
SERVER_FLAGS = "--device cuda --runner batched --scheduler continuous --max-num-seqs 16"
RATES = "0.5,1,2,4"
N, REPEATS, TAG = 200, 3, "continuous-t4"
DRIVE_DIR = "/content/drive/MyDrive/folio-results"
PROGRESSION = False  # True: the five-variant progression (cell 10), about 1.5 hours on a T4
POLICIES = False  # True: FCFS vs SJF sweeps (cell 11), about 1 hour on a T4
MEMCAP = False  # True: also run the memory-cap experiment (cell 8), about 1 hour on a T4
ENERGY = False  # True: GPU energy, FP16 vs INT8 KV at four loads (cell 12), about 1 hour
MEMCAP_CAPS, MEMCAP_TOKENS = ["1.5GiB", "2GiB", "3GiB"], (512, 512)  # (prompt, output)

# %% 1. Check the GPU: official runs need a T4
import os
import shutil
import subprocess
import sys
import time
import urllib.request


def sh(cmd: str) -> str:
    """Run a shell command, fail loudly, return its output."""
    out = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(f"{cmd}\n{out.stdout}\n{out.stderr}")
    return out.stdout


gpu = sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader")
print(gpu)
assert "T4" in gpu, f"official runs need a T4, got: {gpu}"

# %% 2. Get the code at COMMIT and install it
if not os.path.exists("folio"):
    sh("git clone https://github.com/sdukea/folio")
os.chdir("folio")
sh(f"git fetch --tags && git checkout {COMMIT}")
sh(f"{sys.executable} -m pip install -q -e .")
print(sh("git log -1 --oneline"))

# %% 3. Model weights and datasets
sh("bash scripts/download_data.sh --model")  # datasets, tokenizer and the weights
sh(f"{sys.executable} scripts/preprocess_data.py")

# %% 4. Start the server in the background and wait until it answers
log = open("results/server.log", "w")  # copied with the results, for debugging
server = subprocess.Popen(
    [sys.executable, "-m", "folio.server", *SERVER_FLAGS.split()], stdout=log, stderr=log
)
for _ in range(180):
    try:
        urllib.request.urlopen("http://localhost:8000/health", timeout=2)
        break
    except OSError:
        time.sleep(1)
else:
    raise RuntimeError("the server didn't start: see results/server.log")
print(urllib.request.urlopen("http://localhost:8000/v1/engine/config").read().decode())

# %% 5. Mount Drive, then sweep (resumable) and copy the results after every repeat
try:
    from google.colab import drive

    drive.mount("/content/drive")
except ImportError:  # Kaggle: download the results folder from the output tab instead
    DRIVE_DIR = None

for r in range(1, REPEATS + 1):
    sh(
        f"{sys.executable} -m folio.bench.sweep --tag {TAG}-r{r} --rates {RATES} --n {N}"
        " --skip-existing"
    )
    if DRIVE_DIR:
        shutil.copytree("results", DRIVE_DIR, dirs_exist_ok=True)

# %% 6. Record the GPU state and the server's memory next to the results
with open(f"results/{TAG}-nvidia-smi.txt", "w") as f:
    f.write(sh("nvidia-smi"))
with open(f"results/{TAG}-memory.json", "w") as f:
    f.write(urllib.request.urlopen("http://localhost:8000/v1/engine/memory").read().decode())

# %% 7. Stop the server
server.terminate()
server.wait()
log.close()

# %% 8. Memory-cap experiment: a fresh server per (cap, mode), so no state carries over
if MEMCAP:
    import json

    from folio.bench.memcap import predict_max_users

    for cap in MEMCAP_CAPS:
        for mode in ("paged", "reserved"):
            flags = (
                f"--device cuda --runner paged --memory {cap} --kv-mode {mode}"
                " --max-model-len 2048 --watermark 0 --max-num-seqs 256"
            )
            with open(f"results/server-{cap}-{mode}.log", "w") as mlog:
                srv = subprocess.Popen(
                    [sys.executable, "-m", "folio.server", *flags.split()],
                    stdout=mlog,
                    stderr=mlog,
                )
                for _ in range(180):  # wait until it answers, as in cell 4
                    try:
                        urllib.request.urlopen("http://localhost:8000/health", timeout=2)
                        break
                    except OSError:
                        time.sleep(1)
                config = json.load(urllib.request.urlopen("http://localhost:8000/v1/engine/config"))
                blocks = config["memory"]["num_blocks"]
                predicted = predict_max_users(blocks, sum(MEMCAP_TOKENS), mode, 2048)
                p, o = MEMCAP_TOKENS
                out = f"results/memcap/{cap}-{mode}"
                print(sh(
                    f"{sys.executable} -m folio.bench.memcap --predicted {predicted}"
                    f" --prompt-tokens {p} --output-tokens {o} --out-dir {out}"
                ))  # fmt: skip
                srv.terminate()
                srv.wait()
            if DRIVE_DIR:
                shutil.copytree("results", DRIVE_DIR, dirs_exist_ok=True)

# %% 10. Progression: each stage of the project, same workload, 3 repeats each
PROGRESSION_FLAGS = {  # variant -> server flags; the results land in results/progression-t4/
    "nocache": "--runner nocache --scheduler fifo",
    "cached": "--runner cached --scheduler fifo",
    "static": "--runner batched --scheduler static --max-num-seqs 16",
    "continuous": "--runner batched --scheduler continuous --max-num-seqs 16",
    "paged": "--runner paged --memory 2GiB --max-num-seqs 16",
}
if PROGRESSION:
    for variant, flags in PROGRESSION_FLAGS.items():
        with open(f"results/server-{variant}.log", "w") as plog:
            srv = subprocess.Popen(
                [sys.executable, "-m", "folio.server", "--device", "cuda", *flags.split()],
                stdout=plog,
                stderr=plog,
            )
            for _ in range(180):
                try:
                    urllib.request.urlopen("http://localhost:8000/health", timeout=2)
                    break
                except OSError:
                    time.sleep(1)
            print(sh(
                f"{sys.executable} -m folio.bench.run --name {variant} --n {N} --rate 1"
                " --repeats 3 --out-dir results/progression-t4"
            ))  # fmt: skip
            srv.terminate()
            srv.wait()
        if DRIVE_DIR:
            shutil.copytree("results", DRIVE_DIR, dirs_exist_ok=True)
    print(sh(f"{sys.executable} -m folio.bench.table --readme README.md"))

# %% 11. Queue policies: the same sweep with FCFS and with SJF, judged against a TTFT SLO
if POLICIES:
    for policy in ("fcfs", "sjf"):
        flags = f"--device cuda --runner paged --memory 2GiB --queue-policy {policy}"
        with open(f"results/server-{policy}.log", "w") as qlog:
            srv = subprocess.Popen(
                [sys.executable, "-m", "folio.server", *flags.split()], stdout=qlog, stderr=qlog
            )
            for _ in range(180):
                try:
                    urllib.request.urlopen("http://localhost:8000/health", timeout=2)
                    break
                except OSError:
                    time.sleep(1)
            print(sh(
                f"{sys.executable} -m folio.bench.sweep --tag {policy}-t4 --rates {RATES} --n {N}"
                " --ttft-slo 1.0 --tpot-slo 0.1"
            ))  # fmt: skip
            srv.terminate()
            srv.wait()
    print(sh(
        f"{sys.executable} -m folio.bench.policy_sim --from-sweeps fcfs=results/sweep-fcfs-t4"
        " sjf=results/sweep-sjf-t4 --out results/policies-t4.json"
    ))  # fmt: skip

# %% 12. Energy: tokens per joule with an FP16 and an INT8 KV cache, at four loads
if ENERGY:
    print(sh(f"{sys.executable} -m pip install -q nvidia-ml-py"))  # the [energy] extra
    for variant, kv in (("fp16", "auto"), ("int8", "int8")):
        flags = f"--device cuda --runner paged --memory 2GiB --kv-dtype {kv}"
        with open(f"results/server-energy-{variant}.log", "w") as elog:
            srv = subprocess.Popen(
                [sys.executable, "-m", "folio.server", *flags.split()], stdout=elog, stderr=elog
            )
            for _ in range(180):
                try:
                    urllib.request.urlopen("http://localhost:8000/health", timeout=2)
                    break
                except OSError:
                    time.sleep(1)
            for rate in ("0.5", "1", "2", "4"):
                print(sh(
                    f"{sys.executable} -m folio.bench.run --name {variant}-rate{rate} --n {N}"
                    f" --rate {rate} --repeats 3 --energy --out-dir results/energy-t4"
                ))  # fmt: skip
            srv.terminate()
            srv.wait()
        if DRIVE_DIR:
            shutil.copytree("results", DRIVE_DIR, dirs_exist_ok=True)

# %% 13. Copy everything one last time
if DRIVE_DIR:
    shutil.copytree("results", DRIVE_DIR, dirs_exist_ok=True)
print("done: commit results/ from Drive (or the Kaggle output) on a branch and open a PR")
