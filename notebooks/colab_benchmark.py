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

# %% 7. Stop the server and copy everything one last time
server.terminate()
server.wait()
log.close()
if DRIVE_DIR:
    shutil.copytree("results", DRIVE_DIR, dirs_exist_ok=True)
print("done: commit results/ from Drive (or the Kaggle output) on a branch and open a PR")
