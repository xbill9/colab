# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
# ---

# %% [markdown]
# # Drafters and QAT: Gemma 4 E2B, nine ways, on llama.cpp and a Colab TPU
#
# **Author:** William McLean, Google Developer Expert
#
# Three versions of Gemma 4 E2B, each served alone, with Google's own drafter, and with a repacked QAT
# drafter. Every run uses the same `llama-server` on one Colab TPU v5e chip, the same flags and the same prompts.
#
# | | no drafter | Google's drafter, unmodified | repacked QAT drafter |
# | --- | --- | --- | --- |
# | **Stream 1: stock QAT**, Google's file, unmodified | 1a (the baseline) | 1b, QAT drafter | 1c |
# | **Stream 2: repacked QAT** | 2a | 2b, QAT drafter | 2c |
# | **Stream 3: plain E2B**, no QAT | 3a | 3b, standard drafter | 3c |
#
# QAT is quantization-aware training: the model is trained so that its weights survive being stored at 4 bits.
#
# | File | Source | Size |
# | --- | --- | --- |
# | stock QAT model | [`google/gemma-4-E2B-it-qat-q4_0-gguf`](https://huggingface.co/google/gemma-4-E2B-it-qat-q4_0-gguf) | 3.35 GB |
# | stock QAT drafter | Google's `gemma-4-E2B-it-qat-q4_0-unquantized-assistant` as bf16, converted by [Unsloth](https://huggingface.co/unsloth/gemma-4-E2B-it-qat-GGUF); Google publishes no GGUF. Its 23 weight matrices are byte-identical to Google's | 170 MB |
# | repacked model | the same QAT model with every weight matrix as exact Q4_0, [`xbill9/gemma-4-E2B-it-qat-q4_0-exact-gguf`](https://huggingface.co/xbill9/gemma-4-E2B-it-qat-q4_0-exact-gguf) | 2.62 GB |
# | repacked drafter | the same QAT drafter as exact Q4_0, [`xbill9/gemma-4-E2B-it-qat-assistant-q4_0-exact-gguf`](https://huggingface.co/xbill9/gemma-4-E2B-it-qat-assistant-q4_0-exact-gguf) | 59 MB |
# | plain model | `google/gemma-4-E2B-it` as bf16, [`ggml-org/gemma-4-E2B-it-GGUF`](https://huggingface.co/ggml-org/gemma-4-E2B-it-GGUF) | 9.31 GB |
# | plain drafter | `google/gemma-4-E2B-it-assistant` as bf16, same repo | 170 MB |
#
# **How a drafter works.** The drafter is a 4-layer model that guesses the next tokens cheaply. The main model
# checks all the guesses in one step and keeps the ones it agrees with. The more it keeps, the faster the reply.
#
# **What the TPU does with the weights.** [`ggml-tpu`](https://github.com/xbill9/ggml-tpu), an unofficial
# llama.cpp backend, expands Q4_0 weights to bf16 on the chip. It has no support for Q6_K, the format of the two
# embedding tables in Google's QAT file, so in stream 1 llama.cpp runs the steps that read those tables on the
# host CPU. One of them scores the whole vocabulary for every token. The repack stores both tables as Q4_0.
#
# **Before you start.** Runtime, then Change runtime type, then **v5e-1 TPU**. Then Runtime, Run all. Every
# download is public; no token is needed.

# %% [markdown]
# ## 1. Set up
#
# llama.cpp and the TPU backend come as one prebuilt tarball, so nothing compiles C++ here.

# %%
# Setup: the prebuilt llama-server and TPU backend, and libtpu
import glob
import hashlib
import importlib.util
import json
import os
import pathlib
import socket
import statistics
import subprocess
import sys
import tarfile
import time
import urllib.request

WORK = pathlib.Path("/content" if os.path.isdir("/content") else os.path.expanduser("~/llamacpp-tpu"))
WORK.mkdir(parents=True, exist_ok=True)

RELEASE = "ggml-tpu-98107ca-llama.cpp-7182ef71e-linux-x86_64"
RELEASE_URL = f"https://github.com/xbill9/ggml-tpu/releases/download/v0.2.0/{RELEASE}.tar.gz"
RELEASE_SHA256 = "76c9a4248c6e7ec933915c68e1f4a0e3bdeb5bd43cbb37a8820fdd34801489fb"

tarball = WORK / f"{RELEASE}.tar.gz"
urllib.request.urlretrieve(RELEASE_URL, tarball)
if hashlib.sha256(tarball.read_bytes()).hexdigest() != RELEASE_SHA256:
    raise RuntimeError(f"{tarball.name}: SHA-256 does not match the release")
with tarfile.open(tarball) as tf:
    tf.extractall(WORK, filter="data")
BIN = WORK / RELEASE
print((BIN / "VERSION").read_text())

# libtpu ships with JAX on Colab TPU runtimes; install it only if it is missing
if importlib.util.find_spec("libtpu") is None:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "libtpu"], check=True)
    importlib.invalidate_caches()
libtpu_dir = os.path.dirname(importlib.util.find_spec("libtpu").origin)
LIBTPU = next(iter(glob.glob(os.path.join(libtpu_dir, "**", "libtpu.so"), recursive=True)), None)
if LIBTPU is None:
    raise RuntimeError("libtpu.so not found: is this a TPU runtime? Runtime > Change runtime type > v5e-1 TPU")
print(f"libtpu.so: {LIBTPU}")

# Stop here, before the downloads, if this runtime has no TPU
check = subprocess.run(
    [str(BIN / "llama-server"), "--list-devices"],
    env=dict(os.environ, GGML_BACKEND_PATH=str(BIN / "libggml-tpu.so"), GGML_TPU_LIBTPU=LIBTPU),
    capture_output=True,
    text=True,
    timeout=180,
)
if "ggml-tpu: no device" in check.stdout + check.stderr:
    raise RuntimeError("This runtime has no TPU. Runtime > Change runtime type > v5e-1 TPU, then Runtime > Run all")

# %% [markdown]
# ## 2. Download the six files
#
# One at a time, so each time belongs to one file.

# %%
# Download: three models and three drafters, each pinned to a revision
from huggingface_hub import hf_hub_download

PLAIN_REPO, PLAIN_REV = "ggml-org/gemma-4-E2B-it-GGUF", "2a8538c2e2d4687953a86c422c7c623cfd022880"
FILES = {
    "stock model": (
        "google/gemma-4-E2B-it-qat-q4_0-gguf",
        "gemma-4-E2B_q4_0-it.gguf",
        "675cff42a74c774d6cb76f76d8eacb49b48c9b93",
    ),
    "stock drafter": (
        "unsloth/gemma-4-E2B-it-qat-GGUF",
        "MTP/mtp-gemma-4-E2B-it-BF16.gguf",
        "66a399f68ddd113b06dff02fca9523e55465d11d",
    ),
    "repack model": (
        "xbill9/gemma-4-E2B-it-qat-q4_0-exact-gguf",
        "gemma-4-E2B-it-q4_0-exact.gguf",
        "74b2c92c8f7f84d3d9c39e8026f6a28f62788255",
    ),
    "repack drafter": (
        "xbill9/gemma-4-E2B-it-qat-assistant-q4_0-exact-gguf",
        "gemma-4-E2B-it-qat-assistant-q4_0-exact.gguf",
        "6188294ee6f23cedadd98013fa664b3e1ba7159f",
    ),
    "plain model": (PLAIN_REPO, "gemma-4-E2B-it-BF16.gguf", PLAIN_REV),
    "plain drafter": (PLAIN_REPO, "mtp-gemma-4-E2B-it-BF16.gguf", PLAIN_REV),
}
PATHS = {}
for name, (repo, file, rev) in FILES.items():
    t0 = time.perf_counter()
    PATHS[name] = hf_hub_download(repo, file, revision=rev, token=False)
    print(f"{name:15s} {os.path.getsize(PATHS[name]) / 1e9:5.2f} GB in {time.perf_counter() - t0:5.1f} s")

# %% [markdown]
# ## 3. The test
#
# Each run starts a fresh `llama-server`, sends two warm-up requests, then six prompts three times each:
# 256 tokens at most, temperature 0, thinking off, prompt cache off. The speed is the server's own decode rate.
#
# * `LLAMA_KV_FULL=1` and `-ub 3` keep the TPU program shapes fixed: a step carries one, two or three tokens. Three
#   is one confirmed token plus two drafted ones. The runs without a drafter use the same flags.
# * `DRAFT_TOKENS = 2` drafts two tokens per step. To try another value, change it, then rerun this cell and the
#   runs below.

# %%
# The test: start a server, warm it up, time six prompts
DRAFT_TOKENS = 2
MAX_TOKENS = 256
REPEATS = 3
PORT = 8000
DEVICE_ARGS = ["-dev", "TPU0", "-ngl", "99"]
DRAFT_DEVICE_ARGS = ["-devd", "TPU0", "-ngld", "all"]
PROMPTS = {
    "code": "Write a Python function that checks whether a number is prime, with a docstring and two doctests.",
    "chat": "I just moved to a new city and feel a bit lonely. Any advice?",
    "story": "Write a short story about a lighthouse keeper who finds a message in a bottle.",
    "explain": "Explain how a refrigerator works to a ten-year-old.",
    "facts": "List the planets of the solar system with one fact about each.",
    "summary": "Summarize the causes of the French Revolution in one paragraph.",
}
RESULTS = {}


def stop_server():
    """Only one process can hold the TPU, so the previous server goes first."""
    proc = globals().get("server")
    if proc is not None and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def ask(prompt, max_tokens):
    body = {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "cache_prompt": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    url = f"http://127.0.0.1:{PORT}/v1/chat/completions"
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=240))


def run(label, model, drafter=None):
    global server
    stop_server()
    with socket.socket() as sock:
        if sock.connect_ex(("127.0.0.1", PORT)) == 0:
            raise RuntimeError(f"port {PORT} is already in use; Runtime, then Restart session, then run all")
    cmd = [str(BIN / "llama-server"), "-m", PATHS[f"{model} model"], *DEVICE_ARGS, "-fa", "off"]
    cmd += ["-c", "8192", "-ub", str(DRAFT_TOKENS + 1), "--parallel", "1", "--jinja", "--no-webui"]
    cmd += ["--host", "127.0.0.1", "--port", str(PORT)]
    if drafter:
        cmd += ["-md", PATHS[f"{drafter} drafter"], *DRAFT_DEVICE_ARGS]
        cmd += ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(DRAFT_TOKENS)]
    env = dict(
        os.environ,
        GGML_BACKEND_PATH=str(BIN / "libggml-tpu.so"),
        GGML_TPU_LIBTPU=LIBTPU,
        GGML_TPU_PRECISION="DEFAULT",
        LLAMA_KV_FULL="1",
    )
    log = WORK / f"llama-server-{label}.log"
    t0 = time.perf_counter()
    with open(log, "w") as f:
        server = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=f)
    while True:
        try:
            if urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2).status == 200:
                break
        except OSError:
            pass
        if server.poll() is not None:
            raise RuntimeError(f"llama-server exited:\n{log.read_text()[-3000:]}")
        if time.perf_counter() - t0 > 200:
            raise RuntimeError(f"llama-server not ready after 200 s:\n{log.read_text()[-3000:]}")
        time.sleep(0.2)
    ready = time.perf_counter() - t0
    for prompt in ("Hello", "Count from one to twenty in words."):
        ask(prompt, 64)
    warm = time.perf_counter() - t0

    rows = {}
    for name, prompt in PROMPTS.items():
        replies = [ask(prompt, MAX_TOKENS) for _ in range(REPEATS)]
        timings = [r["timings"] for r in replies]
        rates = [t["predicted_per_second"] for t in timings]
        rows[name] = {
            "tok_s": statistics.median(rates),
            "min": min(rates),
            "max": max(rates),
            "tokens": timings[0]["predicted_n"],
            "drafted": sum(t.get("draft_n", 0) for t in timings),
            "accepted": sum(t.get("draft_n_accepted", 0) for t in timings),
            "text": replies[0]["choices"][0]["message"]["content"],
        }
    if drafter and not sum(r["drafted"] for r in rows.values()):
        raise RuntimeError(f"run {label}: the server never drafted a token; see {log}")
    files = [PATHS[f"{model} model"]] + ([PATHS[f"{drafter} drafter"]] if drafter else [])
    RESULTS[label] = {
        "model": model,
        "drafter": drafter or "none",
        "draft_tokens": DRAFT_TOKENS if drafter else 0,
        "gb": sum(os.path.getsize(p) for p in files) / 1e9,
        "ready_s": ready,
        "warm_s": warm,
        "tok_s": statistics.geometric_mean(r["tok_s"] for r in rows.values()),
        "prompts": rows,
    }
    (WORK / "drafters-qat-results.json").write_text(json.dumps(RESULTS, indent=1))
    print(f"Run {label}: {model} model, drafter: {drafter or 'none'}")
    print(f"server ready in {ready:.1f} s, warmed up at {warm:.1f} s\n")
    print(f"{'prompt':8s} {'tokens/s':>8s} {'min':>6s} {'max':>6s} {'tokens':>6s} {'drafts kept':>12s}")
    for name, r in rows.items():
        kept = f"{r['accepted'] / r['drafted']:.0%}" if r["drafted"] else "-"
        print(f"{name:8s} {r['tok_s']:8.1f} {r['min']:6.1f} {r['max']:6.1f} {r['tokens']:6d} {kept:>12s}")
    print(f"\ngeometric mean: {RESULTS[label]['tok_s']:.1f} tokens/s")


print("ready")

# %% [markdown]
# ## 4. Stream 1: the stock QAT model
#
# ### Run 1a: stock model, no drafter

# %%
# Run 1a: stock model, no drafter
run("1a", "stock")

# %% [markdown]
# ### Run 1b: stock model, stock QAT drafter

# %%
# Run 1b: stock model, stock QAT drafter
run("1b", "stock", "stock")

# %% [markdown]
# ### Run 1c: stock model, repacked QAT drafter

# %%
# Run 1c: stock model, repacked QAT drafter
run("1c", "stock", "repack")

# %% [markdown]
# ## 5. Stream 2: the repacked QAT model
#
# ### Run 2a: repack model, no drafter

# %%
# Run 2a: repack model, no drafter
run("2a", "repack")

# %% [markdown]
# ### Run 2b: repack model, stock QAT drafter

# %%
# Run 2b: repack model, stock QAT drafter
run("2b", "repack", "stock")

# %% [markdown]
# ### Run 2c: repack model, repacked QAT drafter

# %%
# Run 2c: repack model, repacked QAT drafter
run("2c", "repack", "repack")

# %% [markdown]
# ## 6. Stream 3: the plain model, no QAT
#
# ### Run 3a: plain model, no drafter

# %%
# Run 3a: plain model, no drafter
run("3a", "plain")

# %% [markdown]
# ### Run 3b: plain model, standard drafter

# %%
# Run 3b: plain model, standard drafter
run("3b", "plain", "plain")

# %% [markdown]
# ### Run 3c: plain model, repacked QAT drafter
#
# This drafter was trained for the QAT model, so the pair is mismatched.

# %%
# Run 3c: plain model, repacked QAT drafter
run("3c", "plain", "repack")

# %% [markdown]
# ## 7. Side by side
#
# * **vs no drafter** compares with run a of the same stream; **vs 1a** compares with the baseline.
# * **drafts kept** is the share of drafted tokens the model accepted.
# * **same replies** counts the prompts whose reply is identical, character for character, to the same model
#   without a drafter.

# %%
# Side by side: every figure is computed from the runs above
stop_server()
ALONE = {r["model"]: r for r in RESULTS.values() if r["drafter"] == "none"}

print(f"{'run':3s} {'model':7s} {'drafter':8s} {'files GB':>8s} {'ready s':>8s} {'tokens/s':>9s} "
      f"{'vs no drafter':>14s} {'vs 1a':>9s} {'drafts kept':>12s} {'same replies':>13s}")  # fmt: skip
for label, r in sorted(RESULTS.items()):
    alone = ALONE.get(r["model"])
    rows = r["prompts"]
    drafted = sum(p["drafted"] for p in rows.values())
    vs_alone = same = kept = vs_base = "-"
    if drafted:
        kept = f"{sum(p['accepted'] for p in rows.values()) / drafted:.1%}"
        if alone:
            vs_alone = f"{r['tok_s'] / alone['tok_s']:.2f}x"
            same = f"{sum(rows[n]['text'] == alone['prompts'][n]['text'] for n in rows)} of {len(rows)}"
    if "1a" in RESULTS:
        vs_base = f"{r['tok_s'] / RESULTS['1a']['tok_s']:.2f}x"
    print(f"{label:3s} {r['model']:7s} {r['drafter']:8s} {r['gb']:8.2f} {r['ready_s']:8.1f} {r['tok_s']:9.1f} "
          f"{vs_alone:>14s} {vs_base:>9s} {kept:>12s} {same:>13s}")  # fmt: skip

print(f"\ntokens/s by prompt\n{'run':3s} " + " ".join(f"{n:>8s}" for n in PROMPTS))
for label, r in sorted(RESULTS.items()):
    print(f"{label:3s} " + " ".join(f"{r['prompts'][n]['tok_s']:8.1f}" for n in PROMPTS))
print(f"\nraw results: {WORK / 'drafters-qat-results.json'}")

# %% [markdown]
# When you are done, disconnect the runtime (Runtime, then Disconnect and delete runtime) so it stops using
# compute units.
