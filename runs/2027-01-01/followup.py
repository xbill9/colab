"""Follow-up measurements with the drafters notebook's own cells: host facts, libtpu versions, thread counts, GSM8K.
Runs on Colab (/content exists) and on a Cloud TPU VM container. Results: gaps.json, also printed after each step."""
import glob, importlib.metadata as md, json, os, platform, re, subprocess, sys, threading, time, urllib.request, zipfile
CELLS = json.loads('["# Setup: the prebuilt llama-server and TPU backend, and libtpu\\nimport glob\\nimport hashlib\\nimport importlib.util\\nimport json\\nimport os\\nimport pathlib\\nimport socket\\nimport statistics\\nimport subprocess\\nimport sys\\nimport tarfile\\nimport time\\nimport urllib.request\\n\\nWORK = pathlib.Path(\\"/content\\" if os.path.isdir(\\"/content\\") else os.path.expanduser(\\"~/llamacpp-tpu\\"))\\nWORK.mkdir(parents=True, exist_ok=True)\\n\\nRELEASE = \\"ggml-tpu-98107ca-llama.cpp-7182ef71e-linux-x86_64\\"\\nRELEASE_URL = f\\"https://github.com/xbill9/ggml-tpu/releases/download/v0.2.0/{RELEASE}.tar.gz\\"\\nRELEASE_SHA256 = \\"76c9a4248c6e7ec933915c68e1f4a0e3bdeb5bd43cbb37a8820fdd34801489fb\\"\\n\\ntarball = WORK / f\\"{RELEASE}.tar.gz\\"\\nurllib.request.urlretrieve(RELEASE_URL, tarball)\\nif hashlib.sha256(tarball.read_bytes()).hexdigest() != RELEASE_SHA256:\\n    raise RuntimeError(f\\"{tarball.name}: SHA-256 does not match the release\\")\\nwith tarfile.open(tarball) as tf:\\n    tf.extractall(WORK, filter=\\"data\\")\\nBIN = WORK / RELEASE\\nprint((BIN / \\"VERSION\\").read_text())\\n\\n# libtpu ships with JAX on Colab TPU runtimes; install it only if it is missing\\nif importlib.util.find_spec(\\"libtpu\\") is None:\\n    subprocess.run([sys.executable, \\"-m\\", \\"pip\\", \\"install\\", \\"-q\\", \\"libtpu\\"], check=True)\\n    importlib.invalidate_caches()\\nlibtpu_dir = os.path.dirname(importlib.util.find_spec(\\"libtpu\\").origin)\\nLIBTPU = next(iter(glob.glob(os.path.join(libtpu_dir, \\"**\\", \\"libtpu.so\\"), recursive=True)), None)\\nif LIBTPU is None:\\n    raise RuntimeError(\\"libtpu.so not found: is this a TPU runtime? Runtime > Change runtime type > v5e-1 TPU\\")\\nprint(f\\"libtpu.so: {LIBTPU}\\")\\n\\n# Stop here, before the downloads, if this runtime has no TPU\\ncheck = subprocess.run(\\n    [str(BIN / \\"llama-server\\"), \\"--list-devices\\"],\\n    env=dict(os.environ, GGML_BACKEND_PATH=str(BIN / \\"libggml-tpu.so\\"), GGML_TPU_LIBTPU=LIBTPU),\\n    capture_output=True,\\n    text=True,\\n    timeout=180,\\n)\\nif \\"ggml-tpu: no device\\" in check.stdout + check.stderr:\\n    raise RuntimeError(\\"This runtime has no TPU. Runtime > Change runtime type > v5e-1 TPU, then Runtime > Run all\\")", "# Download: three models and three drafters, each pinned to a revision\\nfrom huggingface_hub import hf_hub_download\\n\\nPLAIN_REPO, PLAIN_REV = \\"ggml-org/gemma-4-E2B-it-GGUF\\", \\"2a8538c2e2d4687953a86c422c7c623cfd022880\\"\\nFILES = {\\n    \\"stock model\\": (\\n        \\"google/gemma-4-E2B-it-qat-q4_0-gguf\\",\\n        \\"gemma-4-E2B_q4_0-it.gguf\\",\\n        \\"675cff42a74c774d6cb76f76d8eacb49b48c9b93\\",\\n    ),\\n    \\"stock drafter\\": (\\n        \\"unsloth/gemma-4-E2B-it-qat-GGUF\\",\\n        \\"MTP/mtp-gemma-4-E2B-it-BF16.gguf\\",\\n        \\"66a399f68ddd113b06dff02fca9523e55465d11d\\",\\n    ),\\n    \\"repack model\\": (\\n        \\"xbill9/gemma-4-E2B-it-qat-q4_0-exact-gguf\\",\\n        \\"gemma-4-E2B-it-q4_0-exact.gguf\\",\\n        \\"74b2c92c8f7f84d3d9c39e8026f6a28f62788255\\",\\n    ),\\n    \\"repack drafter\\": (\\n        \\"xbill9/gemma-4-E2B-it-qat-assistant-q4_0-exact-gguf\\",\\n        \\"gemma-4-E2B-it-qat-assistant-q4_0-exact.gguf\\",\\n        \\"6188294ee6f23cedadd98013fa664b3e1ba7159f\\",\\n    ),\\n    \\"plain model\\": (PLAIN_REPO, \\"gemma-4-E2B-it-BF16.gguf\\", PLAIN_REV),\\n    \\"plain drafter\\": (PLAIN_REPO, \\"mtp-gemma-4-E2B-it-BF16.gguf\\", PLAIN_REV),\\n}\\nPATHS = {}\\nfor name, (repo, file, rev) in FILES.items():\\n    t0 = time.perf_counter()\\n    PATHS[name] = hf_hub_download(repo, file, revision=rev, token=False)\\n    print(f\\"{name:15s} {os.path.getsize(PATHS[name]) / 1e9:5.2f} GB in {time.perf_counter() - t0:5.1f} s\\")", "# The test: start a server, warm it up, time six prompts\\nDRAFT_TOKENS = 2\\nMAX_TOKENS = 256\\nREPEATS = 3\\nPORT = 8000\\nDEVICE_ARGS = [\\"-dev\\", \\"TPU0\\", \\"-ngl\\", \\"99\\"]\\nDRAFT_DEVICE_ARGS = [\\"-devd\\", \\"TPU0\\", \\"-ngld\\", \\"all\\"]\\nPROMPTS = {\\n    \\"code\\": \\"Write a Python function that checks whether a number is prime, with a docstring and two doctests.\\",\\n    \\"chat\\": \\"I just moved to a new city and feel a bit lonely. Any advice?\\",\\n    \\"story\\": \\"Write a short story about a lighthouse keeper who finds a message in a bottle.\\",\\n    \\"explain\\": \\"Explain how a refrigerator works to a ten-year-old.\\",\\n    \\"facts\\": \\"List the planets of the solar system with one fact about each.\\",\\n    \\"summary\\": \\"Summarize the causes of the French Revolution in one paragraph.\\",\\n}\\nRESULTS = {}\\n\\n\\ndef stop_server():\\n    \\"\\"\\"Only one process can hold the TPU, so the previous server goes first.\\"\\"\\"\\n    proc = globals().get(\\"server\\")\\n    if proc is not None and proc.poll() is None:\\n        proc.terminate()\\n        try:\\n            proc.wait(timeout=20)\\n        except subprocess.TimeoutExpired:\\n            proc.kill()\\n            proc.wait()\\n\\n\\ndef ask(prompt, max_tokens):\\n    body = {\\n        \\"messages\\": [{\\"role\\": \\"user\\", \\"content\\": prompt}],\\n        \\"max_tokens\\": max_tokens,\\n        \\"temperature\\": 0,\\n        \\"cache_prompt\\": False,\\n        \\"chat_template_kwargs\\": {\\"enable_thinking\\": False},\\n    }\\n    url = f\\"http://127.0.0.1:{PORT}/v1/chat/completions\\"\\n    req = urllib.request.Request(url, json.dumps(body).encode(), {\\"Content-Type\\": \\"application/json\\"})\\n    return json.load(urllib.request.urlopen(req, timeout=240))\\n\\n\\ndef run(label, model, drafter=None):\\n    global server\\n    stop_server()\\n    with socket.socket() as sock:\\n        if sock.connect_ex((\\"127.0.0.1\\", PORT)) == 0:\\n            raise RuntimeError(f\\"port {PORT} is already in use; Runtime, then Restart session, then run all\\")\\n    cmd = [str(BIN / \\"llama-server\\"), \\"-m\\", PATHS[f\\"{model} model\\"], *DEVICE_ARGS, \\"-fa\\", \\"off\\"]\\n    cmd += [\\"-c\\", \\"8192\\", \\"-ub\\", str(DRAFT_TOKENS + 1), \\"--parallel\\", \\"1\\", \\"--jinja\\", \\"--no-webui\\"]\\n    cmd += [\\"--host\\", \\"127.0.0.1\\", \\"--port\\", str(PORT)]\\n    if drafter:\\n        cmd += [\\"-md\\", PATHS[f\\"{drafter} drafter\\"], *DRAFT_DEVICE_ARGS]\\n        cmd += [\\"--spec-type\\", \\"draft-mtp\\", \\"--spec-draft-n-max\\", str(DRAFT_TOKENS)]\\n    env = dict(\\n        os.environ,\\n        GGML_BACKEND_PATH=str(BIN / \\"libggml-tpu.so\\"),\\n        GGML_TPU_LIBTPU=LIBTPU,\\n        GGML_TPU_PRECISION=\\"DEFAULT\\",\\n        LLAMA_KV_FULL=\\"1\\",\\n    )\\n    log = WORK / f\\"llama-server-{label}.log\\"\\n    t0 = time.perf_counter()\\n    with open(log, \\"w\\") as f:\\n        server = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=f)\\n    while True:\\n        try:\\n            if urllib.request.urlopen(f\\"http://127.0.0.1:{PORT}/health\\", timeout=2).status == 200:\\n                break\\n        except OSError:\\n            pass\\n        if server.poll() is not None:\\n            raise RuntimeError(f\\"llama-server exited:\\\\n{log.read_text()[-3000:]}\\")\\n        if time.perf_counter() - t0 > 200:\\n            raise RuntimeError(f\\"llama-server not ready after 200 s:\\\\n{log.read_text()[-3000:]}\\")\\n        time.sleep(0.2)\\n    ready = time.perf_counter() - t0\\n    for prompt in (\\"Hello\\", \\"Count from one to twenty in words.\\"):\\n        ask(prompt, 64)\\n    warm = time.perf_counter() - t0\\n\\n    rows = {}\\n    for name, prompt in PROMPTS.items():\\n        replies = [ask(prompt, MAX_TOKENS) for _ in range(REPEATS)]\\n        timings = [r[\\"timings\\"] for r in replies]\\n        rates = [t[\\"predicted_per_second\\"] for t in timings]\\n        rows[name] = {\\n            \\"tok_s\\": statistics.median(rates),\\n            \\"min\\": min(rates),\\n            \\"max\\": max(rates),\\n            \\"tokens\\": timings[0][\\"predicted_n\\"],\\n            \\"drafted\\": sum(t.get(\\"draft_n\\", 0) for t in timings),\\n            \\"accepted\\": sum(t.get(\\"draft_n_accepted\\", 0) for t in timings),\\n            \\"text\\": replies[0][\\"choices\\"][0][\\"message\\"][\\"content\\"],\\n        }\\n    if drafter and not sum(r[\\"drafted\\"] for r in rows.values()):\\n        raise RuntimeError(f\\"run {label}: the server never drafted a token; see {log}\\")\\n    files = [PATHS[f\\"{model} model\\"]] + ([PATHS[f\\"{drafter} drafter\\"]] if drafter else [])\\n    RESULTS[label] = {\\n        \\"model\\": model,\\n        \\"drafter\\": drafter or \\"none\\",\\n        \\"draft_tokens\\": DRAFT_TOKENS if drafter else 0,\\n        \\"gb\\": sum(os.path.getsize(p) for p in files) / 1e9,\\n        \\"ready_s\\": ready,\\n        \\"warm_s\\": warm,\\n        \\"tok_s\\": statistics.geometric_mean(r[\\"tok_s\\"] for r in rows.values()),\\n        \\"prompts\\": rows,\\n    }\\n    (WORK / \\"drafters-qat-results.json\\").write_text(json.dumps(RESULTS, indent=1))\\n    print(f\\"Run {label}: {model} model, drafter: {drafter or \'none\'}\\")\\n    print(f\\"server ready in {ready:.1f} s, warmed up at {warm:.1f} s\\\\n\\")\\n    print(f\\"{\'prompt\':8s} {\'tokens/s\':>8s} {\'min\':>6s} {\'max\':>6s} {\'tokens\':>6s} {\'drafts kept\':>12s}\\")\\n    for name, r in rows.items():\\n        kept = f\\"{r[\'accepted\'] / r[\'drafted\']:.0%}\\" if r[\\"drafted\\"] else \\"-\\"\\n        print(f\\"{name:8s} {r[\'tok_s\']:8.1f} {r[\'min\']:6.1f} {r[\'max\']:6.1f} {r[\'tokens\']:6d} {kept:>12s}\\")\\n    print(f\\"\\\\ngeometric mean: {RESULTS[label][\'tok_s\']:.1f} tokens/s\\")\\n\\n\\nprint(\\"ready\\")"]')
COLAB = os.path.isdir("/content")
OUT = "/content/gaps.json" if COLAB else "/work/gaps.json"
T0 = time.time()
out = {"host": {}, "runs": {}, "gsm8k": {}}
def save():
    json.dump(out, open(OUT + ".tmp", "w"), indent=1); os.replace(OUT + ".tmp", OUT)
def say(*a): print("[gap]", f"{time.time()-T0:6.0f}s", *a, flush=True)
def sh(c):
    try: return subprocess.run(c, shell=True, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as e: return repr(e)
def host():
    h = out["host"]
    h["libtpu"] = md.version("libtpu"); h["python"] = platform.python_version(); h["colab"] = COLAB
    h["lscpu"] = sh("lscpu | grep -E 'Model name|^CPU.s.:|Thread|Hypervisor|L3'")
    h["uname"] = sh("uname -a"); h["dmesg"] = sh("dmesg 2>&1 | head -5"); h["cpu_max"] = sh("cat /sys/fs/cgroup/cpu.max /sys/fs/cgroup/cpu/cpu.cfs_quota_us 2>/dev/null")
    h["affinity"] = len(os.sched_getaffinity(0)); h["load"] = os.getloadavg(); h["os"] = sh("grep PRETTY /etc/os-release")
    t = time.perf_counter(); n = 0
    for i in range(20_000_000): n += i
    h["python_loop_s"] = time.perf_counter() - t
    a = bytearray(1 << 29); t = time.perf_counter()
    for _ in range(4): b = bytes(a)
    h["memcpy_gb_s"] = 4 * len(a) / 1e9 / (time.perf_counter() - t); del a, b
    t = time.perf_counter()
    for _ in range(200_000): os.stat("/")
    h["stat_us"] = (time.perf_counter() - t) / 0.2
    x, y = threading.Semaphore(0), threading.Semaphore(0); N = 20_000
    def pong():
        for _ in range(N): x.acquire(); y.release()
    th = threading.Thread(target=pong); th.start(); t = time.perf_counter()
    for _ in range(N): x.release(); y.acquire()
    h["thread_roundtrip_us"] = (time.perf_counter() - t) / N * 1e6; th.join()
    save(); say("host", json.dumps(h))
g = {"__name__": "__main__"}
for i, c in enumerate(CELLS): exec(compile(c, f"cell{i+1}", "exec"), g)
host()
NATIVE = g["LIBTPU"]; BASE = list(g["DEVICE_ARGS"])
def libtpu(v):
    if v == md.version("libtpu"): return NATIVE
    subprocess.run([sys.executable, "-m", "pip", "download", "-q", "--no-deps", "-d", f"/tmp/w{v}", f"libtpu=={v}"], check=True)
    zipfile.ZipFile(glob.glob(f"/tmp/w{v}/*.whl")[0]).extractall(f"/tmp/libtpu{v}")
    return glob.glob(f"/tmp/libtpu{v}/**/libtpu.so", recursive=True)[0]
SETUP = {"1a": ("stock", None), "1b": ("stock", "stock"), "1c": ("stock", "repack"), "2a": ("repack", None), "2b": ("repack", "stock"),
         "2c": ("repack", "repack"), "3a": ("plain", None), "3b": ("plain", "plain"), "3c": ("plain", "repack")}
def go(tag, label, threads=None):
    say("start", tag, label)
    g["DEVICE_ARGS"][:] = BASE + (["-t", str(threads)] if threads else [])
    try:
        g["run"](label, *SETUP[label])
        out["runs"].setdefault(tag, {})[label] = g["RESULTS"].pop(label)
        say("RESULT", tag, label, f"{out['runs'][tag][label]['tok_s']:.1f} tokens/s")
    except Exception as e:
        out["runs"].setdefault(tag, {})[label] = {"error": str(e)[-1500:]}; say("ERROR", tag, label, str(e)[-800:])
    save()
def gsm(label, n=100):
    u = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl"
    qs = [json.loads(l) for l in urllib.request.urlopen(u, timeout=60).read().decode().splitlines()][:n]
    rows = []
    for q in qs:
        gold = float(q["answer"].split("####")[1].replace(",", ""))
        r = g["ask"](q["question"] + "\n\nSolve it step by step. End with a line 'Answer: <number>'.", 700)
        t = r["choices"][0]["message"]["content"]; m = re.findall(r"-?\d[\d,]*\.?\d*", t.split("Answer:")[-1]) or re.findall(r"-?\d[\d,]*\.?\d*", t)
        try: got = float(m[0 if "Answer:" in t else -1].replace(",", "").rstrip("."))
        except Exception: got = None
        rows.append({"gold": gold, "got": got, "ok": got == gold, "finish": r["choices"][0]["finish_reason"], "text": t})
    out["gsm8k"][label] = {"n": n, "correct": sum(x["ok"] for x in rows), "cut_off": sum(x["finish"] == "length" for x in rows), "rows": rows}
    save(); say("RESULT gsm8k", label, out["gsm8k"][label]["correct"], "of", n, "cut off", out["gsm8k"][label]["cut_off"])
native = md.version("libtpu")
if COLAB:
    go("libtpu-" + native, "1a")
    other = "0.0.55" if native != "0.0.55" else "0.0.50"
    g["LIBTPU"] = libtpu(other); go("libtpu-" + other, "1a"); g["LIBTPU"] = NATIVE
    for t in (1, 4, 24): go(f"threads-{t}", "1a", t)
    for l in ("2a", "2b", "2c"): go("libtpu-" + native, l)
else:
    g["LIBTPU"] = libtpu("0.0.50")
    for l in ("1a", "2a", "2c"): go("libtpu-0.0.50", l)
    g["LIBTPU"] = NATIVE
    for l in SETUP:
        go("libtpu-" + native, l)
        if l in ("1a", "2a", "2c", "3a"): gsm(l)
    for t in (1, 4, 24): go(f"threads-{t}", "1a", t)
g["stop_server"]()
say("DONE")
