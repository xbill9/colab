---
title: "Gemma 4 on One TPU Chip: Repacking the QAT File Goes From 20 to 94 Tokens per Second on Colab"
published: false
series: Colab
description: "Nine setups of Gemma 4 E2B on llama.cpp and a TPU v5e chip, on Colab and on a flex-start Cloud TPU VM. Repacking the QAT file is the biggest gain. Colab caps the runtime at 4 CPUs, and one flag, -t 4, makes the stock file 2.34x as fast there."
tags: gemma, tpu, llamacpp, colab
cover_image: https://raw.githubusercontent.com/xbill9/colab/main/articles/drafters-two-v5e1/devto-cover.d00e7dec.jpg
---

Google publishes Gemma 4 E2B as a 4-bit QAT file for llama.cpp. On a Colab TPU, that file generates 20.4 tokens per second. The same weights, repacked so every table can run on the TPU, generate 94.0. Add a small drafter model and it reaches 132.4.

This article provides a step by step comparison of nine setups of Gemma 4 E2B on llama.cpp and one TPU v5e chip: three versions of the model, each alone and with two drafters. One notebook runs all nine, first on a Colab v5e-1 and then on a flex-start Cloud TPU VM with the same kind of chip.

https://github.com/xbill9/colab

---

#### The Findings

**The repacked QAT file is the biggest gain.** With no drafter, it is 4.60x as fast as Google's stock QAT file on Colab with default settings, and 1.62x on the flex-start VM.

**Colab caps the runtime at 4 CPUs.** It shows 24, so `llama-server` starts 12 threads, and the stock file slows to 21.3 tokens per second. Adding `-t 4` raises it to 49.8.

**A drafter adds 23 to 28 percent on the flex-start VM.** Google's drafter and the repacked one perform the same.

**The best speed is the same on both machines.** The repacked model with the repacked drafter reached 132.4 and 132.2 tokens per second on Colab, and 131.8 and 134.6 on flex-start.

**Accuracy held up on a short math test.** The stock file got 90 of 100 questions right and the repacked file 89.

---

#### What Is Being Compared?

QAT is quantization-aware training: the model is trained so its weights survive being stored at 4 bits.

| Model | Format | Download |
| :--- | :--- | ---: |
| [Stock QAT](https://huggingface.co/google/gemma-4-E2B-it-qat-q4_0-gguf) | Google's file, unmodified | 3.35 GB |
| [Repacked QAT](https://huggingface.co/xbill9/gemma-4-E2B-it-qat-q4_0-exact-gguf) | every weight matrix as Q4_0 | 2.62 GB |
| [Plain](https://huggingface.co/ggml-org/gemma-4-E2B-it-GGUF) | bf16, no QAT | 9.31 GB |

A drafter is a 4-layer model that guesses the next tokens cheaply. The main model checks the guesses in one step and keeps the ones it agrees with. Each model runs alone, with Google's own drafter, and with a repacked QAT drafter of 59 MB.

The server is a prebuilt `llama-server` with [`ggml-tpu`](https://github.com/xbill9/ggml-tpu), an unofficial TPU backend for llama.cpp.

---

#### Why Does the Repack Help?

Google's file stores its two embedding tables as Q6_K. `ggml-tpu` has no support for Q6_K, so llama.cpp runs the steps that read those tables on the host CPU. One of those steps scores the whole vocabulary for every token.

The repack stores both tables as Q4_0, which the backend expands to bf16 on the chip. The CPU steps move to the TPU.

---

#### At This Point You Should Have…

- A Google account with access to a Colab v5e-1 TPU runtime
- For the flex-start run: a Google Cloud project with preemptible v5e quota in `us-west4-a`, and the `gcloud` CLI
- No Hugging Face token. Every download is public

---

#### Step 1 — Run the Notebook on Colab

Open [`llamacpp_tpu_drafters_qat_e2b_v5e1`](https://colab.research.google.com/github/xbill9/colab/blob/main/notebooks/llamacpp_tpu_drafters_qat_e2b_v5e1.ipynb), pick **Runtime → Change runtime type → v5e-1 TPU**, then **Runtime → Run all**.

From a terminal, the repository's script signs in to the Colab CLI, asks for a v5e-1, runs the notebook and stops the runtime:

```bash
./v5e1.sh
```

Each setup gets a fresh server, two warm-up requests, then six prompts three times each: code, chat, story, explanation, facts and summary. Replies are up to 256 tokens at temperature 0, with thinking and the prompt cache off. A speed here is the median per prompt, averaged over the six with a geometric mean.

---

#### Step 2 — Read the Colab Results

The last cell prints the comparison:

```text
run model   drafter  files GB  ready s  tokens/s  vs no drafter     vs 1a  drafts kept  same replies
1a  stock   none         3.35     20.3      20.4              -     1.00x            -             -
1b  stock   stock        3.52     24.1      32.2          1.58x     1.58x        47.4%        3 of 6
1c  stock   repack       3.41     25.9      32.0          1.56x     1.56x        47.4%        3 of 6
2a  repack  none         2.62     24.1      94.0              -     4.60x            -             -
2b  repack  stock        2.79     26.0     113.6          1.21x     5.56x        49.1%        4 of 6
2c  repack  repack       2.68     25.9     132.4          1.41x     6.48x        49.1%        4 of 6
3a  plain   none         9.31     19.2     105.3              -     5.15x            -             -
3b  plain   plain        9.48     21.9     129.5          1.23x     6.34x        46.5%        3 of 6
3c  plain   repack       9.37     21.8     127.6          1.21x     6.24x        45.9%        3 of 6
```

Run 2b is low in this pass. Its code prompt ran at 20.7, 111.4 and 144.1 tokens per second across three tries. On a second Colab runtime the next day, 2b reached 129.9 and 2c 132.2, so the two drafters are level.

---

#### Step 3 — Request a Flex-Start TPU

Flex-start queues for a TPU and deletes it after a set time. Google lists `us-west4-a` as the v5e zone for it. This request waits up to 2 hours and runs for up to 4:

```bash
gcloud alpha compute tpus queued-resources create v5e1-flex --node-id=v5e1-flex \
  --zone=us-west4-a --accelerator-type=v5litepod-1 \
  --runtime-version=v2-alpha-tpuv5-lite \
  --network=<your-vpc> --subnetwork=<your-subnet> \
  --provisioning-model=flex-start --max-run-duration=4h --valid-until-duration=2h
```

The TPU VM was created 31 seconds after the request, and SSH answered within 3 minutes.

---

#### 🔎 Tip: Name a Network That Has a Subnet in the Zone

Without the network flags, the request looks for a subnet called `default`. In a project where that subnet is missing, it is refused:

```text
The value "default" provided for field "Subnetwork" does not exist.
```

---

#### Step 4 — Run the Same Notebook on the VM

The prebuilt server was built on Ubuntu 24.04, and the TPU VM runs 22.04 with Python 3.10.12. A `python:3.13` container supplies a newer base system. The notebook runs in it unchanged:

```bash
sudo docker run -d --name drafters --privileged --net=host -v ~/flexrun:/work -w /work python:3.13 \
  bash -c 'pip install -q nbclient ipykernel huggingface_hub libtpu && python -u run_nb.py'
```

`--privileged` gives the container the TPU device. [`run_nb.py`](https://github.com/xbill9/colab/blob/main/runs/2026-12-31/flex/run_nb.py) executes the notebook as `nb.ipynb` and saves the outputs after every cell.

---

#### 🔎 Tip: Copy Results Before the Time Limit

A flex-start VM is deleted at its limit, with everything on its disk. Copy the results off as soon as the run ends:

```bash
gcloud compute tpus tpu-vm scp v5e1-flex:flexrun/nb_output.ipynb . --zone=us-west4-a
```

To stop the charges early, delete the request and its TPU together:

```bash
gcloud alpha compute tpus queued-resources delete v5e1-flex --zone=us-west4-a --force
```

---

#### Compare and Contrast

Tokens per second with default settings, one TPU v5e chip in every column. Each column is a separate machine:

| Run | Model | Drafter | Colab, Dec 31 | Colab, Jan 1 | Flex-start, Dec 31 | Flex-start, Jan 1 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| 1a | stock QAT | none | 20.4 | 21.3 | 65.2 | 65.0 |
| 1b | stock QAT | stock QAT | 32.2 | not run | 82.7 | 83.1 |
| 1c | stock QAT | repacked QAT | 32.0 | not run | 82.9 | 82.5 |
| 2a | repacked QAT | none | 94.0 | 102.8 | 105.8 | 106.2 |
| 2b | repacked QAT | stock QAT | 113.6 | 129.9 | 131.1 | 135.4 |
| 2c 🥇 | repacked QAT | repacked QAT | **132.4** | **132.2** | **131.8** | **134.6** |
| 3a | plain | none | 105.3 | not run | 105.3 | 107.0 |
| 3b 🥈 | plain | standard | 129.5 | not run | 131.8 | 132.5 |
| 3c 🥉 | plain | repacked QAT | 127.6 | not run | 130.7 | 131.9 |

The repacked and plain models run at nearly the same speed on both machines. The stock file is about 3x as fast on flex-start.

---

#### Why Is the Stock File Slower on Colab?

The stock file uses the host CPU for every token, and the two machines give the server different amounts of CPU. Both show 24 AMD EPYC 7B13 CPUs. The container limit is where they differ:

```bash
cat /sys/fs/cgroup/cpu.max
```

```text
Colab:       400000 100000
Flex-start:  max 100000
```

The Colab line means 400 ms of CPU time in every 100 ms, which is 4 CPUs. `llama-server` picks 12 threads from the 24 CPUs it can see. On Colab those threads use up the allowance and the system pauses them.

Run 1a at different thread counts shows it:

| Threads | Colab | Flex-start |
| :--- | ---: | ---: |
| 1 | 28.5 | 32.0 |
| 4 | **49.8** | 56.2 |
| 12 (default) | 21.3 | **65.0** |
| 24 | 9.0 | 58.0 |

With 4 threads on each, flex-start is 1.13x as fast, down from 3.05x at the default. The rest of the gap is unexplained.

The `libtpu` version has no part in it. Colab ran 1a at 21.3 tokens per second on its own 0.0.50 and 21.5 on 0.0.55. Flex-start ran it at 62.7 and 65.0.

---

#### 🔎 Tip: Add `-t 4` on Colab

When any part of a model runs on the CPU, match the thread count to the limit. In the notebook, run this in a new cell after the one that defines the test, then rerun the setups:

```python
DEVICE_ARGS += ["-t", "4"]
```

It made run 1a 2.34x as fast, the one setup tested with it. The repacked model with no drafter is still 2.07x as fast as the stock file with 4 threads.

---

#### Does the Repack Change the Answers?

The first 100 questions of the GSM8K math test went to four setups on flex-start, at temperature 0 with replies of up to 700 tokens:

| Run | Model | Drafter | Correct of 100 | Cut off at the limit |
| :--- | :--- | :--- | ---: | ---: |
| 1a | stock QAT | none | 90 | 3 |
| 2a | repacked QAT | none | 89 | 7 |
| 2c | repacked QAT | repacked QAT | 89 | 7 |
| 3a | plain | none | 86 | 6 |

Every reply that was cut off counts as wrong. A set of 100 questions is too small to rank scores this close. No setup shows a clear loss.

---

#### So, Which One?

For llama.cpp on a TPU, use the repacked QAT model with a drafter. It matches the best speed on both machines, and the repacked pair totals 2.68 GB against 9.48 GB for the plain pair.

Use Colab to try it, with nothing to install. Use flex-start when you need SSH, your own container, all 24 CPUs or a run of several hours.

If you need Google's stock file on Colab, add `-t 4`.

---

#### Summary

The goal of this article was to compare nine setups of Gemma 4 E2B on one TPU v5e chip, on Colab and on a flex-start VM. The key to the solution was a QAT file whose embedding tables run on the TPU, which takes the host CPU out of every token. The results were:

- 🟢 Repacked QAT against stock QAT, no drafter, default settings: 4.60x on Colab, 1.62x on flex-start
- 🟢 Best speed with the repacked pair: 132.4 tokens per second on Colab, 134.6 on flex-start
- 🟢 A drafter adds 23 to 28 percent on flex-start
- 🟢 `-t 4` makes the stock file 2.34x as fast on Colab
- 🟢 GSM8K, 100 questions: 90 correct with the stock file, 89 with the repack
- ⚠️ Colab shows 24 CPUs and allows the time of 4
- ⚠️ With a drafter, 2 to 4 of 6 replies matched the same model without one, character for character
- ❌ The stock QAT file with default settings runs at 20.4 tokens per second on Colab

Scope: Gemma 4 E2B-it, one request at a time, 2026-12-31 and 2027-01-01. Two Colab v5e-1 runtimes and two flex-start v5e-1 VMs in us-west4-a. All nine setups ran once on the first Colab runtime and at least once on each VM; the second Colab runtime ran four of them. Each prompt ran three times per setup. Ratios of 4.60x and 1.62x come from December 31, and the thread, `libtpu` and GSM8K tests from January 1. Thread counts were tested on run 1a only.

The strategy for comparing Gemma 4 setups on a Colab TPU and a flex-start VM was validated with an incremental step by step approach.

---

#### References

- Repository: https://github.com/xbill9/colab
- Notebook: https://github.com/xbill9/colab/blob/main/notebooks/llamacpp_tpu_drafters_qat_e2b_v5e1.ipynb
- Executed runs: https://github.com/xbill9/colab/tree/main/runs/2026-12-31
- Thread, `libtpu` and GSM8K tests: https://github.com/xbill9/colab/tree/main/runs/2027-01-01
- GSM8K: https://github.com/openai/grade-school-math
- ggml-tpu: https://github.com/xbill9/ggml-tpu
- Repacked model: https://huggingface.co/xbill9/gemma-4-E2B-it-qat-q4_0-exact-gguf
- Repacked drafter: https://huggingface.co/xbill9/gemma-4-E2B-it-qat-assistant-q4_0-exact-gguf
- TPU Flex-start VMs: https://docs.cloud.google.com/tpu/docs/request-using-flex-start
- llama.cpp: https://github.com/ggml-org/llama.cpp
