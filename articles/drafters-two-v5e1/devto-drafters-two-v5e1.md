---
title: "Gemma 4 on One TPU Chip: Repacking the QAT File Goes From 20 to 94 Tokens per Second on Colab"
published: false
series: Colab
description: "Nine setups of Gemma 4 E2B on llama.cpp and a TPU v5e chip, run on Colab and on a flex-start Cloud TPU VM. The repacked QAT file is 4.60x as fast as the stock one on Colab and 1.62x on flex-start. A drafter adds 21 to 58 percent."
tags: gemma, tpu, llamacpp, colab
cover_image: https://raw.githubusercontent.com/xbill9/colab/main/articles/drafters-two-v5e1/devto-cover.d00e7dec.jpg
---

Google publishes Gemma 4 E2B as a 4-bit QAT file for llama.cpp. On a Colab TPU, that file generates 20.4 tokens per second. The same weights, repacked so every table can run on the TPU, generate 94.0. Add a small drafter model and it reaches 132.4.

This article provides a step by step comparison of nine setups of Gemma 4 E2B on llama.cpp and one TPU v5e chip: three versions of the model, each alone and with two drafters. One notebook runs all nine, first on a Colab v5e-1 and then on a flex-start Cloud TPU VM with the same kind of chip.

https://github.com/xbill9/colab

---

#### The Findings

**The repacked QAT file is the biggest gain.** With no drafter, it is 4.60x as fast as Google's stock QAT file on Colab, and 1.62x on the flex-start VM.

**A drafter adds 21 to 58 percent.** Every model gained from one on both machines.

**The best speed is the same on both machines.** On Colab, the repacked model with the repacked drafter reached 132.4. On flex-start, four setups landed between 130.7 and 131.8.

**The stock QAT file depends on the machine.** It ran at 20.4 tokens per second on Colab and 65.2 on flex-start, 3.20x apart. The plain model ran at 105.3 on both.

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

Run 2b varied more than the others. Its code prompt ran at 20.7, 111.4 and 144.1 tokens per second across three tries. On flex-start, 2b and 2c were level at 131.1 and 131.8, so read the Colab gap between those two drafters with care.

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

Tokens per second, one TPU v5e chip in both columns:

| Run | Model | Drafter | Colab | Flex-start | Flex-start / Colab |
| :--- | :--- | :--- | ---: | ---: | ---: |
| 1a | stock QAT | none | 20.4 | 65.2 | **3.20x** |
| 1b | stock QAT | stock QAT | 32.2 | 82.7 | **2.57x** |
| 1c | stock QAT | repacked QAT | 32.0 | 82.9 | **2.59x** |
| 2a | repacked QAT | none | 94.0 | 105.8 | 1.13x |
| 2b | repacked QAT | stock QAT | 113.6 | 131.1 | 1.15x |
| 2c | repacked QAT | repacked QAT | **132.4** 🥇 | **131.8** 🥇 | 1.00x |
| 3a | plain | none | 105.3 | 105.3 | 1.00x |
| 3b | plain | standard | 129.5 🥈 | **131.8** 🥇 | 1.02x |
| 3c | plain | repacked QAT | 127.6 🥉 | 130.7 | 1.02x |

A second pass of all nine on the same flex-start VM stayed within 4 percent of the first.

---

#### Why Is the Stock File Slower on Colab?

The gap appears on the file that uses the host CPU for every token, and it is gone on the plain model. That points at the host side of the work.

The cause is still unknown. The CPU model looks the same: the flex-start VM has 24 AMD EPYC 7B13 CPUs, and Colab v5e-1 runtimes reported the same in November. The server used 12 threads on flex-start and in a Colab run on December 26, which measured 22.2 tokens per second for run 1a.

Two differences remain open: the `libtpu` version, and how each platform isolates its containers. Flex-start used `libtpu` 0.0.55. Colab had 0.0.50 in November, and its version on the day of this run was not recorded.

---

#### So, Which One?

For llama.cpp on a TPU, use the repacked QAT model with the repacked drafter. It matches or ties the best speed on both machines, and the two files total 2.68 GB against 9.48 GB for the plain pair.

Use Colab to try it, with nothing to install. Use flex-start when you need SSH, your own container or a run of several hours.

Avoid the stock QAT file with this backend until it supports Q6_K, most of all on Colab.

---

#### Summary

The goal of this article was to compare nine setups of Gemma 4 E2B on one TPU v5e chip, on Colab and on a flex-start VM. The key to the solution was a QAT file whose embedding tables run on the TPU. The results were:

- 🟢 Repacked QAT against stock QAT, no drafter: 4.60x on Colab, 1.62x on flex-start
- 🟢 Best speed: 132.4 tokens per second on Colab, 131.8 on flex-start
- 🟢 A drafter adds 21 to 58 percent, with 45 to 50 percent of its guesses kept
- 🟢 The same notebook runs unchanged on both machines
- ⚠️ With a drafter, 2 to 4 of 6 replies matched the same model without one, character for character
- ⚠️ Speed only: answer quality was not tested
- ❌ The stock QAT file runs at 20.4 tokens per second on Colab

Scope: Gemma 4 E2B-it, one request at a time, 2026-12-31. One Colab v5e-1 runtime with one pass, and one flex-start v5e-1 VM in us-west4-a with two passes; the tables show the first. Each prompt ran three times per pass. Only the averages of the second flex-start pass were kept. The `libtpu` versions may differ between the machines.

The strategy for comparing Gemma 4 setups on a Colab TPU and a flex-start VM was validated with an incremental step by step approach.

---

#### References

- Repository: https://github.com/xbill9/colab
- Notebook: https://github.com/xbill9/colab/blob/main/notebooks/llamacpp_tpu_drafters_qat_e2b_v5e1.ipynb
- Executed runs: https://github.com/xbill9/colab/tree/main/runs/2026-12-31
- ggml-tpu: https://github.com/xbill9/ggml-tpu
- Repacked model: https://huggingface.co/xbill9/gemma-4-E2B-it-qat-q4_0-exact-gguf
- Repacked drafter: https://huggingface.co/xbill9/gemma-4-E2B-it-qat-assistant-q4_0-exact-gguf
- TPU Flex-start VMs: https://docs.cloud.google.com/tpu/docs/request-using-flex-start
- llama.cpp: https://github.com/ggml-org/llama.cpp
