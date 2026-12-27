# Drafters and QAT on a Colab v5e-1: partial run, 2026-12-26

Not a complete run of `llamacpp_tpu_drafters_qat_e2b_v5e1`. Colab removed the runtime during run 1b; the cause is unknown.

- Run 1a (stock QAT model, no drafter) completed: geometric mean 22.2 tokens/s over six prompts.
- Run 1b (stock QAT model, stock drafter) is partial. Medians of three, from `llama-server-1b.log`: code 49.3, chat 33.9, story 31.1 tokens/s. The other prompts are incomplete.
- Runs 1c to 3c have no results.
- An earlier attempt the same day lost its runtime during run 1a and has no results.

`host.log` samples host memory and load every 5 s (UTC).
