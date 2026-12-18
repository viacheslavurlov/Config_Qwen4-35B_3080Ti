# Qwen4-35B-A3B q3_k_xl configuration: 144k on a 3080Ti 12GB + 32GB RAM with 1.0s TTFT, 122 t/s decode, 1166 t/s prefill

### Configuration for the 3080Ti with the best balance between speed and quality.

[Читать этот документ по-русски (README.md)](README.md)

---
## 1. Results

**Hardware:**
GPU: 3080Ti 12 GB
RAM: 32–64 GB 3200 MT/s
CPU: Intel i9-11900K 8C/16T (integrated graphics disabled)
OS: Windows 11

**Model:** 
Qwen4-35B-A3B (MoE, ~3B active parameters per token), 
quant [**UD-Q3_K_XL**](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) — the best size/quality balance, 
KV-cache **q8_0**. 

**Software:** 
[PolyStrata](https://github.com/simplexai-labs/PolyStrata/commit/d729601e0ee36f772df3b39a35c6ef296f0e8745) v0.2.20-poly.15
OpenCode 2.5.1
CUDA 13.0
NVIDIA driver 610.88

| Scenario                                   | Context | Cold TTFT (s)               | Warm TTFT (s)                | Prefill (tok/s)                    | Decode (tok/s)                  |
| ------------------------------------------ | ------- | --------------------------- | ---------------------------- | ---------------------------------- | ------------------------------- |
| Everyday solo agent                        | 144K    | **avg: 12.1**, min: 0.5, max: 32.8 | **avg: 1.0**, min: 0.1, max: 8.0 | **avg: 1166**, min: 196, max: 3050 | **avg: 122**, min: 76, max: 158 |
| Thousands of tasks with the same prompt prefix | 144K    | Reused ~84.4% or ~28672 tokens | **avg: 2.3**, min: 2.12, max: 2.58 | **avg: 2325**, min: 2054, max: 3274 | **avg: 152**, min: 146, max: 158 |
| Book consultant (64GB RAM + BasinKV)       | 1M      | 900k — 3141 (53 min)        | **avg: 3.0**                  | avg: 286                            | avg: 93                          |

**Rough comparison from Google (AI-generated overview):** 
> 144K config ≈ Claude Haiku 5.5 / GPT-5.4 mini/nano; 
> 1M config (ignoring speed) ≈ Gemini 3.1 Flash-Lite / GPT-5.4 nano.

**Provider pricing:**

| Providers                 | 1M IN             | 1M OUT            | 1M Cache         |
| ------------------------- | ----------------- | ----------------- | ---------------- |
| Alibaba Cloud, OpenRouter | $0.06 (5.00 RUB)  | $0.36 (30.01 RUB) | $0.006 (0.50 RUB) |
| Selectel Token Factory    | $0.24 (20.40 RUB) | $0.98 (81.60 RUB) | $0.06 (5.10 RUB) |
| Yandex AI Studio          | $1.20 (100.00 RUB) | $3.60 (300.00 RUB) | $0.30 (25.00 RUB) |

Check your usage statistics in cmd:
> opencode stats --all --cost

## 2. Configuration:

**PolyStrata:**

| Parameter                              | Value                                                            | Why                                                                                                                                                                                                                                                               |
| -------------------------------------- | ---------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Quant                                  | UD-Q3_K_XL (imatrix)                                             | Losses are minimal for agentic tasks.                                                                                                                                                                                                                             |
| `--max-context`                        | `147456` (144K)                                                  | This is the upper limit of what this GPU configuration can handle without leaning on RAM. Found by trial and error.                                                                                                                                                |
| `--kv`                                 | `q8_0`                                                           | KV-cache quantization: almost no quality loss, size is ~half of q16. Without it 144K doesn't fit                                                                                                                                                                 |
| PLE n-gram table (shard 2)             | IQ4_NL, 11.52 GB — ships with the UD-Q3_K_XL pack                 | Don't replace with the original — quality doesn't suffer: perplexity stays within 1% of BF16 at any table quantization. The table lives in RAM/SSD, not VRAM                                                                                                     |
| `--draft-vocab-file`                   | `draft_vocab_cyrillic.bin` ([file](files/draft_vocab_cyrillic.bin)) | The draft head runs on a smaller table (58,963 of 248,320 rows) → decode +11–12% (95.4 → ~106 tok/s); lossless under greedy verification, 58–68% acceptance. The file ships with PolyStrata (`terminal\data\` folder), selected in setup via the `--draft-vocab cyrillic` flag |
| `--conversation-cache-mib` / `-slots`  | `20480` / `2`                                                    | Conversation parking in RAM (20 GiB, 2 slots) — warm TTFT on the full 144K; set to `0` on a 32 GB RAM machine                                                                                                                                                     |
| `--vram-reserve-mib`                   | `256`                                                            | Aggressive reserve for the arena: the card sits at its limit (~10.9 of 12 GiB used, `cuda_free` 0–96 MiB)                                                                                                                                                          |
| `--expert-profile`                     | `expert-profile.txt` ([file](files/expert-profile.txt))          | Default, standard. Expert layout across VRAM and pinned RAM: 5271 of 10496 experts in VRAM. The file ships with the model pack; the engine appends to it automatically while running                                                                                |
| `parallel`                             | `1` (batch off)                                                  | Batch slots eat ~1.2 GB VRAM for 10 slots and don't speed up prefill-dominated tasks (0.61×). Batch is only for short contexts and only with baseinKV disabled                                                                                                    |
| `--basinkv`                            | (1M profile)                                                     | 400K–1M context by offloading to RAM; at the cost of speed (PCIe bandwidth). Works only with batch disabled                                                                                                                                                       |
| `vision` (section)                     | `strata-vision.exe`, `gpu: false`                                | Vision is moved to CPU (8 threads), projector `mmproj-BF16.gguf` (~0.9 GB) — takes no VRAM and no main-engine slots, built into all profiles                                                                                                                       |
| `--vram-pool`                          | on                                                               | VRAM pool without churn/give-back, experts are not re-read → prefill ×2.7                                                                                                                                                                                          |
| `--vram-physical`                      | off                                                              | Left off by default. Causes critical engine stops due to VRAM shortage for the drivers                                                                                                                                                                              |

**BIOS:** 
> Resizable BAR — Enabled (speeds up VRAM↔RAM over PCIe — critical for baseinKV and expert routing); 
> MultiCore Enhancement — Enabled/Remove All Limits (CPU holds maximum clocks under load); 
> PCIe 4.0 — enabled for the GPU (always high bandwidth for the GPU), 
> PCIe power saving — Disabled (minimizes the "wake-up" latency on every prompt). 

Verified on ASUS B560-G (BIOS 0902) and ASUS Z590-F (BIOS 1402).

**OS**

| Parameter                                | Value                                                 | Why                                                                         |
| ---------------------------------------- | ----------------------------------------------------- | --------------------------------------------------------------------------- |
| PCIe ASPM (Link State Power Management)  | off                                                   | No PCIe "wake-up" latency on every prompt                                   |
| Engine process priority                  | AboveNormal                                           | Stable scheduling under load                                                |
| NVIDIA "Power management mode"           | "Prefer maximum performance"                          | GPU doesn't drop clocks between requests → no TTFT micro-latency from ramp-up |

**AI-generated chat titles in OpenCode:** 
> a separate lightweight model `ollama/gemma3:1b` (~0.8 GB, CPU only, via Ollama). 
> It spends no VRAM or slots of the main 35B. 
> OpenCode 2.x config nuance: the prompt is set in the `system` field of the `title` agent, 
> since the `prompt` field is silently ignored; 

**It's worth making engine profile switching a tiny UI**, say a Win11 tray icon (right-click):

| Scenario                 | Context | Purpose                                        |
| ------------------------ | ------- | ---------------------------------------------- |
| Everyday solo agent      | 144K    | BasinKV off. Parking: 2 slots × 10 GB RAM       |
| Book consultant          | 1M      | BasinKV on, parking disabled                    |

## 3. What doesn't work

- **Parallelism of regular tasks makes no sense on this hardware.** Parallelism (batch) doesn't speed up prefill-dominated tasks. 
- **Subagents also make no sense.** Sequential execution by subagents adds time overhead on task assignment and verification, not counting the "retelling of a retelling". 
- **Prefix cache ceiling** — 106,496 tokens (104 × 1024). On the full 144K, 73% is reused (TTFT 14.1–14.9 s vs 63.4 s cold).
- **Don't use Ollama or LM Studio — they are many times slower.**
- **Don't install Linux for extra VRAM:** the gain will be near zero.

## 4. Recommendations:

- **If VRAM allocation errors happen often, lower the context window a bit.** The reason is that the system needs more VRAM than is available at the moment. If errors are rare, the loss is insignificant.
- **Keep an eye on engine updates like PolyStrata:** significant optimizations ship daily; PolyStrata already has Pre-release versions.
- **Move your monitors to the motherboard video outputs:** the freed VRAM lets you increase the context window or leave room for experts.
- **The mechanism for feeding 900K context:** in opencode.json by slicing files into 500 KB pieces and listing them in the `instructions` field.
- **For the "thousands of tasks with the same prompt prefix" scenario, it's worth building an orchestrator:** in the same tray app, for example. Give it input/output models and task priority conditions from OpenCode.
- **Set OpenCode's auto-compaction to 80–85% of the maximum context:** the model will always have room to "squeeze" itself. 
- **It's worth making engine profile switching a tiny UI**, say a Win11 tray icon (right-click):

| Scenario                 | Context | Purpose                                        |
| ------------------------ | ------- | ---------------------------------------------- |
| Everyday solo agent      | 144K    | BasinKV off. Parking: 2 slots × 10 GB RAM       |
| Book consultant          | 1M      | BasinKV on, parking disabled                    |