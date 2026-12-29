# Astro-PolarisAI
From-scratch 104M Turkish Transformer LLM (RoPE, SwiGLU, RMSNorm) optimized for consumer 8GB GPUs.
# 🌌 Astronomy (Polaris v3) — 104M Turkish LLM From Scratch

**Astronomy (Polaris v3)** is a modern, decoder-only Transformer language model built and pre-trained entirely from scratch in Turkish. Developed by a 17-year-old independent developer, this project demonstrates how to train a 103.4M-parameter LLM on consumer hardware (**Intel Arc A750 8GB VRAM** & **16GB System RAM**) without cloud server clusters.

---

## 🚀 Key Highlights & Engineering Optimizations

To fit a 103.4M-parameter model and a **5 GB Turkish corpus (~1.5B tokens)** into 8GB VRAM and 16GB RAM, the following architecture and memory optimizations were engineered:

* **Modern Architecture:** Llama-3 / Qwen-style design featuring **RoPE** (Rotary Positional Embeddings), **RMSNorm**, **SwiGLU** gated feed-forward layers, and **Flash Scaled Dot-Product Attention (SDPA)**.
* **VRAM Optimization (~3 GB Peak):** Powered by `bfloat16` mixed precision on Intel XPU, Activation Gradient Checkpointing, and Gradient Accumulation (`4 micro-batch × 4 steps = 16 effective batch`).
* **RAM-Safe Data Pipeline:** Streaming Byte-Level BPE tokenizer (`24,000` vocab) combined with `uint16` disk memory-mapping (`np.memmap`), keeping RAM usage minimal during multi-GB training.
* **Targeted SFT (Stage 2):** Custom Supervised Fine-Tuning pipeline with **Bot-Only Loss Masking** (`-100` on user prompts) and Turn-1 dialogue alignment.

---

## 📊 Model Specifications

| Parameter | Value |
| :--- | :--- |
| **Architecture** | Causal Transformer (`RoPE` + `RMSNorm` + `SwiGLU`) |
| **Parameters** | `103,400,000` (103.4M) |
| **Layers / Heads / Dim** | `12` Layers / `12` Heads / `768` Embedding Dim |
| **Context Length** | `512` Tokens |
| **Vocabulary Size** | `24,000` (Custom Turkish BPE) |
| **Training Hardware** | Intel Arc A750 (8GB VRAM) — XPU Backend |
| **Dataset Size** | ~5 GB Turkish Text (~1.5 Billion Tokens) |

---

## 📈 Training Progress (Live Log)

> **Status:** Stage 1 Pre-training in progress (`38,200 / 360,000` steps — ~312.9M tokens processed).

* `Step 34,200` | Train Loss: `3.9629` | Val Loss: `3.1495`
* `Step 36,200` | Train Loss: `3.8849` | Val Loss: `2.9426`
* `Step 38,200` | Train Loss: `3.9121` | Val Loss: `3.1964`

*(Loss curves and sample Turkish generations will be added here upon completion of Stage 1 & Stage 2 SFT.)*

---
