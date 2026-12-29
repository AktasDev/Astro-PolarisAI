"""
Astronomy (Polaris v3) — Modern From-Scratch Transformer Language Model (PyTorch)
---------------------------------------------------------------------------------
Architecture: Llama-3 / Qwen style (RoPE + RMSNorm + SwiGLU + Flash SDPA)
VRAM Savings: bfloat16 Mixed Precision + Gradient Checkpointing + Grad Accumulation
RAM Savings : Streaming BPE + uint16 Disk Memmap (handles 5+ GB corpora on 16 GB RAM)
Stage 2 SFT : Bot-Only Loss Masking + Block Shuffling + Turn-1 Alignment

Codebase: English | Target AI Language: Turkish (UTF-8)

Folder layout:
  data/pretrain/  -> Plain Turkish corpora (wikipedia_tr.txt, fineweb_tr.txt, books)
  data/chat/      -> Your Turkish dialogue files ("Sen:" / "Bot:")
  checkpoints/    -> Tokenizer, binary token cache, and model weights
"""

import glob
import math
import os
import random
import time
from collections import deque
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from typing import Iterator, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer


# ==============================================================================
# 1. CONFIGURATION
# ==============================================================================

AI_NAME = "Astronomy"
MODEL_VERSION = "Polaris v3"
ARCH_TAG = "polaris_v3_rope_swiglu"

USER_TAG = "Sen:"
BOT_TAG = "Bot:"

# Model size presets:
#   "nano"       ~   2.0M params -> Fast tests (< 1 MB)
#   "small"      ~  12.5M params -> 50 - 200 MB pretrain data
#   "medium"     ~  33.6M params -> 1 - 1.5 GB pretrain data (~2 hours on Arc A750)
#   "polaris_v3" ~ 103.4M params -> 4 - 5 GB pretrain data (Arc A750 8 GB flagship!)
MODEL_SIZE = "polaris_v3"

PRESETS = {
    "nano":       dict(vocab_target=2000,  block_size=128, n_embd=192, n_head=6,  n_layer=4,  dropout=0.1),
    "small":      dict(vocab_target=8000,  block_size=256, n_embd=384, n_head=6,  n_layer=6,  dropout=0.1),
    "medium":     dict(vocab_target=16000, block_size=512, n_embd=512, n_head=8,  n_layer=8,  dropout=0.1),
    "polaris_v3": dict(vocab_target=24000, block_size=512, n_embd=768, n_head=12, n_layer=12, dropout=0.1),
}

# Stage 1: Pre-training hyperparameters
# Effective batch = MICRO_BATCH_SIZE (4) * GRAD_ACCUM_STEPS (4) = 16 sequences (8,192 tokens/step)
PRETRAIN_STEPS = 360_000      # 5 GB verinin tamamını (~1.5 Milyar token) 1 tam tur okutur
PRETRAIN_WARMUP = 1000        # 103M modelin başlangıçta sarsılmaması için ısınma adımını biraz artırdık
PRETRAIN_LR = 4e-4
MICRO_BATCH_SIZE = 4
GRAD_ACCUM_STEPS = 4
USE_GRAD_CHECKPOINTING = True  # Crucial for fitting 103M cleanly in 8 GB VRAM (~3 GB peak)

# Stage 2: SFT Chat fine-tuning hyperparameters
CHAT_STEPS = 600              # 3 MB veriyi ~3 tur döndürür, ezberlemeden kişiliği oturtur
CHAT_LR_FINETUNE = 4e-5 
CHAT_LR_SCRATCH = 6e-4
CHAT_MICRO_BATCH = 4
CHAT_GRAD_ACCUM = 2            # Effective chat batch = 8
EARLY_STOP_LOSS = 1.25

# General training settings
GRAD_CLIP = 1.0
PRETRAIN_EVAL_INTERVAL = 200
CHAT_EVAL_INTERVAL = 100
SAVE_INTERVAL = 500

# Generation hyperparameters
DEFAULT_TEMPERATURE = 0.30
TOP_K = 40
REPETITION_PENALTY = 1.22
MAX_NEW_TOKENS = 180
MAX_HISTORY_TURNS = 4

# File paths
DATA_PRETRAIN_DIR = os.path.join("data", "pretrain")
DATA_CHAT_DIR = os.path.join("data", "chat")
CHECKPOINT_DIR = "checkpoints"

TOKENIZER_PATH = os.path.join(CHECKPOINT_DIR, "tokenizer.json")
PRETRAIN_BIN_PATH = os.path.join(CHECKPOINT_DIR, "pretrain_tokens.bin")
BASE_MODEL_PATH = os.path.join(CHECKPOINT_DIR, "astronomy_base.pt")
CHAT_MODEL_PATH = os.path.join(CHECKPOINT_DIR, "astronomy_chat.pt")


@dataclass
class ModelConfig:
    vocab_size: int
    block_size: int
    n_embd: int
    n_head: int
    n_layer: int
    dropout: float = 0.1
    rope_base: float = 10000.0


def get_device() -> str:
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return "xpu"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def get_autocast_ctx(device: str):
    """Uses bfloat16 mixed precision on Intel Arc (XPU) and modern CUDA GPUs."""
    if device == "xpu":
        return torch.amp.autocast(device_type="xpu", dtype=torch.bfloat16)
    if device == "cuda" and torch.cuda.is_bf16_supported():
        return torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def get_lr(step: int, total_steps: int, max_lr: float, warmup_steps: int) -> float:
    """Linear warmup followed by cosine learning-rate decay (resume-safe)."""
    min_lr = max_lr * 0.1
    if step < warmup_steps:
        return max_lr * (step / max(1, warmup_steps))
    if step >= total_steps:
        return min_lr
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (max_lr - min_lr)


# ==============================================================================
# 2. FAST STREAMING BPE TOKENIZER (RAM-Safe on 5+ GB Corpora)
# ==============================================================================

def _iter_tokenizer_sample(
    pretrain_files: List[str], chat_files: List[str], max_mb_per_pretrain: int = 250
) -> Iterator[str]:
    """Yields a balanced sample (up to 250 MB/file from pretrain + 100% of chat) to keep RAM low."""
    max_bytes = max_mb_per_pretrain * 1024 * 1024
    for path in pretrain_files:
        seen = 0
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                yield line
                seen += len(line.encode("utf-8"))
                if seen >= max_bytes:
                    break
    for path in chat_files:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                yield line


def train_bpe_tokenizer(
    pretrain_files: List[str], chat_files: List[str], vocab_size: int, save_path: str
) -> Tokenizer:
    assert vocab_size <= 65535, "vocab_size must be <= 65535 for uint16 binary storage."
    total_files = len(pretrain_files) + len(chat_files)
    print(f"[Tokenizer] Training BPE on {total_files} file(s) (target={vocab_size:,})...")
    t0 = time.time()

    tok = Tokenizer(BPE())
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tok.decoder = ByteLevelDecoder()
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=["<|endoftext|>"],
    )
    tok.train_from_iterator(_iter_tokenizer_sample(pretrain_files, chat_files), trainer=trainer)
    tok.save(save_path)
    print(f"[Tokenizer] Learned {tok.get_vocab_size():,} tokens in {time.time() - t0:.1f}s -> '{save_path}'.")
    return tok


def load_bpe_tokenizer(path: str) -> Tokenizer:
    return Tokenizer.from_file(path)


def build_pretrain_binary(file_paths: List[str], tokenizer: Tokenizer, bin_path: str) -> int:
    """Streams multi-GB .txt corpora into a compact uint16 binary file on disk."""
    print(f"[Data] Encoding {len(file_paths)} pretrain file(s) into '{bin_path}'...")
    t0 = time.time()
    total_tokens = 0
    chunk_lines = 4000

    with open(bin_path, "wb") as out_f:
        for idx, path in enumerate(file_paths, 1):
            file_tokens = 0
            buf: List[str] = []
            with open(path, "r", encoding="utf-8") as in_f:
                for line in in_f:
                    buf.append(line)
                    if len(buf) >= chunk_lines:
                        ids = tokenizer.encode("".join(buf)).ids
                        np.asarray(ids, dtype=np.uint16).tofile(out_f)
                        file_tokens += len(ids)
                        buf.clear()
                if buf:
                    ids = tokenizer.encode("".join(buf)).ids
                    np.asarray(ids, dtype=np.uint16).tofile(out_f)
                    file_tokens += len(ids)
            total_tokens += file_tokens
            print(f"  [{idx}/{len(file_paths)}] {os.path.basename(path)} -> {file_tokens:,} tokens")

    mb = os.path.getsize(bin_path) / (1024 * 1024)
    print(f"[Data] Total encoded: {total_tokens:,} tokens ({mb:.1f} MB on disk) in {time.time() - t0:.1f}s.")
    return total_tokens


# ==============================================================================
# 3. MODERN LLAMA-3 / QWEN ARCHITECTURE (RoPE + RMSNorm + SwiGLU + SDPA)
# ==============================================================================

class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (Llama/Qwen standard)."""
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).type_as(x) * self.weight


def build_rope_cache(block_size: int, head_dim: int, base: float = 10000.0) -> Tuple[torch.Tensor, torch.Tensor]:
    """Precomputes real-valued cos/sin tables for Rotary Positional Embeddings (XPU-native)."""
    assert head_dim % 2 == 0, "head_dim must be even for RoPE"
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    t = torch.arange(block_size, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos()[None, None, :, :], emb.sin()[None, None, :, :]


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    cos = cos.to(dtype=q.dtype)
    sin = sin.to(dtype=q.dtype)
    return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0, "n_embd must be divisible by n_head"
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head
        self.dropout = cfg.dropout

        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=False)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.resid_drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        q, k = apply_rope(q, k, cos, sin)

        y = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.proj(y))


class SwiGLU(nn.Module):
    """SwiGLU gated feed-forward network (Llama-3 / Qwen standard)."""
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        hidden = int(round((8 * cfg.n_embd / 3) / 64)) * 64
        self.gate_proj = nn.Linear(cfg.n_embd, hidden, bias=False)
        self.up_proj = nn.Linear(cfg.n_embd, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, cfg.n_embd, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x)))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.norm1 = RMSNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.norm2 = RMSNorm(cfg.n_embd)
        self.ffn = SwiGLU(cfg)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin)
        x = x + self.ffn(self.norm2(x))
        return x


class AstronomyGPT(nn.Module):
    def __init__(self, cfg: ModelConfig, use_checkpointing: bool = False):
        super().__init__()
        self.cfg = cfg
        self.use_checkpointing = use_checkpointing
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.emb_drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layer)])
        self.norm_f = RMSNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)

        # Weight tying
        self.tok_emb.weight = self.lm_head.weight

        # RoPE cos/sin buffers (non-persistent: auto-rebuilt on load, zero checkpoint bloat)
        head_dim = cfg.n_embd // cfg.n_head
        cos, sin = build_rope_cache(cfg.block_size, head_dim, cfg.rope_base)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        for name, param in self.named_parameters():
            if name.endswith("proj.weight") or name.endswith("down_proj.weight"):
                nn.init.normal_(param, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, T = idx.shape
        cos = self.rope_cos[:, :, :T, :]
        sin = self.rope_sin[:, :, :T, :]

        x = self.emb_drop(self.tok_emb(idx))
        for block in self.blocks:
            if self.use_checkpointing and self.training:
                x = checkpoint(block, x, cos, sin, use_reentrant=False)
            else:
                x = block(x, cos, sin)

        x = self.norm_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-100)
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        tokenizer: Tokenizer,
        max_new_tokens: int = MAX_NEW_TOKENS,
        temperature: float = DEFAULT_TEMPERATURE,
        top_k: int = TOP_K,
        repetition_penalty: float = REPETITION_PENALTY,
        stop_on_newline: bool = True,
    ) -> List[int]:
        generated_ids: List[int] = []
        generated_text = ""

        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]

            if repetition_penalty != 1.0 and generated_ids:
                for tok_id in set(generated_ids[-24:]):
                    if logits[0, tok_id] < 0:
                        logits[0, tok_id] *= repetition_penalty
                    else:
                        logits[0, tok_id] /= repetition_penalty

            logits = logits / max(temperature, 1e-5)

            if top_k > 0:
                k = min(top_k, logits.size(-1))
                top_vals, _ = torch.topk(logits, k)
                logits[logits < top_vals[:, [-1]]] = float("-inf")

            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_id), dim=1)

            tok_int = next_id.item()
            generated_ids.append(tok_int)
            piece = tokenizer.decode([tok_int])
            generated_text += piece

            if USER_TAG in generated_text:
                break
            if stop_on_newline and "\n" in piece and generated_text.strip():
                break

        return generated_ids


# ==============================================================================
# 4. DATA HELPERS, SFT LOSS MASKING & BATCH SAMPLING
# ==============================================================================

def list_txt_files(directory: str) -> List[str]:
    return sorted(glob.glob(os.path.join(directory, "**", "*.txt"), recursive=True))


def load_chat_text(directory: str, shuffle_blocks: bool = True) -> Tuple[str, List[str]]:
    files = list_txt_files(directory)
    blocks: List[str] = []
    for path in files:
        with open(path, "r", encoding="utf-8") as f:
            content = f.read().strip()
            if content:
                for block in content.split("\n\n"):
                    b = block.strip()
                    if b:
                        blocks.append(b)
    if shuffle_blocks and len(blocks) > 1:
        rng = random.Random(42)
        rng.shuffle(blocks)
    return ("\n\n".join(blocks) + "\n") if blocks else "", files


def build_sft_dataset(chat_text: str, tokenizer: Tokenizer) -> Tuple[torch.Tensor, torch.Tensor, List[int]]:
    """
    Encodes chat dialogues line-by-line and builds a boolean SFT loss mask:
      - USER_TAG ('Sen: ...') lines -> False (masked as -100)
      - BOT_TAG prefix ('Bot:')     -> False
      - Bot reply content + '\\n'   -> True  (100% of training loss focuses here)
    Tracks Turn-1 dialogue opening indices for clean position-0 alignment.
    """
    all_ids: List[int] = []
    all_mask: List[bool] = []
    turn_starts: List[int] = []
    prev_blank = True

    for line in chat_text.splitlines(keepends=True):
        stripped = line.lstrip()
        if not stripped:
            prev_blank = True
            ids = tokenizer.encode(line).ids
            all_ids.extend(ids)
            all_mask.extend([False] * len(ids))
        elif stripped.startswith(BOT_TAG):
            prev_blank = False
            tag_ids = tokenizer.encode(BOT_TAG).ids
            reply_part = stripped[len(BOT_TAG):]
            reply_ids = tokenizer.encode(reply_part).ids
            all_ids.extend(tag_ids)
            all_mask.extend([False] * len(tag_ids))
            all_ids.extend(reply_ids)
            all_mask.extend([True] * len(reply_ids))
        elif stripped.startswith(USER_TAG):
            if prev_blank:
                turn_starts.append(len(all_ids))
            prev_blank = False
            ids = tokenizer.encode(stripped).ids
            all_ids.extend(ids)
            all_mask.extend([False] * len(ids))
        else:
            prev_blank = False
            ids = tokenizer.encode(line).ids
            all_ids.extend(ids)
            all_mask.extend([False] * len(ids))

    return (
        torch.tensor(all_ids, dtype=torch.long),
        torch.tensor(all_mask, dtype=torch.bool),
        turn_starts,
    )


def get_batch_memmap(
    data: np.memmap,
    start: int,
    end: int,
    block_size: int,
    batch_size: int,
    device: str,
) -> Tuple[torch.Tensor, torch.Tensor]:
    cur_block = min(block_size, (end - start) - 1)
    indices = torch.randint(start, end - cur_block, (batch_size,)).tolist()
    x = torch.stack([torch.from_numpy(data[i : i + cur_block].astype(np.int64)) for i in indices])
    y = torch.stack([torch.from_numpy(data[i + 1 : i + cur_block + 1].astype(np.int64)) for i in indices])
    return x.to(device, non_blocking=True), y.to(device, non_blocking=True)


def get_sft_batch(
    tokens: torch.Tensor,
    masks: torch.Tensor,
    block_size: int,
    batch_size: int,
    device: str,
    turn_starts: Optional[List[int]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    cur_block = min(block_size, len(tokens) - 1)
    max_ix = len(tokens) - cur_block
    valid_turns = [i for i in (turn_starts or []) if i < max_ix]

    xs, ys = [], []
    for slot in range(batch_size):
        use_turn = bool(valid_turns) and (slot < max(1, (batch_size * 3) // 4))
        for _ in range(10):
            i = valid_turns[torch.randint(len(valid_turns), (1,)).item()] if use_turn else torch.randint(max_ix, (1,)).item()
            y_slice = tokens[i + 1 : i + cur_block + 1].clone()
            m_slice = masks[i + 1 : i + cur_block + 1]
            if m_slice.any():
                y_slice[~m_slice] = -100
                xs.append(tokens[i : i + cur_block])
                ys.append(y_slice)
                break
        else:
            i = valid_turns[0] if valid_turns else 0
            y_slice = tokens[i + 1 : i + cur_block + 1].clone()
            y_slice[~masks[i + 1 : i + cur_block + 1]] = -100
            xs.append(tokens[i : i + cur_block])
            ys.append(y_slice)

    return torch.stack(xs).to(device), torch.stack(ys).to(device)


# ==============================================================================
# 5. CHECKPOINTING & TRAINING LOOPS
# ==============================================================================

def save_checkpoint(
    model: AstronomyGPT,
    path: str,
    step: int,
    loss_val: float,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> None:
    payload = {
        "arch": ARCH_TAG,
        "model_state": model.state_dict(),
        "config": asdict(model.cfg),
        "step": step,
        "loss": loss_val,
    }
    if optimizer is not None:
        payload["optimizer_state"] = optimizer.state_dict()
    torch.save(payload, path)


def load_checkpoint(
    path: str, device: str, use_checkpointing: bool = False
) -> Tuple[AstronomyGPT, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    if ckpt.get("arch") != ARCH_TAG:
        raise RuntimeError(
            f"Checkpoint '{path}' is from an older Polaris version ({ckpt.get('arch', 'v2')}). "
            f"Run Option 2 (Stage 1 from scratch) to build a new {MODEL_VERSION} brain!"
        )
    cfg = ModelConfig(**ckpt["config"])
    model = AstronomyGPT(cfg, use_checkpointing=use_checkpointing).to(device)
    model.load_state_dict(ckpt["model_state"])
    return model, ckpt


@torch.no_grad()
def evaluate_memmap(
    model: AstronomyGPT,
    data: np.memmap,
    val_start: int,
    val_end: int,
    device: str,
    eval_iters: int = 20,
) -> float:
    model.eval()
    losses = []
    with get_autocast_ctx(device):
        for _ in range(eval_iters):
            xb, yb = get_batch_memmap(data, val_start, val_end, model.cfg.block_size, MICRO_BATCH_SIZE, device)
            _, loss = model(xb, yb)
            losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


@torch.no_grad()
def evaluate_sft(
    model: AstronomyGPT,
    tokens: torch.Tensor,
    masks: torch.Tensor,
    device: str,
    turn_starts: Optional[List[int]] = None,
    eval_iters: int = 15,
) -> float:
    model.eval()
    losses = []
    with get_autocast_ctx(device):
        for _ in range(eval_iters):
            xb, yb = get_sft_batch(tokens, masks, model.cfg.block_size, CHAT_MICRO_BATCH, device, turn_starts)
            _, loss = model(xb, yb)
            losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


def run_pretrain_loop(
    model: AstronomyGPT,
    bin_path: str,
    total_steps: int,
    max_lr: float,
    device: str,
    save_path: str,
    start_step: int = 0,
    optimizer_state: Optional[dict] = None,
) -> None:
    data = np.memmap(bin_path, dtype=np.uint16, mode="r")
    n_tokens = len(data)
    split = int(0.98 * n_tokens)

    optimizer = torch.optim.AdamW(model.parameters(), lr=max_lr, weight_decay=0.1, betas=(0.9, 0.95))
    if optimizer_state is not None:
        optimizer.load_state_dict(optimizer_state)

    model.train()
    recent_losses = deque(maxlen=20)
    t0 = time.time()
    tokens_per_step = MICRO_BATCH_SIZE * GRAD_ACCUM_STEPS * model.cfg.block_size

    print(
        f"[Pre-train {MODEL_VERSION}] Device: {device.upper()} | Params: {model.num_parameters():,} | "
        f"Tokens: {n_tokens:,} | Checkpointing: {model.use_checkpointing} | Step {start_step}/{total_steps}"
    )
    print("[Pre-train] Tip: Press Ctrl+C anytime to safely save and resume later (Option 3).\n")

    current_step = start_step
    try:
        for step in range(start_step + 1, total_steps + 1):
            current_step = step
            lr = get_lr(step, total_steps, max_lr, PRETRAIN_WARMUP)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0

            for _ in range(GRAD_ACCUM_STEPS):
                xb, yb = get_batch_memmap(data, 0, split, model.cfg.block_size, MICRO_BATCH_SIZE, device)
                with get_autocast_ctx(device):
                    _, loss = model(xb, yb)
                    scaled_loss = loss / GRAD_ACCUM_STEPS
                scaled_loss.backward()
                step_loss += loss.item() / GRAD_ACCUM_STEPS

            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            recent_losses.append(step_loss)

            if step == start_step + 1 or step % PRETRAIN_EVAL_INTERVAL == 0 or step == total_steps:
                avg_train = sum(recent_losses) / len(recent_losses)
                val_loss = evaluate_memmap(model, data, split, n_tokens, device)
                elapsed = time.time() - t0
                seen_m = (step * tokens_per_step) / 1e6
                print(
                    f"Step {step:5d}/{total_steps} | Train: {avg_train:.4f} | Val: {val_loss:.4f} | "
                    f"LR: {lr:.6f} | Seen: {seen_m:.1f}M tok | {elapsed:.0f}s"
                )
                if device == "xpu":
                    torch.xpu.empty_cache()
                elif device == "cuda":
                    torch.cuda.empty_cache()

            if step % SAVE_INTERVAL == 0:
                save_checkpoint(model, save_path, step, sum(recent_losses) / len(recent_losses), optimizer)
                print(f"  [Auto-saved checkpoint at step {step}]")

    except KeyboardInterrupt:
        print(f"\n[Paused] Interrupted at step {current_step}. Saving checkpoint safely...")

    final_loss = sum(recent_losses) / len(recent_losses) if recent_losses else 0.0
    save_checkpoint(model, save_path, current_step, final_loss, optimizer)
    print(f"[Saved] Base model saved to '{save_path}' (step {current_step}).\n")


def run_chat_train_loop(
    model: AstronomyGPT,
    tokens: torch.Tensor,
    masks: torch.Tensor,
    steps: int,
    max_lr: float,
    device: str,
    save_path: str,
    turn_starts: Optional[List[int]] = None,
) -> None:
    use_val = len(tokens) >= model.cfg.block_size * 20
    if use_val:
        split = int(0.95 * len(tokens))
        train_tok, train_mask = tokens[:split], masks[:split]
        val_tok, val_mask = tokens[split:], masks[split:]
        train_starts = [i for i in (turn_starts or []) if i < split - model.cfg.block_size]
        val_starts = [i - split for i in (turn_starts or []) if i >= split and (i - split) < len(val_tok) - model.cfg.block_size]
    else:
        train_tok, train_mask, train_starts = tokens, masks, turn_starts
        val_tok, val_mask, val_starts = None, None, None

    optimizer = torch.optim.AdamW(model.parameters(), lr=max_lr, weight_decay=0.05)
    model.train()
    recent_losses = deque(maxlen=20)
    t0 = time.time()

    bot_tokens = int(masks.sum().item())
    print(
        f"[Stage 2 SFT] Device: {device.upper()} | Params: {model.num_parameters():,} | "
        f"Total tokens: {len(tokens):,} | Bot-only loss tokens: {bot_tokens:,}"
    )

    current_step = 0
    try:
        for step in range(1, steps + 1):
            current_step = step
            lr = get_lr(step, steps, max_lr, warmup_steps=min(60, steps // 10))
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            for _ in range(CHAT_GRAD_ACCUM):
                xb, yb = get_sft_batch(train_tok, train_mask, model.cfg.block_size, CHAT_MICRO_BATCH, device, train_starts)
                with get_autocast_ctx(device):
                    _, loss = model(xb, yb)
                    scaled_loss = loss / CHAT_GRAD_ACCUM
                scaled_loss.backward()
                step_loss += loss.item() / CHAT_GRAD_ACCUM

            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            recent_losses.append(step_loss)

            if step == 1 or step % CHAT_EVAL_INTERVAL == 0 or step == steps:
                avg_loss = sum(recent_losses) / len(recent_losses)
                msg = f"Step {step:4d}/{steps} | Train SFT: {avg_loss:.4f}"
                if val_tok is not None:
                    val_loss = evaluate_sft(model, val_tok, val_mask, device, val_starts)
                    msg += f" | Val SFT: {val_loss:.4f}"
                msg += f" | LR: {lr:.6f} | {time.time() - t0:.1f}s"
                print(msg)

            if step >= 200 and len(recent_losses) == 20:
                avg_loss = sum(recent_losses) / len(recent_losses)
                if avg_loss < EARLY_STOP_LOSS:
                    print(f"[Stage 2 SFT] Reached target loss ({avg_loss:.4f}). Stopping cleanly.")
                    break
    except KeyboardInterrupt:
        print(f"\n[Paused] Interrupted at step {current_step}. Saving chat model...")

    final_loss = sum(recent_losses) / len(recent_losses) if recent_losses else 0.0
    save_checkpoint(model, save_path, current_step, final_loss)
    print(f"[Saved] Chat model saved to '{save_path}' (step {current_step}, Train SFT: {final_loss:.4f}).\n")


# ==============================================================================
# 6. INTERACTIVE CHAT LOOP
# ==============================================================================

def run_chat(model: AstronomyGPT, tokenizer: Tokenizer, device: str) -> None:
    model.eval()
    temperature = DEFAULT_TEMPERATURE
    use_memory = True
    history: List[str] = []

    print(f"\n=== {AI_NAME} ({MODEL_VERSION}) is ready! (Memory: ON) ===")
    print("Commands: /quit (exit) | /reset (clear memory) | /memory (toggle memory) | /temp 0.3\n")

    while True:
        try:
            user_input = input(f"{USER_TAG} ").strip()
        except (KeyboardInterrupt, EOFError):
            break

        if not user_input:
            continue
        if user_input.lower() in ("/quit", "q"):
            break
        if user_input.lower() == "/reset":
            history.clear()
            print(f"[{AI_NAME}] Memory cleared.\n")
            continue
        if user_input.lower() == "/memory":
            use_memory = not use_memory
            history.clear()
            print(f"[{AI_NAME}] Multi-turn memory: {'ON' if use_memory else 'OFF'}\n")
            continue
        if user_input.lower().startswith("/temp"):
            parts = user_input.split()
            if len(parts) == 2:
                try:
                    temperature = max(0.05, min(2.0, float(parts[1])))
                    print(f"[{AI_NAME}] Temperature set to {temperature:.2f}.\n")
                except ValueError:
                    print(f"[{AI_NAME}] Usage: /temp 0.3\n")
            continue

        prompt_parts = history[-MAX_HISTORY_TURNS:] if use_memory else []
        prompt = "\n".join(prompt_parts + [f"{USER_TAG} {user_input}\n{BOT_TAG}"])
        input_ids = tokenizer.encode(prompt).ids
        if not input_ids:
            print(f"{AI_NAME}: (Empty input)\n")
            continue

        context = torch.tensor([input_ids], dtype=torch.long, device=device)
        new_ids = model.generate(context, tokenizer, temperature=temperature)
        reply = tokenizer.decode(new_ids).split(USER_TAG)[0].strip()

        print(f"{AI_NAME}: {reply}\n")
        if use_memory and reply:
            history.append(f"{USER_TAG} {user_input}\n{BOT_TAG} {reply}")


# ==============================================================================
# 7. MAIN MENU
# ==============================================================================

def main() -> None:
    os.makedirs(DATA_PRETRAIN_DIR, exist_ok=True)
    os.makedirs(DATA_CHAT_DIR, exist_ok=True)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    device = get_device()
    preset = PRESETS[MODEL_SIZE]

    print("==========================================================")
    print(f"  {AI_NAME} ({MODEL_VERSION}) | Profile: {MODEL_SIZE.upper()} | Device: {device.upper()}")
    print("==========================================================")
    print("  1 - Chat with Astronomy (load latest trained model)")
    print("  2 - Stage 1: Pre-train from scratch (data/pretrain/)")
    print("  3 - Stage 1 (Resume): Continue Pre-training from last save")
    print("  4 - Stage 2: Fine-tune with SFT Masking (data/chat/)")
    print("  5 - Quick Chat-Only training from scratch (data/chat/)")
    choice = input("Select an option (1/2/3/4/5): ").strip()

    if choice == "1":
        model_path = CHAT_MODEL_PATH if os.path.exists(CHAT_MODEL_PATH) else BASE_MODEL_PATH
        if not (os.path.exists(TOKENIZER_PATH) and os.path.exists(model_path)):
            print("[Error] No trained model found yet.")
            return
        tokenizer = load_bpe_tokenizer(TOKENIZER_PATH)
        model, ckpt = load_checkpoint(model_path, device, use_checkpointing=False)
        print(f"[Loaded] '{model_path}' (step {ckpt.get('step', '?')}, {model.num_parameters():,} params)")
        run_chat(model, tokenizer, device)

    elif choice == "2":
        pretrain_files = list_txt_files(DATA_PRETRAIN_DIR)
        chat_files = list_txt_files(DATA_CHAT_DIR)
        if not pretrain_files:
            print(f"[Error] No .txt files found in '{DATA_PRETRAIN_DIR}'. Run download_wiki.py / download_turkish_web.py first.")
            return

        tokenizer = train_bpe_tokenizer(pretrain_files, chat_files, preset["vocab_target"], TOKENIZER_PATH)
        build_pretrain_binary(pretrain_files, tokenizer, PRETRAIN_BIN_PATH)

        cfg = ModelConfig(
            vocab_size=tokenizer.get_vocab_size(),
            block_size=preset["block_size"],
            n_embd=preset["n_embd"],
            n_head=preset["n_head"],
            n_layer=preset["n_layer"],
            dropout=preset["dropout"],
        )
        model = AstronomyGPT(cfg, use_checkpointing=USE_GRAD_CHECKPOINTING).to(device)
        run_pretrain_loop(model, PRETRAIN_BIN_PATH, PRETRAIN_STEPS, PRETRAIN_LR, device, BASE_MODEL_PATH)

    elif choice == "3":
        if not (os.path.exists(BASE_MODEL_PATH) and os.path.exists(PRETRAIN_BIN_PATH)):
            print("[Error] No Stage 1 checkpoint found. Run option 2 first.")
            return
        model, ckpt = load_checkpoint(BASE_MODEL_PATH, device, use_checkpointing=USE_GRAD_CHECKPOINTING)
        start_step = ckpt.get("step", 0)
        opt_state = ckpt.get("optimizer_state")
        if start_step >= PRETRAIN_STEPS:
            print(f"[Info] Already at step {start_step}/{PRETRAIN_STEPS}. Increase PRETRAIN_STEPS to train further.")
            return
        run_pretrain_loop(
            model, PRETRAIN_BIN_PATH, PRETRAIN_STEPS, PRETRAIN_LR,
            device, BASE_MODEL_PATH, start_step=start_step, optimizer_state=opt_state,
        )

    elif choice == "4":
        if not (os.path.exists(BASE_MODEL_PATH) and os.path.exists(TOKENIZER_PATH)):
            print("[Error] Base model not found. Run Stage 1 (option 2) first.")
            return
        chat_text, chat_files = load_chat_text(DATA_CHAT_DIR)
        if not chat_text:
            print(f"[Error] Put your 'Sen:' / 'Bot:' .txt files inside '{DATA_CHAT_DIR}'.")
            return
        print(f"[Data] SFT Fine-tuning {MODEL_VERSION} on {len(chat_files)} chat file(s)...")
        tokenizer = load_bpe_tokenizer(TOKENIZER_PATH)
        model, _ = load_checkpoint(BASE_MODEL_PATH, device, use_checkpointing=USE_GRAD_CHECKPOINTING)
        tokens, masks, turn_starts = build_sft_dataset(chat_text, tokenizer)
        run_chat_train_loop(model, tokens, masks, CHAT_STEPS, CHAT_LR_FINETUNE, device, CHAT_MODEL_PATH, turn_starts)
        model.use_checkpointing = False
        run_chat(model, tokenizer, device)

    elif choice == "5":
        chat_text, chat_files = load_chat_text(DATA_CHAT_DIR)
        if not chat_text:
            print(f"[Error] Put your 'Sen:' / 'Bot:' .txt files inside '{DATA_CHAT_DIR}'.")
            return
        print(f"[Data] Quick chat-only SFT training on {len(chat_files)} file(s)...")
        tokenizer = train_bpe_tokenizer([], chat_files, preset["vocab_target"], TOKENIZER_PATH)
        tokens, masks, turn_starts = build_sft_dataset(chat_text, tokenizer)
        cfg = ModelConfig(
            vocab_size=tokenizer.get_vocab_size(),
            block_size=preset["block_size"],
            n_embd=preset["n_embd"],
            n_head=preset["n_head"],
            n_layer=preset["n_layer"],
            dropout=preset["dropout"],
        )
        model = AstronomyGPT(cfg, use_checkpointing=USE_GRAD_CHECKPOINTING).to(device)
        run_chat_train_loop(model, tokens, masks, CHAT_STEPS, CHAT_LR_SCRATCH, device, CHAT_MODEL_PATH, turn_starts)
        model.use_checkpointing = False
        run_chat(model, tokenizer, device)

    else:
        print("Invalid choice.")


if __name__ == "__main__":
    main()
