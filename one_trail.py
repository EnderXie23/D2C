#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import time
from datetime import datetime
from dataclasses import asdict

import torch
from transformers import AutoModel, AutoTokenizer

from dllm_cache.cache import dLLMCache, dLLMCacheConfig
from dllm_cache.hooks import register_cache_LLaDA, logout_cache_LLaDA

# 如果你看到显存碎片报错，开启这一行有帮助
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# =====================
# Config
# =====================
MODEL_PATH = "/cephfs_yili/linzhuo/LLaDA1.5"
USE_CACHE = True

# dLLM-cache 参数
PROMPT_INTERVAL_STEPS = 100
GEN_INTERVAL_STEPS = 7
TRANSFER_RATIO = 0.25
TAYLORSEER_ORDER = 2  # 你之前示例里有用到

# 生成参数
GEN_LENGTH = 256
STEPS = 256
BLOCK_LENGTH = 8
MAX_CONTEXT_TOKENS = 2048

# 默认题目（GSM8K 风格）
DEFAULT_PROBLEM = (
    "A classroom has 28 students. If the teacher divides them into groups "
    "of 4 for a project, how many groups will there be? "
    "Show your reasoning and give the final numeric answer."
)

# =====================
# Helpers
# =====================
def now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def apply_chat_template(tokenizer, user_text: str) -> str:
    # 单轮对话：system + user
    msgs = [
        {"role": "system", "content": "You are a careful math problem solver. Think step by step and give the final numeric answer at the end."},
        {"role": "user", "content": user_text},
    ]
    return tokenizer.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)

def truncate_if_needed(tokenizer, text: str, max_tokens: int) -> str:
    ids = tokenizer(text)["input_ids"]
    if len(ids) <= max_tokens:
        return text
    # 简单截断（极少会触发，因为只有单轮）
    keep = tokenizer.convert_ids_to_tokens(ids[-max_tokens:])
    return tokenizer.convert_tokens_to_string(keep)

# =====================
# Main
# =====================
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 72)
    print(f"[{now_str()}] Loading model @ {MODEL_PATH}  (device={device})")
    model = (
        AutoModel.from_pretrained(
            MODEL_PATH,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        )
        .to(device)
        .eval()
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)

    # 注册/关闭 cache
    if USE_CACHE:
        dLLMCache.new_instance(
            **asdict(
                dLLMCacheConfig(
                    prompt_interval_steps=PROMPT_INTERVAL_STEPS,
                    gen_interval_steps=GEN_INTERVAL_STEPS,
                    transfer_ratio=TRANSFER_RATIO,
                    taylorseer_order=TAYLORSEER_ORDER,
                )
            )
        )
        register_cache_LLaDA(model, "model.transformer.blocks")
        print(f"[{now_str()}] dLLM-Cache ENABLED (prompt={PROMPT_INTERVAL_STEPS}, gen={GEN_INTERVAL_STEPS}, ratio={TRANSFER_RATIO})")
    else:
        # 确保没有残留 hook
        try:
            logout_cache_LLaDA(model, "model.transformer.blocks")
        except Exception:
            pass
        print(f"[{now_str()}] dLLM-Cache DISABLED")

    # 准备题目（你也可以改成从命令行读）
    problem = DEFAULT_PROBLEM
    print("-" * 72)
    print("Math Problem:")
    print(problem)
    print("-" * 72)

    # 构造输入
    e2e_t0 = time.time()
    formatted = apply_chat_template(tokenizer, problem)
    formatted = truncate_if_needed(tokenizer, formatted, MAX_CONTEXT_TOKENS)

    enc = tokenizer(
        formatted,
        return_tensors="pt",
        add_special_tokens=False,
    )
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc.get("attention_mask", torch.ones_like(input_ids)).to(device)

    # 如果启用缓存，重置一下（按你的接口习惯）
    if USE_CACHE:
        cache = dLLMCache()
        cache.reset_cache(input_ids.shape[1])

    # ======== 开始计时（模型生成用时）========
    gen_t0 = time.time()

    # 你项目里的 generate()（保持和你现有评测一致）
    from utils import generate
    gen_ids = generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        model=model,
        steps=STEPS,
        gen_length=GEN_LENGTH,
        block_length=BLOCK_LENGTH,
    )

    gen_t1 = time.time()
    # ======== 结束计时（模型生成用时）========

    # 解码
    text = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)[0].strip()

    e2e_t1 = time.time()

    # 统计
    gen_tokens = int(gen_ids.shape[-1]) if gen_ids is not None else 0
    gen_secs = gen_t1 - gen_t0
    e2e_secs = e2e_t1 - e2e_t0
    tps = (gen_tokens / gen_secs) if gen_secs > 0 else 0.0

    # 输出
    print("\n" + "=" * 72)
    print(f"LLaDA ({now_str()}):")
    print(text)
    print("-" * 72)
    print(f"Generated tokens: {gen_tokens}")
    print(f"Model generation time: {gen_secs:.3f} s")
    print(f"Tokens / second: {tps:.2f} tok/s")
    print(f"End-to-end time (encode→generate→decode): {e2e_secs:.3f} s")
    print("=" * 72)

    # 清理 hook（可选）
    if USE_CACHE:
        try:
            logout_cache_LLaDA(model, "model.transformer.blocks")
        except Exception:
            pass

if __name__ == "__main__":
    main()
