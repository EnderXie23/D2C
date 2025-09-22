import torch
from typing import Optional, Tuple
import torch.nn as nn
import types
from dllm_cache.cache import dLLMCache
import time


def log_to(file_path: str, content: str) -> None:
    """Append content to a log file."""
    with open(file_path, "a") as f:
        f.write(content + "\n")


def get_transfer_ratio(cache: dLLMCache, layer_id: int) -> float:
    """Return transfer ratio growing with layer depth."""
    lowest = getattr(cache, "lowest_transfer_ratio", 0.0)
    highest = getattr(cache, "highest_transfer_ratio", 0.0)
    abandon_idx = getattr(cache, "abandon_layer_index", 1)
    if abandon_idx <= 1:
        return highest
    slope = (highest - lowest) / max(abandon_idx - 1, 1)
    ratio = lowest + slope * (layer_id - 1)
    return max(lowest, min(ratio, highest))


def logout_cache_LLaDA(model: nn.Module, tf_block_module_key_name: str) -> None:
    """Restore original functions for transformer blocks, attention, and rotary embeddings."""
    target_module: Optional[nn.ModuleList] = None
    for name, module in model.named_modules():
        if name == tf_block_module_key_name:
            target_module = module
            break
    if target_module is None:
        return
    for tf_block in target_module:
        if hasattr(tf_block, "_old_forward"):
            tf_block.forward = tf_block._old_forward
            delattr(tf_block, "_old_forward")
        if hasattr(tf_block, "_old_attention"):
            tf_block.attention = tf_block._old_attention
            delattr(tf_block, "_old_attention")
        if hasattr(tf_block.rotary_emb, "_old_forward"):
            tf_block.rotary_emb.forward = tf_block.rotary_emb._old_forward
            delattr(tf_block.rotary_emb, "_old_forward")


def register_cache_LLaDA(model: nn.Module, tf_block_module_key_name: str) -> None:

    target_module: Optional[nn.ModuleList] = None
    for name, module in model.named_modules():
        if name == tf_block_module_key_name:
            target_module = module
    for tf_block in target_module:
        setattr(tf_block, "_old_forward", tf_block.forward)
        tf_block.forward = types.MethodType(cache_hook_feature, tf_block)
        setattr(tf_block, "_old_attention", tf_block.attention)
        tf_block.attention = types.MethodType(_attention, tf_block)
        setattr(tf_block.rotary_emb, "_old_forward", tf_block.rotary_emb.forward)
        tf_block.rotary_emb.forward = types.MethodType(
            RoPe_forward, tf_block.rotary_emb
)


def _attention(
    self,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attention_bias: Optional[torch.Tensor] = None,
    layer_past: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    use_cache: bool = False,
    q_index: torch.Tensor = None,
) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:

    B, q_len, C = q.size()
    B, k_len, C = k.size()
    B, v_len, C = v.size()
    dtype = k.dtype
    if self.q_norm is not None and self.k_norm is not None:
        q = self.q_norm(q).to(dtype=dtype)
        k = self.k_norm(k).to(dtype=dtype)
    q = q.view(B, q_len, self.config.n_heads, C // self.config.n_heads).transpose(1, 2)
    k = k.view(
        B, k_len, self.config.effective_n_kv_heads, C // self.config.n_heads
    ).transpose(1, 2)
    v = v.view(
        B, v_len, self.config.effective_n_kv_heads, C // self.config.n_heads
    ).transpose(1, 2)
    if layer_past is not None:
        past_key, past_value = layer_past
        k = torch.cat((past_key, k), dim=-2)
        v = torch.cat((past_value, v), dim=-2)
    present = (k, v) if use_cache else None
    query_len, key_len = q.shape[-2], k.shape[-2]
    if self.config.rope:
        q, k = self.rotary_emb(q, k, q_index=q_index)
    if attention_bias is not None:
        attention_bias = self._cast_attn_bias(
            attention_bias[:, :, key_len - query_len : key_len, :key_len], dtype
        )
    att = self._scaled_dot_product_attention(
        q,
        k,
        v,
        attn_mask=None,
        dropout_p=0.0 if not self.training else self.config.attention_dropout,
        is_causal=False,
    )
    att = att.transpose(1, 2).contiguous().view(B, q_len, C)
    return self.attn_out(att), present


def RoPe_forward(
    self, q: torch.Tensor, k: torch.Tensor, q_index: torch.Tensor = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    # Keep original precision toggle
    if self.config.rope_full_precision:
        q_, k_ = q.float(), k.float()
    else:
        q_, k_ = q, k

    with torch.autocast(q.device.type, enabled=False):
        # q_: [bs, nH, Lq, Hd], k_: [bs, nH, Lk, Hd]
        bs, nH, _, Hd = q_.shape
        _,   _, Lk, _ = k_.shape
        Lq = q_.shape[-2]

        # pos_sin/pos_cos expected shape: [1, 1, key_len, head_dim]
        pos_sin, pos_cos = self.get_rotary_embedding(Lk, q_.device)
        pos_sin = pos_sin.type_as(q_)
        pos_cos = pos_cos.type_as(q_)

        if q_index is not None:
            # q_index: [bs, Lq] (per-batch absolute positions into K timeline)
            if q_index.dtype != torch.long:
                q_index = q_index.long()

            # Collapse to [Lk, Hd] for efficient gather of sin/cos, then pick per-batch rows
            pos_sin2d = pos_sin.squeeze(0).squeeze(0)  # [Lk, Hd]
            pos_cos2d = pos_cos.squeeze(0).squeeze(0)  # [Lk, Hd]

            # Select per-batch rotary rows for the query length:
            # pos_*_sel: [bs, Lq, Hd] -> unsqueeze to [bs, 1, Lq, Hd]
            pos_sin_sel = pos_sin2d[q_index]  # advanced indexing supports [bs, Lq]
            pos_cos_sel = pos_cos2d[q_index]
            pos_sin_sel = pos_sin_sel.unsqueeze(1).contiguous()  # [bs, 1, Lq, Hd]
            pos_cos_sel = pos_cos_sel.unsqueeze(1).contiguous()  # [bs, 1, Lq, Hd]

            # Apply to Q directly (broadcast over heads)
            q_ = self.apply_rotary_pos_emb(pos_sin_sel, pos_cos_sel, q_)  # [bs, nH, Lq, Hd]

            # Gather K per-batch at q_index along seq-dim (dim=2)
            # Build an index tensor shaped like the target: [bs, nH, Lq, Hd]
            idx = q_index[:, None, :, None].expand(bs, nH, Lq, Hd)  # [bs, nH, Lq, Hd]
            k_sel = torch.gather(k_, dim=2, index=idx)  # [bs, nH, Lq, Hd]

            # Apply rotary to the selected K rows using the same pos_*_sel
            k_sel = self.apply_rotary_pos_emb(pos_sin_sel, pos_cos_sel, k_sel)  # [bs, nH, Lq, Hd]

            # Prepare/validate cache (same shape as k_)
            if not hasattr(self, "_k_rope_cache") or self._k_rope_cache is None \
               or self._k_rope_cache.shape != k_.shape \
               or self._k_rope_cache.device != k_.device \
               or self._k_rope_cache.dtype != k_.dtype:
                # If you need previously unfilled positions to be valid immediately,
                # replace the next line with a full RoPE application to k_ (slower):
                # self._k_rope_cache = self.apply_rotary_pos_emb(pos_sin, pos_cos, k_.clone())
                self._k_rope_cache = torch.empty_like(k_)  # positions not written remain undefined

            # Scatter the rotary-applied selected K rows back to the cache at q_index per batch
            self._k_rope_cache.scatter_(dim=2, index=idx, src=k_sel)

        else:
            # No sparse indexing: apply rotary to the full ranges
            pos_sin_q = pos_sin[:, :, Lk - Lq : Lk, :]  # [1,1,Lq,Hd]
            pos_cos_q = pos_cos[:, :, Lk - Lq : Lk, :]
            q_ = self.apply_rotary_pos_emb(pos_sin_q, pos_cos_q, q_)
            k_ = self.apply_rotary_pos_emb(pos_sin, pos_cos, k_)
            self._k_rope_cache = k_

    return q_.type_as(q), self._k_rope_cache.type_as(k)


def block_refresh_index(
    bs: int,
    gen_len: int,
    transfer_ratio: float,
    current_step: int,
    block_len: int,
    device: torch.device,
    layer_id: int = 0,
) -> torch.Tensor:
    """Select indices centered around the current block without using features."""
    num_replace = int(gen_len * transfer_ratio)
    if num_replace <= 0:
        return torch.empty(bs, 0, dtype=torch.long, device=device)
    current_block = (current_step - 1) // max(block_len, 1)
    block_center = current_block * block_len + block_len // 2
    start = max(0, min(block_center - num_replace // 2, gen_len - num_replace))
    indices = torch.arange(start, start + num_replace, device=device)
    # log_to(
    #     "/root/dllm/time_recording.txt",
    #     f"[L{layer_id}] Block refresh indices: {indices.tolist()}"
    # )
    return indices.unsqueeze(0).expand(bs, -1)


def cache_hook_feature(
    self,
    x: torch.Tensor,
    attention_bias: Optional[torch.Tensor] = None,
    layer_past: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    use_cache: bool = False,
) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
    feature_cache = dLLMCache()
    feature_cache.update_step(self.layer_id)
    prompt_length = feature_cache.prompt_length
    x_prompt = x[:, :prompt_length, :]
    x_gen = x[:, prompt_length:, :]
    refresh_gen = feature_cache.refresh_gen(layer_id=self.layer_id) or self.layer_id == 0
    refresh_prompt = feature_cache.refresh_prompt(layer_id=self.layer_id) or self.layer_id == 0
    bs, seq_len, dim = x.shape
    transfer_ratio = get_transfer_ratio(feature_cache, self.layer_id)
    transfer = transfer_ratio > 0 and transfer_ratio <= 1

    def attention(q, k, v, q_index: torch.Tensor = None):
        if self._activation_checkpoint_fn is not None:
            att, _ = self._activation_checkpoint_fn(
                self.attention,
                q,
                k,
                v,
                attention_bias,
                layer_past=layer_past,
                use_cache=use_cache,
                q_index=q_index,
            )
        else:
            att, _ = self.attention(
                q,
                k,
                v,
                attention_bias,
                layer_past=layer_past,
                use_cache=use_cache,
                q_index=q_index,
            )
        return att

    def compute_mlp(input_x):

        if self._activation_checkpoint_fn is not None:
            x = self._activation_checkpoint_fn(self.ff_norm, input_x)
        else:
            x = self.ff_norm(input_x)
        x, x_up = self.ff_proj(x), self.up_proj(x)
        if self._activation_checkpoint_fn is not None:
            x = self._activation_checkpoint_fn(self.act, x)
        else:
            x = self.act(x)
        x = x * x_up
        return self.ff_out(x)

    def project(x):
        x_normed = self.attn_norm(x)
        q = self.q_proj(x_normed)
        k = self.k_proj(x_normed)
        v = self.v_proj(x_normed)
        return q, k, v
    # Start time measurement
    start_time = time.perf_counter()
    if refresh_gen and refresh_prompt:
        # log_to(
        #     "/root/dllm/time_recording.txt",
        #     "Full Refresh."
        # )
        q, k, v = project(x)
        feature_cache.set_cache(
            layer_id=self.layer_id,
            feature_name="kv_cache",
            features={"k": k[:, :prompt_length, :], "v": v[:, :prompt_length, :]},
            cache_type="prompt",
        )
        feature_cache.set_cache(
            layer_id=self.layer_id,
            feature_name="kv_cache",
            features={"k": k[:, prompt_length:, :], "v": v[:, prompt_length:, :]},
            cache_type="gen",
        )
        att = attention(q, k, v)
        feature_cache.set_cache(
            layer_id=self.layer_id,
            feature_name="attn",
            features=att[:, :prompt_length, :],
            cache_type="prompt",
        )
        feature_cache.set_cache(
            layer_id=self.layer_id,
            feature_name="attn",
            features=att[:, prompt_length:, :],
            cache_type="gen",
        )

    elif refresh_gen and not refresh_prompt:
        # log_to(
        #     "/root/dllm/time_recording.txt",
        #     "Refresh gen."
        # )
        q, k_gen, v_gen = project(x_gen)
        feature_cache.set_cache(
            layer_id=self.layer_id,
            feature_name="kv_cache",
            features={"k": k_gen, "v": v_gen},
            cache_type="gen",
        )
        kv_cache_prompt = feature_cache.get_cache(
            layer_id=self.layer_id, feature_name="kv_cache", cache_type="prompt"
        )
        k = torch.cat([kv_cache_prompt["k"], k_gen], dim=1)
        v = torch.cat([kv_cache_prompt["v"], v_gen], dim=1)
        att_gen = attention(q, k, v)
        feature_cache.set_cache(
            layer_id=self.layer_id,
            feature_name="attn",
            features=att_gen,
            cache_type="gen",
        )
        att_prompt_cache = feature_cache.get_cache(
            layer_id=self.layer_id, feature_name="attn", cache_type="prompt"
        )
        att = torch.cat([att_prompt_cache, att_gen], dim=1)

    elif not refresh_gen and refresh_prompt:
        # log_to(
        #     "/root/dllm/time_recording.txt",
        #     "Refresh prompt."
        # )
        q_prompt, k_prompt, v_prompt = project(x_prompt)
        feature_cache.set_cache(
            layer_id=self.layer_id,
            feature_name="kv_cache",
            features={"k": k_prompt, "v": v_prompt},
            cache_type="prompt",
        )
        kv_cache_gen = feature_cache.get_cache(
            layer_id=self.layer_id, feature_name="kv_cache", cache_type="gen"
        )
        att_gen_cache = feature_cache.get_cache(
            layer_id=self.layer_id, feature_name="attn", cache_type="gen"
        )
        if transfer:
            # another time measurement
            start_time_1 = time.perf_counter()
            gen_len = kv_cache_gen["k"].shape[1]
            index = block_refresh_index(
                bs,
                gen_len,
                transfer_ratio,
                feature_cache.current_step,
                feature_cache.gen_interval_steps,
                x_gen.device,
                layer_id=self.layer_id,
            )
            index_expanded = index.unsqueeze(-1).expand(-1, -1, dim)
            x_gen_normed = self.attn_norm(x_gen)
            x_gen_selected = torch.gather(x_gen_normed, dim=1, index=index_expanded)
            q_gen_index = self.q_proj(x_gen_selected)
            k_gen_index = self.k_proj(x_gen_selected)
            v_gen_index = self.v_proj(x_gen_selected)
            kv_cache_gen["k"].scatter_(dim=1, index=index_expanded, src=k_gen_index)
            kv_cache_gen["v"].scatter_(dim=1, index=index_expanded, src=v_gen_index)
            feature_cache.set_cache(
                layer_id=self.layer_id,
                feature_name="kv_cache",
                features={"k": kv_cache_gen["k"], "v": kv_cache_gen["v"]},
                cache_type="gen",
            )
            # end time measurement
            end_time_1 = time.perf_counter()
            duration = end_time_1 - start_time_1
            # log_to(
            #     "/root/dllm/time_recording.txt",
            #     f"Transfer time: {duration:.6f} seconds"
            # )
        k = torch.cat([k_prompt, kv_cache_gen["k"]], dim=1)
        v = torch.cat([v_prompt, kv_cache_gen["v"]], dim=1)
        if transfer:
            q_prompt_gen_index = torch.cat([q_prompt, q_gen_index], dim=1)
            prompt_index = (
                torch.arange(prompt_length)
                .unsqueeze(0)
                .expand(bs, -1)
                .to(q_prompt_gen_index.device)
            )
            gen_index = index + prompt_length
            att_prompt_gen_index = attention(
                q_prompt_gen_index,
                k,
                v,
                q_index=torch.cat([prompt_index, gen_index], dim=1),
            )
            att_prompt = att_prompt_gen_index[:, :prompt_length, :]
            att_gen_index = att_prompt_gen_index[:, prompt_length:, :]
            att_gen_cache.scatter_(dim=1, index=index_expanded, src=att_gen_index)
            feature_cache.set_cache(
                layer_id=self.layer_id,
                feature_name="attn",
                features=att_gen_cache,
                cache_type="gen",
            )
        else:
            att_prompt = attention(
                q_prompt,
                k,
                v,
                q_index=torch.arange(prompt_length).unsqueeze(0).expand(bs, -1),
            )
        feature_cache.set_cache(
            layer_id=self.layer_id,
            feature_name="attn",
            features=att_prompt,
            cache_type="prompt",
        )
        att = torch.cat([att_prompt, att_gen_cache], dim=1)
    else:
        # log_to(
        #     "/root/dllm/time_recording.txt",
        #     "All hit."
        # )
        att_gen_cache = feature_cache.get_cache(
            layer_id=self.layer_id, feature_name="attn", cache_type="gen"
        )
        transfer_ratio = get_transfer_ratio(feature_cache, self.layer_id)
        transfer = transfer_ratio > 0 and transfer_ratio <= 1
        if transfer:
            start_time_1 = time.perf_counter()
            kv_cache_gen = feature_cache.get_cache(
                layer_id=self.layer_id, feature_name="kv_cache", cache_type="gen"
            )
            kv_cache_prompt = feature_cache.get_cache(
                layer_id=self.layer_id, feature_name="kv_cache", cache_type="prompt"
            )
            gen_len = kv_cache_gen["k"].shape[1]
            index = block_refresh_index(
                bs,
                gen_len,
                transfer_ratio,
                feature_cache.current_step,
                feature_cache.gen_interval_steps,
                x_gen.device,
                layer_id=self.layer_id,
            )
            index_expanded = index.unsqueeze(-1).expand(-1, -1, dim)
            x_gen_normed = self.attn_norm(x_gen)
            x_gen_selected = torch.gather(x_gen_normed, dim=1, index=index_expanded)
            q_gen_index = self.q_proj(x_gen_selected)
            k_gen_index = self.k_proj(x_gen_selected)
            v_gen_index = self.v_proj(x_gen_selected)
            kv_cache_gen["k"].scatter_(dim=1, index=index_expanded, src=k_gen_index)
            kv_cache_gen["v"].scatter_(dim=1, index=index_expanded, src=v_gen_index)
            feature_cache.set_cache(
                layer_id=self.layer_id,
                feature_name="kv_cache",
                features={"k": kv_cache_gen["k"], "v": kv_cache_gen["v"]},
                cache_type="gen",
            )
            k = torch.cat([kv_cache_prompt["k"], kv_cache_gen["k"]], dim=1)
            v = torch.cat([kv_cache_prompt["v"], kv_cache_gen["v"]], dim=1)
            att_gen_index = attention(q_gen_index, k, v, q_index=index + prompt_length)
            att_gen_cache.scatter_(dim=1, index=index_expanded, src=att_gen_index)
            feature_cache.set_cache(
                layer_id=self.layer_id,
                feature_name="attn",
                features=att_gen_cache,
                cache_type="gen",
            )
            end_time_1 = time.perf_counter()
            duration = end_time_1 - start_time_1
            # log_to(
            #     "/root/dllm/time_recording.txt",
            #     f"Transfer time: {duration:.6f} seconds",
            # )

        att_prompt_cache = feature_cache.get_cache(
            layer_id=self.layer_id, feature_name="attn", cache_type="prompt"
        )
        att = torch.cat([att_prompt_cache, att_gen_cache], dim=1)

    x = x + self.dropout(att)

    og_x = x
    x_prompt = x[:, :prompt_length, :]
    x_gen = x[:, prompt_length:, :]
    # end time measurement
    end_time = time.perf_counter()
    elapsed_time = end_time - start_time
    # log_to(
    #     "/root/dllm/time_recording.txt",
    #     f"[L{self.layer_id}] Time taken for attention: {elapsed_time:.6f} seconds"
    # )

    # start time measurement
    start_time = time.perf_counter()
    if refresh_gen and refresh_prompt:
        x = compute_mlp(x)
        feature_cache.set_cache(
            self.layer_id, "mlp", x[:, prompt_length:, :], cache_type="gen"
        )
        feature_cache.set_cache(
            self.layer_id, "mlp", x[:, :prompt_length, :], cache_type="prompt"
        )

    elif refresh_gen and not refresh_prompt:
        x_gen = compute_mlp(x_gen)
        feature_cache.set_cache(self.layer_id, "mlp", x_gen, cache_type="gen")
        x_prompt_cache = feature_cache.get_cache(
            self.layer_id, "mlp", cache_type="prompt"
        )
        x = torch.cat([x_prompt_cache, x_gen], dim=1)

    elif refresh_prompt and not refresh_gen:
        x_gen_cache = feature_cache.get_cache(self.layer_id, "mlp", cache_type="gen")
        if transfer:
            x_gen_selected = torch.gather(x_gen, dim=1, index=index_expanded)
            x_prompt_gen_index = torch.cat([x_prompt, x_gen_selected], dim=1)
            x_prompt_gen_index = compute_mlp(x_prompt_gen_index)
            x_prompt = x_prompt_gen_index[:, :prompt_length, :]
            x_gen_index = x_prompt_gen_index[:, prompt_length:, :]
            x_gen_cache.scatter_(dim=1, index=index_expanded, src=x_gen_index)
            feature_cache.set_cache(self.layer_id, "mlp", x_gen_cache, cache_type="gen")
        else:
            x_prompt = compute_mlp(x_prompt)
        feature_cache.set_cache(self.layer_id, "mlp", x_prompt, cache_type="prompt")
        x = torch.cat([x_prompt, x_gen_cache], dim=1)

    else:
        x_gen_cache = feature_cache.get_cache(self.layer_id, "mlp", cache_type="gen")
        if transfer:
            x_gen_selected = torch.gather(x_gen, dim=1, index=index_expanded)
            x_gen_index = compute_mlp(x_gen_selected)
            x_gen_cache.scatter_(dim=1, index=index_expanded, src=x_gen_index)
            feature_cache.set_cache(self.layer_id, "mlp", x_gen_cache, cache_type="gen")
        x_prompt_cache = feature_cache.get_cache(
            self.layer_id, "mlp", cache_type="prompt"
        )
        x = torch.cat([x_prompt_cache, x_gen_cache], dim=1)

    x = self.dropout(x)
    x = og_x + x
    
    # end time measurement
    end_time = time.perf_counter()
    elapsed_time = end_time - start_time
    # log_to(
    #     "/root/dllm/time_recording.txt",
    #     f"[L{self.layer_id}] Time taken for MLP: {elapsed_time:.6f} seconds"
    # )

    return x, None
