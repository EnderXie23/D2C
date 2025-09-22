from typing import Optional, Tuple

import torch
from transformers.cache_utils import Cache
from dllm_cache.cache import dLLMCache
import torch.nn as nn
import types


def logout_cache_Dream(model: nn.Module, tf_block_module_key_name: str) -> None:
    """Restore original functions for transformer blocks and attention modules."""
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
        if hasattr(tf_block.self_attn, "_old_forward"):
            tf_block.self_attn.forward = tf_block.self_attn._old_forward
            delattr(tf_block.self_attn, "_old_forward")

def register_cache_Dream(model: nn.Module, tf_block_module_key_name: str) -> None:
    target_module: Optional[nn.ModuleList] = None
    for name, module in model.named_modules():
        if name == tf_block_module_key_name:
            target_module = module
    for tf_block in target_module:
        setattr(tf_block, "_old_forward", tf_block.forward)
        tf_block.forward = types.MethodType(decoder_hook, tf_block)
        setattr(tf_block.self_attn, "_old_forward", tf_block.self_attn.forward)
        tf_block.self_attn.forward = types.MethodType(attention, tf_block.self_attn)
        setattr(tf_block.self_attn, "_k_rope_cache", None)


def get_transfer_ratio(cache: dLLMCache, layer_id: int) -> float:
    lowest = getattr(cache, "lowest_transfer_ratio", 0.0)
    highest = getattr(cache, "highest_transfer_ratio", 0.0)
    abandon_idx = getattr(cache, "abandon_layer_index", 1)
    if abandon_idx is None or abandon_idx <= 1:
        return highest
    slope = (highest - lowest) / max(abandon_idx - 1, 1)
    ratio = lowest + slope * (layer_id - 1)
    return max(lowest, min(ratio, highest))


def block_refresh_index(
    bs: int,
    gen_len: int,
    transfer_ratio: float,
    current_step: int,
    block_len: int,
    device: torch.device,
    layer_id: int = 0,
) -> torch.Tensor:
    num_replace = int(gen_len * transfer_ratio)
    if num_replace <= 0:
        return torch.empty(bs, 0, dtype=torch.long, device=device)
    current_block = (current_step - 1) // max(block_len, 1)
    block_center = current_block * block_len + block_len // 2
    start = max(0, min(block_center - num_replace // 2, gen_len - num_replace))
    indices = torch.arange(start, start + num_replace, device=device)
    return indices.unsqueeze(0).expand(bs, -1)


def decoder_hook(
    self,
    hidden_states: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_value: Optional[Tuple[torch.Tensor]] = None,
    output_attentions: Optional[bool] = False,
    use_cache: Optional[bool] = False,
    cache_position: Optional[torch.LongTensor] = None,
    position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    **kwargs,
) -> Tuple[torch.FloatTensor, Optional[Tuple[torch.FloatTensor, torch.FloatTensor]]]:
    residual = hidden_states
    x = hidden_states
    feature_cache = dLLMCache()
    feature_cache.update_step(self.self_attn.layer_idx)
    prompt_length = feature_cache.prompt_length
    refresh_gen = feature_cache.refresh_gen(layer_id=self.self_attn.layer_idx) or self.self_attn.layer_idx == 0
    refresh_prompt = feature_cache.refresh_prompt(layer_id=self.self_attn.layer_idx) or self.self_attn.layer_idx == 0
    x_prompt = x[:, :prompt_length]
    x_gen = x[:, prompt_length:]
    transfer_ratio = get_transfer_ratio(feature_cache, self.self_attn.layer_idx)
    bs, seq_len, dim = x.shape
    transfer = transfer_ratio > 0 and transfer_ratio <= 1
    transfer_index: Optional[torch.Tensor] = None
    index_hidden: Optional[torch.Tensor] = None
    index_att: Optional[torch.Tensor] = None

    def project(x):
        x_normed = self.input_layernorm(x)
        q = self.self_attn.q_proj(x_normed)
        k = self.self_attn.k_proj(x_normed)
        v = self.self_attn.v_proj(x_normed)
        return q, k, v

    def compute_mlp(x):
        x_norm = self.post_attention_layernorm(x)
        x = self.mlp(x_norm)
        return x

    if refresh_gen and refresh_prompt:
        q, k, v = project(x)
        feature_cache.set_cache(
            layer_id=self.self_attn.layer_idx,
            feature_name="kv_cache",
            features={"k": k[:, :prompt_length, :], "v": v[:, :prompt_length, :]},
            cache_type="prompt",
        )
        feature_cache.set_cache(
            layer_id=self.self_attn.layer_idx,
            feature_name="kv_cache",
            features={"k": k[:, prompt_length:, :], "v": v[:, prompt_length:, :]},
            cache_type="gen",
        )
        attn = self.self_attn(q, k, v, attention_mask, position_embeddings)
        feature_cache.set_cache(
            layer_id=self.self_attn.layer_idx,
            feature_name="attn",
            features=attn[:, :prompt_length, :],
            cache_type="prompt",
        )
        feature_cache.set_cache(
            layer_id=self.self_attn.layer_idx,
            feature_name="attn",
            features=attn[:, prompt_length:, :],
            cache_type="gen",
        )

    elif refresh_gen and not refresh_prompt:
        q_gen, k_gen, v_gen = project(x_gen)

        feature_cache.set_cache(
            layer_id=self.self_attn.layer_idx,
            feature_name="kv_cache",
            features={"k": k_gen, "v": v_gen},
            cache_type="gen",
        )
        kv_cache_prompt = feature_cache.get_cache(
            layer_id=self.self_attn.layer_idx,
            feature_name="kv_cache",
            cache_type="prompt",
        )
        k = torch.cat([kv_cache_prompt["k"], k_gen], dim=1)
        v = torch.cat([kv_cache_prompt["v"], v_gen], dim=1)
        gen_index = (
            (torch.arange(seq_len - prompt_length) + prompt_length)
            .unsqueeze(0)
            .expand(bs, -1)
            .to(q_gen.device)
        )
        attn_gen = self.self_attn(
            q_gen, k, v, attention_mask, position_embeddings, gen_index
        )

        feature_cache.set_cache(
            layer_id=self.self_attn.layer_idx,
            feature_name="attn",
            features=attn_gen,
            cache_type="gen",
        )
        att_prompt_cache = feature_cache.get_cache(
            layer_id=self.self_attn.layer_idx, feature_name="attn", cache_type="prompt"
        )
        attn = torch.cat([att_prompt_cache, attn_gen], dim=1)
    elif not refresh_gen and refresh_prompt:
        q_prompt, k_prompt, v_prompt = project(x_prompt)
        feature_cache.set_cache(
            layer_id=self.self_attn.layer_idx,
            feature_name="kv_cache",
            features={"k": k_prompt, "v": v_prompt},
            cache_type="prompt",
        )
        kv_cache_gen = feature_cache.get_cache(
            layer_id=self.self_attn.layer_idx, feature_name="kv_cache", cache_type="gen"
        )
        att_gen_cache = feature_cache.get_cache(
            layer_id=self.self_attn.layer_idx, feature_name="attn", cache_type="gen"
        )
        if transfer:
            x_gen_norm = self.input_layernorm(x_gen)
            v_gen = self.self_attn.v_proj(x_gen_norm)
            gen_len = kv_cache_gen["k"].shape[1]
            transfer_index = block_refresh_index(
                bs,
                gen_len,
                transfer_ratio,
                feature_cache.current_step,
                feature_cache.gen_interval_steps,
                x_gen.device,
                layer_id=self.self_attn.layer_idx,
            )
            index_hidden = transfer_index.unsqueeze(-1).expand(-1, -1, dim)
            x_gen_selected = torch.gather(x_gen_norm, dim=1, index=index_hidden)
            q_gen_index = self.self_attn.q_proj(x_gen_selected)
            k_gen_index = self.self_attn.k_proj(x_gen_selected)
            kv_cache_gen["v"] = v_gen
            key_dim = kv_cache_gen["k"].shape[-1]
            index_k = transfer_index.unsqueeze(-1).expand(-1, -1, key_dim)
            kv_cache_gen["k"].scatter_(dim=1, index=index_k, src=k_gen_index)
            feature_cache.set_cache(
                layer_id=self.self_attn.layer_idx,
                feature_name="kv_cache",
                features={"k": kv_cache_gen["k"], "v": kv_cache_gen["v"]},
                cache_type="gen",
            )
            index_att = transfer_index.unsqueeze(-1).expand(-1, -1, att_gen_cache.shape[-1])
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
            gen_index = transfer_index + prompt_length
            att_prompt_gen_index = self.self_attn(
                q_prompt_gen_index,
                k,
                v,
                attention_mask,
                position_embeddings,
                torch.cat([prompt_index, gen_index], dim=1),
            )
            att_prompt = att_prompt_gen_index[:, :prompt_length, :]
            att_gen_index = att_prompt_gen_index[:, prompt_length:, :]
            att_gen_cache.scatter_(dim=1, index=index_att, src=att_gen_index)
            feature_cache.set_cache(
                layer_id=self.self_attn.layer_idx,
                feature_name="attn",
                features=att_gen_cache,
                cache_type="gen",
            )
        else:
            att_prompt = self.self_attn(
                q_prompt,
                k,
                v,
                attention_mask,
                position_embeddings,
                torch.arange(prompt_length).unsqueeze(0).expand(bs, -1),
            )
        feature_cache.set_cache(
            layer_id=self.self_attn.layer_idx,
            feature_name="attn",
            features=att_prompt,
            cache_type="prompt",
        )
        attn = torch.cat([att_prompt, att_gen_cache], dim=1)
    else:
        att_gen_cache = feature_cache.get_cache(
            layer_id=self.self_attn.layer_idx, feature_name="attn", cache_type="gen"
        )
        if transfer:
            x_gen_norm = self.input_layernorm(x_gen)
            v_gen = self.self_attn.v_proj(x_gen_norm)
            kv_cache_gen = feature_cache.get_cache(
                layer_id=self.self_attn.layer_idx,
                feature_name="kv_cache",
                cache_type="gen",
            )
            kv_cache_prompt = feature_cache.get_cache(
                layer_id=self.self_attn.layer_idx,
                feature_name="kv_cache",
                cache_type="prompt",
            )
            gen_len = kv_cache_gen["k"].shape[1]
            transfer_index = block_refresh_index(
                bs,
                gen_len,
                transfer_ratio,
                feature_cache.current_step,
                feature_cache.gen_interval_steps,
                x_gen.device,
                layer_id=self.self_attn.layer_idx,
            )
            index_hidden = transfer_index.unsqueeze(-1).expand(-1, -1, dim)
            x_gen_selected = torch.gather(x_gen_norm, dim=1, index=index_hidden)
            q_gen_index = self.self_attn.q_proj(x_gen_selected)
            k_gen_index = self.self_attn.k_proj(x_gen_selected)
            kv_cache_gen["v"] = v_gen
            key_dim = kv_cache_gen["k"].shape[-1]
            index_k = transfer_index.unsqueeze(-1).expand(-1, -1, key_dim)
            kv_cache_gen["k"].scatter_(dim=1, index=index_k, src=k_gen_index)
            feature_cache.set_cache(
                layer_id=self.self_attn.layer_idx,
                feature_name="kv_cache",
                features={"k": kv_cache_gen["k"], "v": kv_cache_gen["v"]},
                cache_type="gen",
            )
            k = torch.cat([kv_cache_prompt["k"], kv_cache_gen["k"]], dim=1)
            v = torch.cat([kv_cache_prompt["v"], kv_cache_gen["v"]], dim=1)
            index_att = transfer_index.unsqueeze(-1).expand(-1, -1, att_gen_cache.shape[-1])
            gen_index = transfer_index + prompt_length
            att_gen_index = self.self_attn(
                q_gen_index, k, v, attention_mask, position_embeddings, gen_index
            )
            att_gen_cache.scatter_(dim=1, index=index_att, src=att_gen_index)
            feature_cache.set_cache(
                layer_id=self.self_attn.layer_idx,
                feature_name="attn",
                features=att_gen_cache,
                cache_type="gen",
            )
        att_prompt_cache = feature_cache.get_cache(
            layer_id=self.self_attn.layer_idx, feature_name="attn", cache_type="prompt"
        )
        attn = torch.cat([att_prompt_cache, att_gen_cache], dim=1)

    x = residual + attn
    residual = x
    x_prompt = x[:, :prompt_length]
    x_gen = x[:, prompt_length:]

    if refresh_gen and refresh_prompt:
        x = compute_mlp(x)
        feature_cache.set_cache(
            self.self_attn.layer_idx, "mlp", x[:, prompt_length:, :], cache_type="gen"
        )
        feature_cache.set_cache(
            self.self_attn.layer_idx,
            "mlp",
            x[:, :prompt_length, :],
            cache_type="prompt",
        )
    elif refresh_gen and not refresh_prompt:
        x_gen = compute_mlp(x_gen)
        feature_cache.set_cache(
            self.self_attn.layer_idx, "mlp", x_gen, cache_type="gen"
        )
        x_prompt_cache = feature_cache.get_cache(
            self.self_attn.layer_idx, "mlp", cache_type="prompt"
        )
        x = torch.cat([x_prompt_cache, x_gen], dim=1)
    elif not refresh_gen and refresh_prompt:
        x_gen_cache = feature_cache.get_cache(
            self.self_attn.layer_idx, "mlp", cache_type="gen"
        )
        if transfer:
            x_gen_selected = torch.gather(x_gen, dim=1, index=index_hidden)
            x_prompt_gen_index = torch.cat([x_prompt, x_gen_selected], dim=1)
            x_prompt_gen_index = compute_mlp(x_prompt_gen_index)
            x_prompt = x_prompt_gen_index[:, :prompt_length, :]
            x_gen_index = x_prompt_gen_index[:, prompt_length:, :]
            x_gen_cache.scatter_(dim=1, index=index_hidden, src=x_gen_index)
            feature_cache.set_cache(
                self.self_attn.layer_idx, "mlp", x_gen_cache, cache_type="gen"
            )
        else:
            x_prompt = compute_mlp(x_prompt)
        feature_cache.set_cache(
            self.self_attn.layer_idx, "mlp", x_prompt, cache_type="prompt"
        )
        x = torch.cat([x_prompt, x_gen_cache], dim=1)
    else:
        x_gen_cache = feature_cache.get_cache(
            self.self_attn.layer_idx, "mlp", cache_type="gen"
        )
        if transfer:
            x_gen_selected = torch.gather(x_gen, dim=1, index=index_hidden)
            x_gen_index = compute_mlp(x_gen_selected)
            x_gen_cache.scatter_(dim=1, index=index_hidden, src=x_gen_index)
            feature_cache.set_cache(
                self.self_attn.layer_idx, "mlp", x_gen_cache, cache_type="gen"
            )
        x_prompt_cache = feature_cache.get_cache(
            self.self_attn.layer_idx, "mlp", cache_type="prompt"
        )
        x = torch.cat([x_prompt_cache, x_gen_cache], dim=1)

    x = residual + x
    outputs = (x,)
    return outputs


def attention(
    self,
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    q_index: torch.Tensor = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
    bsz, q_len, _ = query_states.size()
    bsz, k_len, _ = key_states.size()
    query_states = query_states.view(
        bsz, q_len, self.num_heads, self.head_dim
    ).transpose(1, 2)
    key_states = key_states.view(
        bsz, k_len, self.num_key_value_heads, self.head_dim
    ).transpose(1, 2)
    value_states = value_states.view(
        bsz, k_len, self.num_key_value_heads, self.head_dim
    ).transpose(1, 2)

    cos, sin = position_embeddings
    query_states, key_states = apply_rotary_pos_emb(
        self, query_states, key_states, cos, sin, q_index
    )

    key_states = repeat_kv(key_states, self.num_key_value_groups)
    value_states = repeat_kv(value_states, self.num_key_value_groups)
    if query_states.device.type == "cuda" and attention_mask is not None:
        query_states = query_states.contiguous()
        key_states = key_states.contiguous()
        value_states = value_states.contiguous()
    attn_output = torch.nn.functional.scaled_dot_product_attention(
        query_states,
        key_states,
        value_states,
        attn_mask=None,
        dropout_p=self.attention_dropout if self.training else 0.0,
        is_causal=False,
    )

    attn_output = attn_output.transpose(1, 2).contiguous()
    attn_output = attn_output.view(bsz, q_len, self.hidden_size)

    attn_output = self.o_proj(attn_output)

    return attn_output


def apply_rotary_pos_emb(self, q, k, cos, sin, q_index=None, unsqueeze_dim=1):
    def rotate_half(x):
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim=-1)

    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    if q_index is not None:
        bs, _ = q_index.shape
        q_embed = []
        if cos.shape[0] != q_index.shape[0] or sin.shape[0] != q_index.shape[0]:
            cos = cos.repeat(q_index.shape[0] // cos.shape[0], 1, 1, 1)
            sin = sin.repeat(q_index.shape[0] // sin.shape[0], 1, 1, 1)
        for i in range(bs):
            q_i = (q[i].squeeze(0) * cos[i, :, q_index[i]]) + (
                rotate_half(q[i].squeeze(0)) * sin[i, :, q_index[i]]
            )
            q_embed.append(q_i.unsqueeze(0))
        q_embed = torch.cat(q_embed, dim=0)
    else:
        q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed

def apply_rotary_pos_emb_c(self, q, k, cos, sin, q_index=None, unsqueeze_dim=1):
    def rotate_half(x):
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim=-1)

    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)

    # -------- Q embedding --------
    if q_index is not None:
        bs, _ = q_index.shape
        q_embed = []
        if cos.shape[0] != q_index.shape[0] or sin.shape[0] != q_index.shape[0]:
            cos = cos.repeat(q_index.shape[0] // cos.shape[0], 1, 1, 1)
            sin = sin.repeat(q_index.shape[0] // sin.shape[0], 1, 1, 1)
        for i in range(bs):
            q_i = (q[i].squeeze(0) * cos[i, :, q_index[i]]) + (
                rotate_half(q[i].squeeze(0)) * sin[i, :, q_index[i]]
            )
            q_embed.append(q_i.unsqueeze(0))
        q_embed = torch.cat(q_embed, dim=0)
    else:
        q_embed = (q * cos) + (rotate_half(q) * sin)

    # -------- K embedding with simple cache --------
    if (
        hasattr(self, "_k_rope_cache")
        and self._k_rope_cache is not None
        and self._k_rope_cache.shape == k.shape
        and self._k_rope_cache.device == k.device
        and self._k_rope_cache.dtype == k.dtype
    ):
        k_embed = self._k_rope_cache
    else:
        k_embed = (k * cos) + (rotate_half(k) * sin)
        # store into cache
        self._k_rope_cache = k_embed

    return q_embed, k_embed


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(
        batch, num_key_value_heads, n_rep, slen, head_dim
    )
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
