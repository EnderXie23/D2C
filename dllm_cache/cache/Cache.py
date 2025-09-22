import torch
from collections import defaultdict
from typing import Optional


class Singleton(type):
    _instances = {}

    def __call__(cls, *args, **kwargs):
        if cls not in cls._instances:
            cls._instances[cls] = super(Singleton, cls).__call__(*args, **kwargs)
        return cls._instances[cls]


class dLLMCache(metaclass=Singleton):
    gen_interval_steps: int
    prompt_interval_steps: int
    rope_interval_steps: int
    cfg_interval_steps: int
    prompt_length: int
    transfer_ratio: float
    taylorseer_order: int
    __cache: defaultdict
    __step_counter: defaultdict
    # store recent hidden states for TaylorSeer per layer_id -> list[Tensor]
    __ts_history: defaultdict

    @classmethod
    def new_instance(
        cls,
        prompt_interval_steps: int = 1,
        gen_interval_steps: int = 1,
        rope_interval_steps: int = 1,
        cfg_interval_steps: int = 1,
        transfer_ratio: float = 0.0,
        taylorseer_order: int = 0,
        abandon_layer_index: int = 16,
        enable_dynamic_abandon: bool = False,
        enable_pre_abandon_transfer: bool = False,
        pre_abandon_transfer_ratio: float = 0.0,
        abandon_cosine_threshold: float = 0.99,
        lowest_transfer_ratio: float = 8 / 256,
        highest_transfer_ratio: float = 0.25,
    ) -> "dLLMCache":
        ins = cls()
        setattr(ins, "prompt_interval_steps", prompt_interval_steps)
        setattr(ins, "gen_interval_steps", gen_interval_steps)
        setattr(ins, "rope_interval_steps", rope_interval_steps)
        setattr(ins, "cfg_interval_steps", cfg_interval_steps)
        setattr(ins, "transfer_ratio", transfer_ratio)
        setattr(ins, "taylorseer_order", taylorseer_order)
        setattr(ins, "abandon_layer_index", abandon_layer_index if not enable_dynamic_abandon else None)
        setattr(ins, "enable_dynamic_abandon", enable_dynamic_abandon)
        setattr(ins, "enable_pre_abandon_transfer", enable_pre_abandon_transfer)
        setattr(ins, "pre_abandon_transfer_ratio", pre_abandon_transfer_ratio)
        setattr(ins, "abandon_cosine_threshold", abandon_cosine_threshold)
        setattr(ins, "lowest_transfer_ratio", lowest_transfer_ratio)
        setattr(ins, "highest_transfer_ratio", highest_transfer_ratio)
        ins.init()
        return ins

    def init(self) -> None:
        self.__cache = defaultdict(
            lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
        )
        self.__step_counter = defaultdict(lambda: defaultdict(lambda: 0))
        self.__ts_history = defaultdict(lambda: defaultdict(list))
        self.rope_refresh_calls = 0

    def reset_cache(self, prompt_length: int = 0) -> None:
        self.init()
        torch.cuda.empty_cache()
        self.prompt_length = prompt_length
        self.cache_type = "no_cfg"

    def set_cache(
        self, layer_id: int, feature_name: str, features: torch.Tensor, cache_type: str
    ) -> None:
        self.__cache[self.cache_type][cache_type][layer_id][feature_name] = {
            0: features
        }

    def get_cache(
        self, layer_id: int, feature_name: str, cache_type: str
    ) -> torch.Tensor:
        output = self.__cache[self.cache_type][cache_type][layer_id][feature_name][0]
        return output

    def update_step(self, layer_id: int) -> None:
        self.__step_counter[self.cache_type][layer_id] += 1

    def refresh_gen(self, layer_id: int = 0) -> bool:
        return (self.current_step - 1) % self.gen_interval_steps == 0

    def refresh_prompt(self, layer_id: int = 0) -> bool:
        return (self.current_step - 1) % self.prompt_interval_steps == 0

    def refresh_cfg(self, layer_id: int = 0) -> bool:
        return (
            self.current_step - 1
        ) % self.cfg_interval_steps == 0 or self.current_step <= 5

    rope_refresh_calls = 0
    def refresh_rope(self, layer_id: int = 0) -> bool:
        self.rope_refresh_calls += 1
        return (self.rope_refresh_calls - 1) % self.rope_interval_steps == 0

    @property
    def current_step(self) -> int:
        return max(list(self.__step_counter[self.cache_type].values()), default=1)

    def __repr__(self):
        return f"USE dLLMCache"

    # ---------------- TaylorSeer utilities -----------------
    def push_ts_state(self, layer_id: int, tensor: torch.Tensor, kind: str = "mlp"):
        """Store latest hidden state (detached) for forecasting.

        kind: feature name bucket (e.g., 'mlp', 'attn'), independent histories.
        We keep only last 3 states to support up to 2nd order (need 3 points).
        Shape expected: (B, seq, dim) for a given layer.
        """
        hist = self.__ts_history[self.cache_type][(layer_id, kind)]
        hist.append(tensor.detach())
        # keep at most 3
        if len(hist) > 3:
            del hist[0:len(hist)-3]

    def get_ts_history(self, layer_id: int, kind: str = "mlp"):
        return self.__ts_history[self.cache_type][(layer_id, kind)]

    def forecast_next(self, layer_id: int, kind: str = "mlp") -> Optional[torch.Tensor]:
        """Return forecasted next hidden state using first or second order finite differences.

        If insufficient history or taylorseer disabled, returns None.
        Order 1: x_{t+1} = x_t + (x_t - x_{t-1})
        Order 2: x_{t+1} = x_t + (x_t - x_{t-1}) + 1/2 * ((x_t - x_{t-1}) - (x_{t-1}-x_{t-2}))
        (Assuming unit step size; crude extrapolation.)
        """
        order = getattr(self, "taylorseer_order", 0)
        if order <= 0:
            return None
        hist = self.get_ts_history(layer_id, kind)
        if order == 1 and len(hist) >= 2:
            x_tm1, x_t = hist[-2], hist[-1]
            return x_t + (x_t - x_tm1)
        if order >= 2 and len(hist) >= 3:
            x_t2, x_t1, x_t = hist[-3], hist[-2], hist[-1]
            d1 = x_t - x_t1
            d2 = x_t1 - x_t2
            return x_t + d1 + 0.5 * (d1 - d2)
        # fallback: try first order if second order insufficient history
        if len(hist) >= 2:
            x_tm1, x_t = hist[-2], hist[-1]
            return x_t + (x_t - x_tm1)
        return None
