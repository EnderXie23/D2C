from dataclasses import dataclass


@dataclass
class dLLMCacheConfig:
    prompt_interval_steps: int = 1
    gen_interval_steps: int = 1
    rope_interval_steps: int = 1
    transfer_ratio: float = 0.0
    cfg_interval_steps: int = 1
    # TaylorSeer forecasting order: 0=disabled (default, behave like pure cache), 1=first-order, 2=second-order
    taylorseer_order: int = 0
    # layer id before which transfer is reduced
    abandon_layer_index: int = 16
    # enable dynamic decision of abandon layer
    enable_dynamic_abandon: bool = False
    # enable small positive transfer ratio before abandon layer
    enable_pre_abandon_transfer: bool = False
    # transfer ratio used before abandon layer when enabled
    pre_abandon_transfer_ratio: float = 0.0
    # cosine similarity threshold for dynamic abandon
    abandon_cosine_threshold: float = 0.99
    # minimal transfer ratio for the first layer
    lowest_transfer_ratio: float = 8 / 256
    # maximal transfer ratio used after abandon_layer_index
    highest_transfer_ratio: float = 0.25
