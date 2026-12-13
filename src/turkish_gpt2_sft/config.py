"""Configuration dataclasses for Turkish GPT-2 LoRA SFT."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    """Architecture parameters for computing LoRA adapter budgets."""

    model_id: str
    n_layers: int
    d_model: int
    total_params: int

    def lora_trainable_params(self, rank: int = 32) -> int:
        # GPT-2 attention c_attn (d -> 3d), attention c_proj (d -> d), MLP c_proj (4d -> d)
        per_layer = rank * ((self.d_model + 3 * self.d_model) + (2 * self.d_model) + (5 * self.d_model))
        return self.n_layers * per_layer


TURKISH_GPT2_MEDIUM = ModelSpec("ytu-ce-cosmos/turkish-gpt2-medium", 24, 1024, 354_823_168)
TURKISH_GPT2_LARGE = ModelSpec("ytu-ce-cosmos/turkish-gpt2-large", 36, 1280, 774_030_080)


@dataclass(frozen=True)
class LoRASFTConfig:
    """Hyperparameters matching the Turkish GPT-2 LoRA training runs."""

    model_name: str = "ytu-ce-cosmos/turkish-gpt2-medium"
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.1
    target_modules: tuple[str, ...] = ("c_attn", "c_proj")
    learning_rate: float = 5e-5
    epochs: int = 5
    per_device_batch_size: int = 1
    gradient_accumulation_steps: int = 4
    warmup_steps: int = 500
    weight_decay: float = 0.01
