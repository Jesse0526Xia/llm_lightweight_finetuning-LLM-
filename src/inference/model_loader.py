"""
Quantized model loader.
Supports loading models in FP16, INT8, INT4, and NF4 quantization formats,
with optional LoRA adapter merging.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class ModelLoader:
    """Multi-format quantized model loading utility.

    Supports multiple precision levels for inference:
      - **FP16**: Full 16-bit precision (~14GB for 7B models)
      - **INT8**: 8-bit quantization (~8GB for 7B models)
      - **INT4/NF4**: 4-bit quantization (~5GB for 7B models)
      - **With Adapter**: Load base model + merge LoRA adapter weights

    Example:
        >>> loader = ModelLoader()
        >>> model = loader.load_fp16("Qwen/Qwen2.5-7B-Instruct")
        >>> model = loader.load_with_adapter("./base_model", "./my_lora_adapter")
    """

    # VRAM estimates (in GB) for a 7B parameter model at each precision
    VRAM_ESTIMATES_7B: Dict[str, float] = {
        "fp16": 14.0,
        "int8": 8.0,
        "int4": 5.0,
        "nf4": 6.5,
    }

    def __init__(
        self,
        device_map: str = "auto",
        trust_remote_code: bool = True,
    ) -> None:
        """Initialize the Model Loader.

        Args:
            device_map: Device mapping strategy ('auto', 'cuda', 'cpu', etc.)
            trust_remote_code: Whether to trust remote model code (needed for Qwen).
        """
        self.device_map = device_map
        self.trust_remote_code = trust_remote_code
        self._loaded_models: Dict[str, Any] = {}

    def load_fp16(
        self,
        model_path: str,
        max_memory: Optional[Dict[int, str]] = None,
    ) -> Any:
        """Load a model in FP16 (half precision) format.

        FP16 provides good quality with moderate memory usage.
        Suitable for GPUs with >=14GB VRAM.

        Args:
            model_path: HuggingFace model ID or local path to FP16 model.
            max_memory: Optional per-device max memory mapping.

        Returns:
            Loaded PyTorch model in FP16.
        """
        return self._load_base(
            model_path=model_path,
            dtype="float16",
            load_in_4bit=False,
            load_in_8bit=False,
            max_memory=max_memory,
        )

    def load_int8(
        self,
        model_path: str,
        max_memory: Optional[Dict[int, str]] = None,
    ) -> Any:
        """Load a model in INT8 quantized format.

        Uses bitsandbytes 8-bit linear quantization. Good balance of
        quality and memory efficiency for daily use.

        Args:
            model_path: HuggingFace model ID or local path.
            max_memory: Optional per-device max memory mapping.

        Returns:
            Loaded model in INT8 quantization.
        """
        return self._load_base(
            model_path=model_path,
            dtype="float16",  # Computation still uses fp16
            load_in_4bit=False,
            load_in_8bit=True,
            max_memory=max_memory,
        )

    def load_int4(
        self,
        model_path: str,
        quant_type: str = "nf4",
        double_quant: bool = True,
        max_memory: Optional[Dict[int, str]] = None,
    ) -> Any:
        """Load a model in 4-bit quantized format.

        Uses bitsandbytes NF4 or FP4 quantization. Most memory-efficient
        option suitable for resource-constrained environments.

        Args:
            model_path: HuggingFace model ID or local path.
            quant_type: 'nf4' (recommended) or 'fp4'.
            double_quant: Whether to enable double quantization (extra ~0.37bit saving).
            max_memory: Optional per-device max memory mapping.

        Returns:
            Loaded model in 4-bit quantization.
        """
        from transformers import BitsAndBytesConfig

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=quant_type,
            bnb_4bit_use_double_quant=double_quant,
            bnb_4bit_compute_dtype="float16",
        )

        return self._load_base(
            model_path=model_path,
            dtype="auto",
            load_in_4bit=True,
            load_in_8bit=False,
            quantization_config=bnb_config,
            max_memory=max_memory,
        )

    def load_with_adapter(
        self,
        base_path: str,
        adapter_path: str,
        base_dtype: str = "float16",
    ) -> Any:
        """Load a base model and fuse a LoRA adapter into it.

        Loads the base model at specified precision, then applies the LoRA
        adapter weights. The resulting model is ready for inference without
        any additional adapter handling at runtime.

        Args:
            base_path: Path to the base (pre-trained) model.
            adapter_path: Path to the trained LoRA adapter directory.
            base_dtype: Precision for loading the base model ('float16', etc.)

        Returns:
            Merged model with adapter weights fused in.
        """
        from peft import PeftModel

        print(f"[ModelLoader] Loading base model: {base_path}")
        base_model = self._load_base(
            model_path=base_path,
            dtype=base_dtype,
            load_in_4bit=False,
            load_in_8bit=False,
        )

        print(f"[ModelLoader] Loading LoRA adapter: {adapter_path}")
        model = PeftModel.from_pretrained(base_model, adapter_path)

        # Merge adapter into base model for efficient inference
        print("[ModelLoader] Merging adapter into base model...")
        merged_model = model.merge_and_unload()

        print("[ModelLoader] Model loaded and adapter merged successfully")
        return merged_model

    def load_tokenizer(self, model_path: str) -> Any:
        """Load the tokenizer for a given model path.

        Args:
            model_path: HuggingFace model ID or local path.

        Returns:
            Loaded tokenizer instance.
        """
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=self.trust_remote_code,
            padding_side="right",
        )

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        return tokenizer

    def _load_base(
        self,
        model_path: str,
        dtype: str = "auto",
        load_in_4bit: bool = False,
        load_in_8bit: bool = False,
        quantization_config: Optional[Any] = None,
        max_memory: Optional[Dict[int, str]] = None,
    ) -> Any:
        """Internal method to load a base model with specified configuration.

        Args:
            model_path: Model identifier or path.
            dtype: Torch data type string.
            load_in_4bit: Enable 4-bit quantization.
            load_in_8bit: Enable 8-bit quantization.
            quantization_config: Custom BitsAndBytesConfig if provided.
            max_memory: Device memory constraints.

        Returns:
            Loaded model instance.
        """
        from transformers import AutoModelForCausalLM

        kwargs: Dict[str, Any] = {
            "pretrained_model_name_or_path": model_path,
            "torch_dtype": dtype,
            "device_map": "auto" if not max_memory else None,
            "trust_remote_code": self.trust_remote_code,
        }

        if quantization_config is not None:
            kwargs["quantization_config"] = quantization_config
        elif load_in_4bit:
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype="bfloat16",
            )
        elif load_in_8bit:
            kwargs["load_in_8bit"] = True

        if max_memory:
            kwargs["max_memory"] = max_memory
            kwargs["device_map"] = "auto"

        print(f"[ModelLoader] Loading: {model_path} "
              f"(dtype={dtype}, 4bit={load_in_4bit}, 8bit={load_in_8bit})")

        model = AutoModelForCausalLM.from_pretrained(**kwargs)
        model.eval()  # Set to evaluation mode

        vram_estimate = self.estimate_vram(model_path, load_in_4bit)
        if vram_estimate:
            print(f"[ModelLoader] Estimated VRAM usage: ~{vram_estimate:.1f} GB")

        return model

    @staticmethod
    def estimate_vram(model_path: str, use_4bit: bool = False) -> Optional[float]:
        """Estimate VRAM requirement based on model size and precision.

        Provides rough estimates based on typical 7B model benchmarks.
        For accurate numbers, actual measurement should be used.

        Args:
            model_path: Model identifier (used to infer size from name).
            use_4bit: Whether 4-bit quantization is being used.

        Returns:
            Estimated VRAM in GB, or None if unable to estimate.
        """
        # Heuristic: try to extract parameter count from common model names
        import re

        match = re.search(r"(\d+)[Bb]", model_path)
        if match:
            params_b = int(match.group(1))
            if params_b <= 3:
                base_gb = 6
            elif params_b <= 7:
                base_gb = 14
            elif params_b <= 14:
                base_gb = 28
            else:
                base_gb = 56 * (params_b / 70)

            if use_4bit:
                return base_gb * 0.35
            else:
                return base_gb * 0.57  # fp16 ratio
        return None

    def check_gpu_available(self) -> Dict[str, Any]:
        """Check GPU availability and report specs.

        Returns:
            Dictionary with GPU information including availability, name, and memory.
        """
        info: Dict[str, Any] = {"available": False}

        if not HAS_TORCH:
            info["error"] = "PyTorch not installed"
            return info

        info["available"] = torch.cuda.is_available()
        if info["available"]:
            info["device_name"] = torch.cuda.get_device_name(0)
            info["device_count"] = torch.cuda.device_count()
            total_mem = torch.cuda.get_device_properties(0).total_mem
            info["total_vram_gb"] = round(total_mem / (1024**3), 1)
            info["free_vram_gb"] = round(
                torch.cuda.mem_get_info()[0] / (1024**3), 1
            )
        else:
            info["message"] = "No CUDA-capable GPU found. Will use CPU."

        return info
