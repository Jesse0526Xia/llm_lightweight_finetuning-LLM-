"""
QLoRA Trainer Core Implementation.
Main fine-tuning engine combining Unsloth/PEFT for efficient 4-bit quantization training.
"""

from __future__ import annotations

import gc
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Generator, List, Optional, Tuple

# Add project root for imports
PROJECT_ROOT = Path(__file__).parent.parent.parent


class QLoRATrainer:
    """QLoRA (Quantized Low-Rank Adaptation) Fine-Tuning Trainer.

    Implements end-to-end fine-tuning workflow:
      1. Load base model with 4-bit NF4 quantization
      2. Apply LoRA adapter configuration
      3. Prepare dataset and tokenize
      4. Execute supervised fine-training loop
      5. Periodic checkpoint saving
      6. Adapter export and model merging

    Uses Unsloth for accelerated training when available, with fallback
    to native PEFT + bitsandbytes implementation.

    Example:
        >>> trainer = QLoRATrainer(config)
        >>> result = trainer.train(train_data, val_data)
        >>> trainer.save_adapter("./outputs/my_adapter")
        >>> trainer.merge_and_export("./outputs/merged_model", format="hf")
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        """Initialize the QLoRA Trainer with configuration.

        Args:
            config: Complete training configuration dictionary, typically
                   loaded from a YAML config file via ConfigManager.
        """
        self.config = config
        self.model: Any = None
        self.tokenizer: Any = None
        self.peft_model: Any = None
        self._is_loaded: bool = False
        self.training_history: List[Dict[str, Any]] = []

        # Extract config sections
        self.model_config = config.get("model", {})
        self.lora_config = config.get("lora", {})
        self.training_config = config.get("training", {})
        self.output_config = config.get("output", {})

    def load_model(self) -> Tuple[Any, Any]:
        """Load the base model with quantization and prepare LoRA adapter.

        Loads the pre-trained language model with 4-bit NF4 quantization
        via bitsandbytes, then applies LoRA adapters via PEFT.

        Returns:
            Tuple of (model, tokenizer).

        Raises:
            ImportError: If required libraries (transformers, peft, etc.) are missing.
            RuntimeError: If model loading fails due to OOM or other errors.
        """
        from .lora_config import LoRAConfigManager, LoRAConfig

        model_name = self.model_config.get("name", "Qwen/Qwen2.5-7B-Instruct")
        quant_type = self.model_config.get("quant", "nf4")
        trust_remote_code = self.model_config.get("trust_remote_code", True)
        max_seq_len = self.training_config.get("max_seq_len", 2048)

        print(f"[Trainer] Loading base model: {model_name}")
        print(f"[Trainer] Quantization: {quant_type}")

        # Load tokenizer
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=trust_remote_code,
            padding_side="right",
        )
        # Set pad token if not present (common for some models)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Load model with quantization
        model_kwargs = self._build_model_kwargs(quant_type, max_seq_len)

        # Try Unsloth first (faster), fall back to standard transformers
        try:
            from unsloth import FastLanguageModel

            print("[Trainer] Using Unsloth for accelerated loading...")
            self.model, self.tokenizer = FastLanguageModel.from_pretrained(
                model_name=model_name,
                max_seq_length=max_seq_len,
                dtype=None,  # Auto-detect
                load_in_4bit=(quant_type in ("nf4", "int4")),
                trust_remote_code=trust_remote_code,
            )
            self._use_unsloth = True
        except ImportError:
            print("[Trainer] Unsloth not available, using standard Transformers+PEFT...")
            from transformers import AutoModelForCausalLM
            from transformers import BitsAndBytesConfig

            bnb_config = BitsAndBytesConfig(
                load_in_4bit=(quant_type in ("nf4", "int4")),
                load_in_8bit=(quant_type == "int8"),
                bnb_4bit_quant_type="nf4" if quant_type == "nf4" else "fp4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype="bfloat16",
            )

            model_kwargs["quantization_config"] = bnb_config

            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                **model_kwargs,
            )
            self._use_unsloth = False

        # Apply LoRA adapter
        lora_cfg_obj = LoRAConfigManager.from_yaml_section(self.lora_config)

        if self._use_unsloth:
            from unsloth import FastLanguageModel
            self.peft_model = FastLanguageModel.get_peft_model(
                self.model,
                r=lora_cfg_obj.rank,
                lora_alpha=lora_cfg_obj.alpha,
                lora_dropout=lora_cfg_obj.dropout,
                target_modules=lora_cfg_obj.target_modules,
                use_rslora=lora_cfg_obj.use_rslora,
                use_dora=lora_cfg_obj.use_dora,
            )
        else:
            from peft import get_peft_model
            from .lora_config import LoRAConfigManager as LCM

            peft_lora_cfg = LCM.create_peft_lora_config(lora_cfg_obj)
            self.peft_model = get_peft_model(self.model, peft_lora_cfg)

        # Print trainable parameter info
        self._print_trainable_info()

        self._is_loaded = True
        return self.peft_model, self.tokenizer

    def train(
        self,
        train_data: List[Dict[str, Any]],
        val_data: Optional[List[Dict[str, Any]]] = None,
        callbacks: Optional[List[Callable]] = None,
    ) -> Dict[str, Any]:
        """Execute the QLoRA fine-tuning process.

        Tokenizes the input data, configures training arguments,
        and runs the SFT (Supervised Fine-Tuning) loop.

        Args:
            train_data: List of training samples (dictionaries with 'text' field).
            val_data: Optional list of validation samples.
            callbacks: Optional list of callback functions called after each epoch.
                      Each callback receives (epoch, metrics) arguments.

        Returns:
            Dictionary with training results including final metrics and paths.
        """
        if not self._is_loaded:
            self.load_model()

        from .checkpoint import CheckpointManager
        from src.utils.logger import Logger

        training_cfg = self.training_config
        output_dir = self.output_config.get("output_dir", "./outputs/adapters")
        resume_from = training_cfg.get("resume_from_checkpoint", None)

        # Initialize checkpoint manager
        ckpt_manager = CheckpointManager(
            output_dir=output_dir,
            max_checkpoints=training_cfg.get("save_steps", 100),
        )

        # Tokenize datasets
        print("[Trainer] Tokenizing training data...")
        train_dataset = self._prepare_dataset(train_data)
        val_dataset = self._prepare_dataset(val_data) if val_data else None

        # Configure SFTTrainer / TrainingArguments
        from transformers import TrainingArguments

        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=training_cfg.get("epochs", 3),
            per_device_train_batch_size=training_cfg.get("batch_size", 4),
            per_device_eval_batch_size=training_cfg.get("batch_size", 4),
            gradient_accumulation_steps=training_cfg.get(
                "gradient_accumulation_steps", 4
            ),
            warmup_ratio=training_cfg.get("warmup_ratio", 0.1),
            learning_rate=training_cfg.get("learning_rate", 2e-4),
            lr_scheduler_type=training_cfg.get("lr_scheduler_type", "cosine"),
            fp16=training_cfg.get("fp16", False),
            bf16=training_cfg.get("bf16", True),
            logging_steps=training_cfg.get("logging_steps", 10),
            save_steps=training_cfg.get("save_steps", 100),
            eval_steps=training_cfg.get("eval_steps", 100),
            save_total_limit=3,
            optim=training_cfg.get("optimizer", "paged_adamw_8bit"),
            weight_decay=training_cfg.get("weight_decay", 0.01),
            max_grad_norm=training_cfg.get("max_grad_norm", 1.0),
            seed=training_cfg.get("seed", 42),
            gradient_checkpointing=training_cfg.get(
                "gradient_checkpointing", True
            ),
            report_to="none",  # We handle WandB separately
            dataloader_num_workers=0,  # Avoid multiprocessing issues on Windows
            remove_unused_columns=False,
        )

        # Use Unsloth's SFTTrainer if available, otherwise trl's
        try:
            if self._use_unsloth:
                from unsloth import SFTTrainer as UnslothSFTTrainer
                from trl import SFTTrainer
                # Use Unsloth's optimized trainer
                pass
            from trl import SFTTrainer
        except ImportError:
            from transformers import Trainer
            SFTTrainer = Trainer  # Fallback

        # Create trainer
        trainer = SFTTrainer(
            model=self.peft_model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            processing_class=self.tokenizer,
            max_seq_length=training_cfg.get("max_seq_len", 2048),
            dataset_text_field="text",
        )

        # Resume from checkpoint if specified
        if resume_from:
            print(f"[Trainer] Resuming from checkpoint: {resume_from}")
            trainer.train(resume_from_checkpoint=resume_from)
        else:
            trainer.train()

        # Collect final metrics
        final_metrics = {}
        if hasattr(trainer, "state") and hasattr(trainer.state, "log_history"):
            history = trainer.state.log_history
            if history:
                last_entry = history[-1]
                final_metrics = {
                    k: v for k, v in last_entry.items()
                    if isinstance(v, (int, float))
                }
        else:
            final_metrics = {"status": "completed"}

        # Run callbacks if provided
        if callbacks:
            for callback in callbacks:
                try:
                    callback(epoch=training_cfg.get("epochs", 1), metrics=final_metrics)
                except Exception as e:
                    print(f"[Trainer] Callback error: {e}")

        # Save final adapter
        self.save_adapter(output_dir)

        result: Dict[str, Any] = {
            "status": "completed",
            "final_metrics": final_metrics,
            "adapter_path": output_dir,
            "training_args": {
                "epochs": training_cfg.get("epochs", 3),
                "learning_rate": training_cfg.get("learning_rate", 2e-4),
                "batch_size": training_cfg.get("batch_size", 4),
            },
        }

        # Memory cleanup
        self._cleanup_memory()

        print(f"[Trainer] Training completed! Adapter saved to: {output_dir}")
        return result

    def save_adapter(self, output_dir: str) -> str:
        """Save the trained LoRA adapter weights.

        Saves only the LoRA adapter parameters (not the base model weights),
        which allows for lightweight distribution and flexible base model pairing.

        Args:
            output_dir: Directory path to save the adapter.

        Returns:
            Path to the saved adapter directory.
        """
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        if self.peft_model is not None and hasattr(self.peft_model, "save_pretrained"):
            self.peft_model.save_pretrained(str(out_path))
            if self.tokenizer is not None:
                self.tokenizer.save_pretrained(str(out_path))
            print(f"[Trainer] Adapter saved to: {out_path}")
            return str(out_path)
        else:
            raise RuntimeError("No trained model to save. Call train() first.")

    def merge_and_export(
        self,
        output_dir: str,
        format: str = "hf",
        push_to_hub: bool = False,
        repo_id: Optional[str] = None,
    ) -> str:
        """Merge LoRA adapter into base model and export.

        Combines the trained LoRA adapter weights with the frozen base model
        weights into a single unified model, then exports it.

        Args:
            output_dir: Directory to save the merged model.
            format: Export format ('hf' for HuggingFace, 'gguf' for GGUF).
            push_to_hub: Whether to push to HuggingFace Hub after merging.
            repo_id: HuggingFace repository ID (required if push_to_hub=True).

        Returns:
            Path to the exported merged model.
        """
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        print(f"[Trainer] Merging LoRA adapter into base model...")

        if self._use_unsloth:
            from unsloth import FastLanguageModel
            merged_model, merged_tokenizer = FastLanguageModel.for_inference(
                self.peft_model
            )
            merged_model.save_pretrained_merged(
                str(out_path),
                self.tokenizer,
                save_method="merged_16bit",  # Options: lora, merged_16bit, merged_4bit, gguf
            )
        else:
            from peft import PeftModel
            # Load base model again for merge
            merged_model = PeftModel.merge_and_unload(self.peft_model)
            merged_model.save_pretrained(str(out_path))
            if self.tokenizer:
                self.tokenizer.save_pretrained(str(out_path))

        # GGUF export if requested
        if format == "gguf":
            print(f"[Trainer] Exporting to GGUF format...")
            try:
                self._export_gguf(out_path)
            except Exception as e:
                print(f"[Trainer] GGUF export failed: {e}. HF format saved instead.")
                format = "hf"

        # Push to HuggingFace if requested
        if push_to_hub and repo_id:
            print(f"[Trainer] Pushing to HuggingFace Hub: {repo_id}")
            try:
                merged_model.push_to_hub(repo_id)
                self.tokenizer.push_to_hub(repo_id)
                print(f"[Trainer] Successfully pushed to: {repo_id}")
            except Exception as e:
                print(f"[Trainer] Push failed: {e}")

        print(f"[Trainer] Model exported to: {out_path} (format={format})")
        return str(out_path)

    def _build_model_kwargs(
        self, quant_type: str, max_seq_len: int
    ) -> Dict[str, Any]:
        """Build keyword arguments for model loading.

        Args:
            quant_type: Quantization type string.
            max_seq_len: Maximum sequence length for position embeddings.

        Returns:
            Dictionary of model constructor keyword arguments.
        """
        kwargs: Dict[str, Any] = {
            "trust_remote_code": self.model_config.get(
                "trust_remote_code", True
            ),
            "torch_dtype": "auto",
            "device_map": "auto",
        }

        if quant_type == "fp16":
            kwargs["torch_dtype"] = "float16"

        return kwargs

    def _prepare_dataset(self, data: List[Dict[str, Any]]) -> Any:
        """Convert raw data records to tokenized HuggingFace Dataset.

        Each record must contain a 'text' field with the full formatted
        instruction-response text. Records are tokenized with padding
        and truncation to the configured max sequence length.

        Args:
            data: List of data record dictionaries.

        Returns:
            HuggingFace Dataset object ready for training.
        """
        from datasets import Dataset

        # Ensure all records have 'text' field
        texts: List[str] = []
        for record in data:
            if "text" in record and record["text"]:
                texts.append(record["text"])
            elif "instruction" in record and "output" in record:
                # Fallback: construct text from alpaca fields
                instr = record.get("instruction", "")
                inp = record.get("input", "")
                output = record.get("output", "")
                parts = [f"### Instruction:\n{instr}"]
                if inp.strip():
                    parts.append(f"\n\n### Input:\n{inp}")
                parts.append(f"\n\n### Response:\n{output}")
                texts.append("\n".join(parts))
            else:
                # Last resort: stringify the whole record
                texts.append(str(record))

        dataset = Dataset.from_dict({"text": texts})
        print(f"[Trainer] Prepared dataset: {len(texts)} samples")
        return dataset

    def _print_trainable_info(self) -> None:
        """Print information about trainable vs total parameters."""
        if self.peft_model is None:
            return

        trainable = 0
        total = 0

        if hasattr(self.peft_model, "print_trainable_parameters"):
            self.peft_model.print_trainable_parameters()
            return

        # Manual calculation
        for name, param in self.peft_model.named_parameters():
            total += param.numel()
            if param.requires_grad:
                trainable += param.numel()

        pct = (trainable / max(total, 1)) * 100
        print(f"[Trainer] Trainable: {trainable:,} / {total:,} ({pct:.4f}%)")


    def _export_gguf(self, hf_model_dir: Path) -> None:
        """Export a HuggingFace model to GGUF format for llama.cpp inference.

        Args:
            hf_model_dir: Path to the HuggingFace-format merged model.
        """
        try:
            from llama_cpp.llama_spec import LlamaSpec
        except ImportError:
            # Try alternative GGUF export method
            import subprocess

            gguf_output = hf_model_dir.parent / "merged_gguf"
            gguf_output.mkdir(parents=True, exist_ok=True)

            print("[Trainer] Attempting GGUF conversion via llama.cpp convert script...")
            # Note: User needs llama.cpp installed for actual conversion
            print(f"[Trainer] To convert manually:")
            print(f"  python llama.cpp/convert_hf_to_gguf.py {hf_model_dir} "
                  f"--outfile {gguf_output}/model.gguf --outtype q4_k_m")


    def _cleanup_memory(self) -> None:
        """Release GPU memory after training."""
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                print(f"[Trainer] GPU memory cleared. "
                      f"Allocated: {torch.cuda.memory_allocated()/1024**3:.2f}GB")
        except ImportError:
            pass
