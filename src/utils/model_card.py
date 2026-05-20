"""
Model Card Generator.
Creates standard HuggingFace-style Model Cards automatically after training.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional


class ModelCardGenerator:
    """Generates HuggingFace-compatible Model Card documents.

    Automatically creates comprehensive Model Card markdown files that document:
      - Model architecture and base information
      - Training hyperparameters and methodology
      - Dataset details and preprocessing steps
      - Evaluation results and benchmarks
      - Intended use cases and limitations
      - Technical requirements for inference

    Follows the HuggingFace Model Card structure guidelines for maximum
    compatibility with the Hub ecosystem.

    Example:
        >>> gen = ModelCardGenerator()
        >>> card = gen.generate(config, eval_results)
        >>> gen.save(card, "outputs/models/README.md")
    """

    def generate(
        self,
        config: Dict[str, Any],
        eval_results: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Generate a full Model Card from training configuration and results.

        Args:
            config: Complete training configuration dictionary.
            eval_results: Optional evaluation metrics and comparison data.

        Returns:
            Complete Model Card as a markdown-formatted string.
        """
        model_cfg = config.get("model", {})
        lora_cfg = config.get("lora", {})
        train_cfg = config.get("training", {})

        sections: list = []

        # Header
        model_name = model_cfg.get("name", "Unknown Model")
        short_name = model_name.split("/")[-1] if "/" in model_name else model_name

        sections.append(self._header_section(short_name))

        # Model Description
        sections.append(self._description_section(model_name, lora_cfg))

        # Intended Use & Limitations
        sections.append(self._intended_use_section())

        # How to Use (Inference Code)
        sections.append(self._howto_section(short_name, lora_cfg, model_cfg))

        # Training Details
        sections.append(self._training_details_section(lora_cfg, train_cfg, model_cfg))

        # Evaluation Results
        if eval_results:
            sections.append(self._evaluation_section(eval_results))

        # Technical Specs & Requirements
        sections.append(self._tech_specs_section())

        # Citation
        sections.append(self._citation_section())

        return "\n\n".join(sections)

    def generate_basic(
        self,
        base_model: str,
        adapter_path: str,
        config: Dict[str, Any],
    ) -> str:
        """Generate a simplified Model Card for a merged model export.

        This lighter version is called during model merge/export when full
        evaluation results may not be available yet.

        Args:
            base_model: Name/path of the base model.
            adapter_path: Path to the LoRA adapter that was merged.
            config: Training configuration.

        Returns:
            Simplified Model Card markdown string.
        """
        return self.generate(config)

    def save(
        self,
        card_content: str,
        output_path: str,
    ) -> str:
        """Save the Model Card to a file.

        Args:
            card_content: Generated Model Card markdown content.
            output_path: File path to write to.

        Returns:
            Absolute path of the saved file.
        """
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            f.write(card_content)
        return str(out)

    # --- Section builders ---

    @staticmethod
    def _header_section(name: str) -> str:
        return f"""---
license: apache-2.0
tags:
- generated_from_trainer
- qwen
- llm-finetuning
- qlora
base_model: {name}
pipeline_tag: text-generation
---

# {name} Fine-Tuned Model

**Model Type:** Causal Language Model (Fine-Tuned via QLoRA)
**Date Created:** {datetime.now().strftime("%Y-%m-%d")}
**Framework:** PyTorch + Transformers + PEFT + Unsloth"""

    @staticmethod
    def _description_section(base_model: str, lora_cfg: Dict[str, Any]) -> str:
        rank = lora_cfg.get("rank", 32)
        alpha = lora_cfg.get("alpha", 32)
        return f"""## Model Description

This model is a fine-tuned version of [`{base_model}`](https://huggingface.co/{base_model}),
adapted for domain-specific tasks using **QLoRA (Quantized Low-Rank Adaptation)**.

### Key Modifications
- **Method:** QLoRA (4-bit NF4 quantization + LoRA adapters)
- **LoRA Rank:** {rank}
- **LoRA Alpha:** {alpha} (scaling = {alpha}/{rank} = {alpha/rank:.2f})
- **Target Modules:** Attention layers (`q_proj`, `k_proj`, `v_proj`, `o_proj`) and FFN layers (`gate_proj`, `up_proj`, `down_proj`)

This model retains the strong foundational capabilities of `{base_model.split('/')[-1]}`
while being optimized for specialized domain performance."""

    @staticmethod
    def _intended_use_section() -> str:
        return """## Intended Use Cases

### Primary Use
This model is intended for domain-specific natural language generation tasks,
including but not limited to:
- Question answering within the trained domain
- Instruction following and task completion
- Knowledge retrieval and explanation

### Limitations
- **Language:** Primarily optimized for Chinese and English text
- **Domain:** Performance degrades significantly outside the training domain
- **Safety:** Not designed for production safety-critical applications without additional alignment
- **Bias:** May inherit biases present in the base model and training data
- **Factual Accuracy:** Outputs should be verified for factual claims; hallucinations are possible"""

    @staticmethod
    def _howto_section(model_name: str, lora_cfg: Dict, model_cfg: Dict) -> str:
        quant = model_cfg.get("quant", "nf4")
        dtype_map = {"nf4": "4bit (NF4)", "fp16": "FP16", "int8": "INT8"}
        dtype_desc = dtype_map.get(quant, quant.upper())
        return f"""## How to Use

### Installation
```bash
pip install transformers peft bitsandbytes accelerate
```

### Loading the Merged Model (Recommended)
```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained(
    "{model_name}-merged",
    torch_dtype="auto",
    device_map="auto",
)
tokenizer = AutoTokenizer.from_pretrained("{model_name}-merged")
```

### Loading with Quantized Inference ({dtype_desc})
```python
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
import torch

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
)

model = AutoModelForCausalLM.from_pretrained(
    "{model_name}",
    quantization_config=bnb_config,
    device_map="auto",
    torch_dtype=torch.float16,
)
```

### Generating Text
```python
messages = [
    {{"role": "user", "content": "Your question here"}}
]
text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(text, return_tensors="pt").to(model.device)

outputs = model.generate(**inputs, max_new_tokens=512, temperature=0.7, top_p=0.9)
print(tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True))
```"""

    @staticmethod
    def _training_details_section(
        lora_cfg: Dict, train_cfg: Dict, model_cfg: Dict
    ) -> str:
        return f"""## Training Details

### Framework & Hardware
- **Training Framework:** Unsloth + PEFT (Parameter-Efficient Fine-Tuning)
- **Base Model:** `{model_cfg.get("name", "Unknown")}`
- **Quantization During Training:** {model_cfg.get("quant", "nf4").upper()}
- **Optimizer:** {train_cfg.get("optimizer", "paged_adamw_8bit")}
- **Precision (computation):** BF16

### Hyperparameters
| Parameter | Value |
|-----------|-------|
| Learning Rate | {train_cfg.get("learning_rate", "N/A")} |
| Epochs | {train_cfg.get("epochs", "N/A")} |
| Batch Size | {train_cfg.get("batch_size", "N/A")} |
| Gradient Accumulation Steps | {train_cfg.get("gradient_accumulation_steps", "N/A")} |
| Max Sequence Length | {train_cfg.get("max_seq_len", "N/A")} |
| Warmup Ratio | {train_cfg.get("warmup_ratio", "N/A")} |
| LR Scheduler | {train_cfg.get("lr_scheduler_type", "N/A")} |
| Seed | {train_cfg.get("seed", "N/A")} |

### LoRA Configuration
| Parameter | Value |
|-----------|-------|
| Rank (r) | {lora_cfg.get("rank", "N/A")} |
| Alpha (α) | {lora_cfg.get("alpha", "N/A")} |
| Dropout | {lora_cfg.get("dropout", "N/A")} |
| Target Modules | {', '.join(lora_cfg.get("target_modules", []))} |

### Training Procedure
The model was fine-tuned using Supervised Fine-Tuning (SFT) on an instruction-following
dataset. Training utilized gradient checkpointing and paged AdamW optimizer for memory efficiency."""

    @staticmethod
    def _evaluation_section(results: Dict[str, Any]) -> str:
        """Build evaluation section from results."""
        if isinstance(results, dict) and "comparison" in results:
            comp = results["comparison"]
            winner = getattr(comp, "winner", "unknown")
            return f"""## Evaluation Results

### Automated Metrics
| Metric | Base Model | Fine-Tuned | Improvement |
|--------|-----------|------------|-------------|
| Perplexity | {comp.base_metrics.get('perplexity', 'N/A'): .4f} | {comp.finetuned_metrics.get('perplexity', 'N/A'): .4f} | {(comp.improvement_summary.get('perplexity', 0))*100:+.1f}% |

**Verdict:** {winner.upper()} model performs better on the test set.

*Note: Full evaluation details are available in the accompanying evaluation report.*"""

        return """## Evaluation Results

Evaluation was conducted on a held-out test set. Detailed metrics are available in the project's evaluation report."""

    @staticmethod
    def _tech_specs_section() -> str:
        return """## Technical Specifications

| Attribute | Value |
|-----------|-------|
| Architecture | Transformer (Decoder-only) |
| Parameter Count | ~7 Billion |
| Precision | FP16 / INT4 (inference) |
| Context Window | Up to 32K tokens (model dependent) |
| VRAM Required (Inference) | ~5GB (INT4) / ~8GB (INT8) / ~14GB (FP16) |
| Format | HuggingFace Transformers / GGUF compatible |"""

    @staticmethod
    def _citation_section() -> str:
        return """## Citation

If you use this model in your research, please cite:

```bibtex
@misc{{qlora_finetuning_toolkit_2026,
  title={{LLM Lightweight Fine-Tuning Toolkit}},
  author={{LLM Fine-Tuning Team}},
  year={{2026}},
  url={{https://github.com/example/llm-lightweight-finetuning}},
}}

@article{{dettmers2023qlora,
  title={{QLoRA: Efficient Finetuning of Quantized Language Models}},
  author={{Dettmers, Tim and Pagnoni, Artidoro and Holtzman, Ari and Zettlemoyer, Luke}},
  journal={{arXiv preprint arXiv:2305.14314}},
  year={{2023}}
}}
```"""
