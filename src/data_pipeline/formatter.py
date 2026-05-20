"""
Instruction data format converter.
Supports conversion between Alpaca, ShareGPT, and custom template formats.
Also handles chat template application for specific model architectures.
"""

from __future__ import annotations

import copy
import re
from typing import Any, Callable, Dict, List, Optional


class DataFormatter:
    """Instruction data format converter.

    Converts between different instruction-tuning data formats commonly
    used in LLM fine-tuning:

    - **Alpaca**: Standard instruction/input/output format
    - **ShareGPT**: Multi-turn conversation format
    - **Custom**: User-defined template-based conversion

    Also supports applying model-specific chat templates via HuggingFace
    tokenizers for proper conversation formatting during fine-tuning.

    Example:
        >>> formatter = DataFormatter()
        >>> alpaca_data = formatter.to_alpaca(raw_data)
        >>> sharegpt_data = formatter.to_sharegpt(alpaca_data)
    """

    def to_alpaca(self, data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Convert data to standard Alpaca format.

        Alpaca format structure:
            {"instruction": "...", "input": "...", "output": "...", "system": "..."}

        Handles various input formats and normalizes them to Alpaca schema.

        Args:
            data: Input data in any supported format.

        Returns:
            List of records in standard Alpaca format.
        """
        alpaca_data: List[Dict[str, Any]] = []

        for record in data:
            alpaca_record: Dict[str, Any] = {
                "instruction": "",
                "input": "",
                "output": "",
                "system": "",
            }

            # Map instruction field
            alpaca_record["instruction"] = self._safe_get(
                record, ["instruction", "question", "prompt", "query", "user"], ""
            )

            # Map input/context field
            alpaca_record["input"] = self._safe_get(
                record, ["input", "context", "background", "reference"], ""
            )

            # Map output/response field
            alpaca_record["output"] = self._safe_get(
                record, ["output", "response", "answer", "target", "gpt", "assistant"], ""
            )

            # Map system prompt field
            alpaca_record["system"] = self._safe_get(
                record, ["system", "system_prompt", "instruction_context"], ""
            )

            # Preserve extra metadata fields
            exclude = {"instruction", "input", "output", "system"}
            for key, value in record.items():
                if key not in exclude:
                    alpaca_record[f"_meta_{key}"] = value

            alpaca_data.append(alpaca_record)

        return alpaca_data

    def to_sharegpt(self, data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Convert data to ShareGPT multi-turn conversation format.

        ShareGPT format structure:
            {
                "id": "identity_0",
                "conversations": [
                    {"from": "human", "value": "..."},
                    {"from": "gpt", "value": "..."}
                ]
            }

        Converts Alpaca-style single-turn data into ShareGPT conversations.

        Args:
            data: Input data, typically in Alpaca or compatible format.

        Returns:
            List of records in ShareGPT conversation format.
        """
        sharegpt_data: List[Dict[str, Any]] = []

        for idx, record in enumerate(data):
            # Build user message
            instruction = self._safe_get(
                record, ["instruction", "question", "prompt", "query", "user"], ""
            )
            context_input = self._safe_get(record, ["input", "context"], "")
            system_msg = self._safe_get(record, ["system"], "")

            # Combine instruction with optional context input
            if context_input and context_input.strip():
                user_message = f"{instruction}\n\n{context_input}"
            else:
                user_message = instruction

            # Build assistant message
            assistant_message = self._safe_get(
                record, ["output", "response", "answer", "gpt", "assistant"], ""
            )

            conversations: List[Dict[str, str]] = []

            # Prepend system message if present
            if system_msg and system_msg.strip():
                conversations.append({
                    "from": "system",
                    "value": system_msg.strip(),
                })

            # Add human turn
            conversations.append({
                "from": "human",
                "value": user_message.strip(),
            })

            # Add GPT response
            if assistant_message.strip():
                conversations.append({
                    "from": "gpt",
                    "value": assistant_message.strip(),
                })

            sharegpt_record: Dict[str, Any] = {
                "id": record.get("id", f"identity_{idx}"),
                "conversations": conversations,
            }

            # Preserve metadata
            metadata = {}
            meta_keys = {"id", "instruction", "input", "output", "system",
                          "question", "prompt", "query", "user", "context",
                          "response", "answer", "target", "gpt", "assistant"}
            for key, value in record.items():
                if key not in meta_keys:
                    metadata[key] = value
            if metadata:
                sharegpt_record["metadata"] = metadata

            sharegpt_data.append(sharegpt_record)

        return sharegpt_data

    def to_custom(
        self,
        data: List[Dict[str, Any]],
        template: str,
        output_field: str = "text",
    ) -> List[Dict[str, Any]]:
        """Convert data using a custom template string.

        Template uses Python str.format() style placeholders that map to
        record fields. For example:

            template = "### Instruction:\\n{instruction}\\n\\n### Response:\\n{output}"

        Args:
            data: Input data records.
            template: Format string template with {field_name} placeholders.
            output_field: Name of the output field to store formatted text.

        Returns:
            List of records with formatted text in the specified field.
        """
        custom_data: List[Dict[str, Any]] = []

        for record in data:
            new_record = copy.deepcopy(record)
            try:
                formatted_text = template.format(**record)
                new_record[output_field] = formatted_text
            except KeyError as e:
                # Extract field names from template and fill missing with empty string
                template_fields = set(re.findall(r"\{(\w+)\}", template))
                safe_dict = {field: (record.get(field) or "") for field in template_fields}
                formatted_text = template.format(**safe_dict)
                new_record[output_field] = formatted_text

            custom_data.append(new_record)

        return custom_data

    def apply_chat_template(
        self,
        data: List[Dict[str, Any]],
        model_name: str,
        tokenizer: Optional[Any] = None,
    ) -> List[Dict[str, Any]]:
        """Apply model-specific chat template to convert conversations to text.

        Formats multi-turn conversations using the model's built-in chat
        template. This produces properly tokenized training text that includes
        special tokens (e.g., <im_start>, <im_end> for Qwen models).

        Args:
            data: Input data, ideally in ShareGPT conversation format.
            model_name: HuggingFace model name/id for template lookup.
            tokenizer: Optional pre-loaded tokenizer instance. If None,
                       loads from model_name.

        Returns:
            Data list with 'text' field containing formatted conversation.
        """
        if tokenizer is None:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(
                model_name, trust_remote_code=True
            )

        templated_data: List[Dict[str, Any]] = []

        for record in data:
            new_record = copy.deepcopy(record)

            # Extract conversations
            if "conversations" in record:
                conversations = record["conversations"]
            else:
                # Convert from Alpaca format to conversations
                conversations = self._alpaca_to_conversations(record)

            # Apply chat template
            try:
                formatted_text = tokenizer.apply_chat_template(
                    conversations,
                    tokenize=False,
                    add_generation_prompt=False,
                )
                new_record["text"] = formatted_text
            except Exception as e:
                # Fallback: simple concatenation
                formatted_text = self._fallback_template(conversations)
                new_record["text"] = formatted_text
                new_record["_template_warning"] = str(e)

            templated_data.append(new_record)

        return templated_data

    def alpaca_to_training_format(
        self,
        data: List[Dict[str, Any]],
        add_special_tokens: bool = True,
    ) -> List[Dict[str, Any]]:
        """Convert Alpaca data to unified training text format.

        Produces the standard instruction-response format used by most
        fine-tuning frameworks:

            ### Instruction:\\n{instruction}\\n\\n### Input:\\n{input}\\n\\n### Response:\\n{output}

        Args:
            data: Data in Alpaca format.
            add_special_tokens: Whether to add special token markers.

        Returns:
            Data list with 'text' field containing training-ready text.
        """
        training_data: List[Dict[str, Any]] = []

        for record in data:
            instruction = record.get("instruction", "").strip()
            input_text = record.get("input", "").strip()
            output = record.get("output", "").strip()

            parts = []
            if add_special_tokens:
                parts.append("### Instruction:")
            parts.append(instruction)

            if input_text:
                if add_special_tokens:
                    parts.append("\n\n### Input:")
                parts.append(input_text)

            if add_special_tokens:
                parts.append("\n\n### Response:")
            parts.append(output)

            new_record = copy.deepcopy(record)
            new_record["text"] = "\n".join(parts)
            training_data.append(new_record)

        return training_data

    def _safe_get(
        self,
        record: Dict[str, Any],
        keys: List[str],
        default: str = "",
    ) -> str:
        """Safely get a value trying multiple possible keys.

        Args:
            record: Source dictionary.
            keys: List of candidate keys to try in order.
            default: Default value if none of the keys are found.

        Returns:
            Found value as string, or default.
        """
        for key in keys:
            if key in record and record[key] is not None:
                val = str(record[key]).strip()
                if val:
                    return val
        return default

    def _alpaca_to_conversations(
        self, record: Dict[str, Any]
    ) -> List[Dict[str, str]]:
        """Convert an Alpaca record to conversation format.

        Args:
            record: Alpaca-format data record.

        Returns:
            List of conversation turns.
        """
        conversations: List[Dict[str, str]] = []

        system = record.get("system", "").strip()
        if system:
            conversations.append({"from": "system", "value": system})

        instruction = record.get("instruction", "").strip()
        context = record.get("input", "").strip()
        if context:
            user_message = f"{instruction}\n\n{context}"
        else:
            user_message = instruction
        conversations.append({"from": "human", "value": user_message})

        output = record.get("output", "").strip()
        if output:
            conversations.append({"from": "gpt", "value": output})

        return conversations

    @staticmethod
    def _fallback_template(conversations: List[Dict[str,str]]) -> str:
        """Generate fallback formatted text when chat template fails.

        Args:
            conversations: List of conversation turns.

        Returns:
            Simple concatenated conversation text.
        """
        parts: List[str] = []
        for conv in conversations:
            role = conv.get("from", "unknown")
            value = conv.get("value", "")
            if role == "system":
                parts.append(f"[System]: {value}")
            elif role == "human":
                parts.append(f"[User]: {value}")
            elif role == "gpt":
                parts.append(f"[Assistant]: {value}")
            else:
                parts.append(f"[{role.title()}]: {value}")

        return "\n".join(parts)
