"""
Domain Adapter Interface.
Abstract base class for domain-specific customization of the fine-tuning pipeline.
Allows plugging in domain-specific data preprocessing and postprocessing logic.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional


class DomainAdapter(ABC):
    """Abstract interface for domain-specific adaptation.

    Implement this class to customize the fine-tuning pipeline for a specific
    vertical domain (e.g., medical, legal, finance, IT support).

    The adapter hooks into the data processing pipeline to apply domain-specific
    transformations before and after the generic processing stages.

    Example Implementation:
        ```python
        class MedicalDomainAdapter(DomainAdapter):
            domain_name = "medical"

            def preprocess(self, data):
                # Add medical context to instructions
                for item in data:
                    item["system"] = "You are a helpful medical assistant..."
                return data

            def get_eval_prompts(self):
                return [
                    {"input": "What are the symptoms of diabetes?", ...},
                    ...
                ]
        ```
    """

    domain_name: str = "general"
    """Human-readable name of the domain this adapter handles."""

    @abstractmethod
    def preprocess(self, data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Apply domain-specific preprocessing to raw data.

        Called during the data preparation stage, after loading but before
        cleaning/formatting. Use this to inject domain context, filter irrelevant
        samples, or transform field values.

        Args:
            data: Raw loaded data records.

        Returns:
            Preprocessed data records ready for the generic pipeline.
        """

    @abstractmethod
    def postprocess(self, output: str) -> str:
        """Apply domain-specific postprocessing to model output.

        Called after inference generation to clean, validate, or enrich
        the model's response according to domain requirements.

        Args:
            output: Raw model-generated text.

        Returns:
            Postprocessed/refined output text.
        """

    def get_eval_prompts(self) -> List[Dict[str, Any]]:
        """Return domain-specific evaluation prompt templates.

        These prompts are used to assess whether the fine-tuned model has
        learned domain-relevant knowledge effectively.

        Returns:
            List of dictionaries with 'input' and expected 'expected_output'
            keys for evaluation benchmarking.
        """
        return []

    def get_system_prompt(self) -> str:
        """Return the recommended system prompt for this domain.

        This system prompt should be used during both training (as part of
        the data format) and inference (as the chat engine's system prompt).

        Returns:
            System prompt string tailored for this domain.
        """
        return f"You are a helpful assistant specializing in {self.domain_name}."

    def validate_output_format(self, output: str) -> bool:
        """Validate that the model output conforms to domain expectations.

        Args:
            output: Model-generated response text.

        Returns:
            True if the output passes validation, False otherwise.
        """
        return len(output.strip()) > 0

    def get_domain_metadata(self) -> Dict[str, Any]:
        """Return metadata about this domain adapter.

        Useful for logging, reporting, and Model Card generation.

        Returns:
            Dictionary with domain adapter metadata.
        """
        return {
            "domain_name": self.domain_name,
            "adapter_class": self.__class__.__name__,
            "has_custom_prompts": len(self.get_eval_prompts()) > 0,
            "system_prompt_preview": self.get_system_prompt()[:100] + "...",
        }


class GeneralDomainAdapter(DomainAdapter):
    """Default domain adapter for general-purpose fine-tuning.

    Applies minimal transformations, serving as the baseline/no-op adapter
    when no specific domain customization is needed.
    """

    domain_name = "general"

    def preprocess(self, data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Pass-through preprocessing (no modifications)."""
        return data

    def postprocess(self, output: str) -> str:
        """Pass-through postprocessing (no modifications)."""
        return output.strip()
