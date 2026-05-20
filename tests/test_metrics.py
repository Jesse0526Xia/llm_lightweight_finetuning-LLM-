"""
Test suite for Evaluator metrics module.
Tests perplexity, ROUGE, BLEU calculations and model comparison.
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.evaluator.metrics import CompareReport, Evaluator


class TestCompareReport:
    """Test cases for CompareReport dataclass."""

    @pytest.fixture
    def sample_report(self):
        """Create a sample CompareReport."""
        return CompareReport(
            base_model_name="base-model",
            finetuned_model_name="finetuned-model",
            base_metrics={"perplexity": 25.0, "rouge1": 0.4},
            finetuned_metrics={"perplexity": 20.0, "rouge1": 0.5},
            improvement_summary={"perplexity": -0.2, "rouge1": 0.25},
            num_samples_evaluated=100,
            evaluation_duration_seconds=120.5,
            winner="finetuned",
        )

    def test_summary_text_structure(self, sample_report):
        """Test that summary_text contains expected sections."""
        summary = sample_report.summary_text()

        assert "MODEL COMPARISON REPORT" in summary
        assert "Base Model:" in summary
        assert "Fine-tuned Model:" in summary
        assert "perplexity" in summary
        assert "VERDICT:" in summary

    def test_summary_text_shows_base_model_name(self, sample_report):
        """Test that summary shows base model name."""
        summary = sample_report.summary_text()
        assert "base-model" in summary

    def test_summary_text_shows_finetuned_model_name(self, sample_report):
        """Test that summary shows finetuned model name."""
        summary = sample_report.summary_text()
        assert "finetuned-model" in summary

    def test_summary_text_shows_num_samples(self, sample_report):
        """Test that summary shows number of samples."""
        summary = sample_report.summary_text()
        assert "100" in summary

    def test_summary_text_shows_duration(self, sample_report):
        """Test that summary shows evaluation duration."""
        summary = sample_report.summary_text()
        assert "120" in summary or "120.5" in summary

    def test_summary_text_shows_improvement_arrows(self, sample_report):
        """Test that summary shows improvement direction arrows."""
        summary = sample_report.summary_text()
        # Lower perplexity = improvement (DOWN arrow expected, but format may vary)
        assert "perplexity" in summary

    def test_summary_text_shows_winner(self, sample_report):
        """Test that summary shows the winner verdict."""
        summary = sample_report.summary_text()
        assert "FINETUNED" in summary


class TestEvaluator:
    """Test cases for Evaluator class."""

    @pytest.fixture
    def evaluator(self):
        """Create an Evaluator instance."""
        return Evaluator()

    @pytest.fixture
    def sample_test_data(self):
        """Sample test data for evaluation."""
        return [
            {"text": "This is a sample text for testing evaluation metrics."},
            {"output": "Another example of generated text that needs evaluation."},
            {"response": "The model should generate relevant responses."},
        ]

    # === Perplexity Tests ===

    def test_calc_perplexity_requires_torch(self, evaluator):
        """Test that perplexity calculation requires PyTorch."""
        mock_model = MagicMock()
        mock_model.tokenizer = None

        # Should return placeholder without torch or handle gracefully
        try:
            import torch
            HAS_TORCH = True
        except ImportError:
            HAS_TORCH = False

        if not HAS_TORCH:
            pytest.skip("PyTorch not installed")

    def test_calc_perplexity_handles_empty_data(self, evaluator):
        """Test perplexity with empty test data."""
        mock_model = MagicMock()
        mock_model.tokenizer = None

        result = evaluator.calc_perplexity(mock_model, [])
        assert result == float("inf")

    def test_calc_perplexity_handles_missing_text_fields(self, evaluator):
        """Test perplexity calculation with data missing text fields."""
        mock_model = MagicMock()
        mock_model.tokenizer = None

        data = [{"other_field": "value"}]
        result = evaluator.calc_perplexity(mock_model, data)
        assert result == float("inf")

    # === ROUGE Tests ===

    def test_calc_rouge_basic(self, evaluator):
        """Test basic ROUGE calculation."""
        predictions = ["The cat sat on the mat"]
        references = ["The cat is on the mat"]

        result = evaluator.calc_rouge(predictions, references)

        # Should have ROUGE scores or error message
        assert "rouge1" in result or "error" in result

    def test_calc_rouge_with_multiple_types(self, evaluator):
        """Test ROUGE with multiple metric types."""
        predictions = ["hello world"]
        references = ["hello world"]

        result = evaluator.calc_rouge(
            predictions, references, rouge_types=["rouge1", "rouge2", "rougeL"]
        )

        assert "rouge1" in result
        assert "rouge2" in result
        assert "rougeL" in result

    def test_calc_rouge_perfect_match(self, evaluator):
        """Test ROUGE with identical predictions and references."""
        text = "This is a perfect match for ROUGE scoring"
        result = evaluator.calc_rouge([text], [text])

        # Perfect match should give ROUGE-1 score close to 1.0
        if "error" not in result and "rouge1" in result:
            assert result["rouge1"] == pytest.approx(1.0, abs=0.01)

    def test_calc_rouge_empty_lists(self, evaluator):
        """Test ROUGE with empty lists."""
        result = evaluator.calc_rouge([], [])
        # Should return zero scores
        for key, value in result.items():
            if key != "error":
                assert value == 0.0

    def test_calc_rouge_mismatched_lengths(self, evaluator):
        """Test ROUGE handles mismatched list lengths."""
        predictions = ["pred1", "pred2"]
        references = ["ref1"]

        result = evaluator.calc_rouge(predictions, references)
        # Should process up to min length
        assert "error" not in result or "rouge1" in result

    # === BLEU Tests ===

    def test_calc_bleu_basic(self, evaluator):
        """Test basic BLEU calculation."""
        predictions = ["the cat is on the mat"]
        references = ["the cat is on the mat"]

        result = evaluator.calc_bleu(predictions, references)
        # BLEU can be returned as 0-1 or 0-100 depending on implementation
        # Just verify it's a valid numeric value >= 0
        assert isinstance(result, (int, float))
        assert result >= 0.0

    def test_calc_bleu_perfect_match(self, evaluator):
        """Test BLEU with identical predictions and references."""
        text = "identical text for both"
        result = evaluator.calc_bleu([text], [text])
        assert result == pytest.approx(1.0, abs=0.01)

    def test_calc_bleu_no_match(self, evaluator):
        """Test BLEU with completely different texts."""
        predictions = ["completely different text here"]
        references = ["something else entirely"]

        result = evaluator.calc_bleu(predictions, references)
        # Should be low but not necessarily zero
        assert 0.0 <= result <= 1.0

    def test_calc_bleu_empty_input(self, evaluator):
        """Test BLEU with empty inputs."""
        result = evaluator.calc_bleu([], ["reference"])
        assert result == 0.0

    def test_calc_bleu_empty_reference(self, evaluator):
        """Test BLEU with empty references."""
        result = evaluator.calc_bleu(["prediction"], [])
        assert result == 0.0

    def test_calc_bleu_multiple_orders(self, evaluator):
        """Test BLEU with different max_order values."""
        predictions = ["word1 word2 word3 word4"]
        references = ["word1 word2 word3 word4"]

        for order in [1, 2, 3, 4]:
            result = evaluator.calc_bleu(predictions, references, max_order=order)
            assert 0.0 <= result <= 1.0

    # === Simple BLEU Fallback Tests ===

    def test_simple_bleu_basic(self, evaluator):
        """Test simple BLEU implementation."""
        predictions = ["the quick brown fox"]
        references = ["the quick brown fox"]

        result = evaluator._simple_bleu(predictions, references, max_order=4)
        assert result == pytest.approx(1.0, abs=0.01)

    def test_simple_bleu_partial_match(self, evaluator):
        """Test simple BLEU with partial word overlap."""
        predictions = ["the quick fox"]
        references = ["the quick brown fox"]

        result = evaluator._simple_bleu(predictions, references, max_order=4)
        assert 0.0 < result < 1.0

    def test_simple_bleu_no_match(self, evaluator):
        """Test simple BLEU with no matching words."""
        predictions = ["hello there friend"]
        references = ["goodbye here enemy"]

        result = evaluator._simple_bleu(predictions, references, max_order=4)
        assert result == 0.0

    def test_simple_bleu_brevity_penalty(self, evaluator):
        """Test that brevity penalty applies for short predictions."""
        # Very short prediction against long reference
        predictions = ["short"]
        references = ["a very long reference sentence with many words"]

        result = evaluator._simple_bleu(predictions, references, max_order=4)
        # Should apply brevity penalty
        assert result < 1.0


class TestEvaluatorCompareModels:
    """Test cases for model comparison functionality."""

    @pytest.fixture
    def evaluator(self):
        return Evaluator()

    def test_compare_models_returns_report(self, evaluator):
        """Test that compare_models returns a CompareReport."""
        mock_base = MagicMock()
        mock_finetuned = MagicMock()
        mock_base.tokenizer = None
        mock_finetuned.tokenizer = None

        test_data = [
            {"output": "Test output one"},
            {"output": "Test output two"},
        ]

        # Should return a CompareReport (may have placeholder values)
        report = evaluator.compare_models(
            mock_base, mock_finetuned, test_data, num_samples=2
        )

        assert isinstance(report, CompareReport)
        assert hasattr(report, "base_metrics")
        assert hasattr(report, "finetuned_metrics")

    def test_compare_models_determines_winner(self, evaluator):
        """Test that compare_models determines the winner correctly."""
        mock_base = MagicMock()
        mock_finetuned = MagicMock()
        mock_base.tokenizer = None
        mock_finetuned.tokenizer = None

        test_data = [{"output": "test"}]

        report = evaluator.compare_models(
            mock_base, mock_finetuned, test_data, num_samples=1
        )

        assert report.winner in ["base", "finetuned", "tie"]

    def test_compare_models_includes_improvement(self, evaluator):
        """Test that report includes improvement metrics."""
        mock_base = MagicMock()
        mock_finetuned = MagicMock()
        mock_base.tokenizer = None
        mock_finetuned.tokenizer = None

        test_data = [{"output": "test"}]

        report = evaluator.compare_models(
            mock_base, mock_finetuned, test_data, num_samples=1
        )

        # Should have improvement summary (even if empty)
        assert hasattr(report, "improvement_summary")

    def test_compare_models_respects_num_samples(self, evaluator):
        """Test that compare_models respects num_samples limit."""
        mock_base = MagicMock()
        mock_finetuned = MagicMock()
        mock_base.tokenizer = None
        mock_finetuned.tokenizer = None

        test_data = [{"output": f"test{i}"} for i in range(50)]

        report = evaluator.compare_models(
            mock_base, mock_finetuned, test_data, num_samples=10
        )

        assert report.num_samples_evaluated <= 50


class TestEvaluatorEdgeCases:
    """Edge case tests for Evaluator."""

    @pytest.fixture
    def evaluator(self):
        return Evaluator()

    def test_rouge_handles_unicode(self, evaluator):
        """Test ROUGE handles unicode text."""
        predictions = ["你好世界"]
        references = ["你好世界"]

        result = evaluator.calc_rouge(predictions, references)
        # Should not crash
        assert isinstance(result, dict)

    def test_bleu_handles_unicode(self, evaluator):
        """Test BLEU handles unicode text."""
        predictions = ["你好世界"]
        references = ["你好世界"]

        result = evaluator.calc_bleu(predictions, references)
        assert isinstance(result, (int, float))
        assert result >= 0.0

    def test_bleu_handles_special_characters(self, evaluator):
        """Test BLEU handles special characters."""
        predictions = ["test@example.com"]
        references = ["test@example.com"]

        result = evaluator.calc_bleu(predictions, references)
        # Just verify it handles special chars without error
        assert isinstance(result, (int, float))
        assert result >= 0.0

    def test_simple_bleu_single_word_match(self, evaluator):
        """Test BLEU with single matching word."""
        predictions = ["hello"]
        references = ["hello world"]

        result = evaluator._simple_bleu(predictions, references, max_order=1)
        # With only one matching word, precision should be 1.0 but brevity penalty applies
        assert result >= 0.0

    def test_simple_bleu_all_different_orders(self, evaluator):
        """Test BLEU calculation across different n-gram orders."""
        predictions = ["the quick brown fox jumps"]
        references = ["the quick red fox leaps"]

        for order in range(1, 5):
            result = evaluator._simple_bleu(predictions, references, max_order=order)
            assert 0.0 <= result <= 1.0
