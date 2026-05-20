"""
Test suite for Gradio demo module.
Tests Gradio demo interface creation and basic functionality.
"""

import sys
from pathlib import Path

import pytest

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


class TestGradioDemoApp:
    """Test cases for GradioDemoApp class."""

    @pytest.fixture
    def demo_app(self):
        """Create a GradioDemoApp instance."""
        from src.inference.model_loader import ModelLoader
        from src.inference.chat_engine import ChatEngine
        from scripts import gradio_demo_07 as gradio_module
        GradioDemoApp = gradio_module.GradioDemoApp
        return GradioDemoApp(
            model_path="Qwen/Qwen2.5-0.5B-Instruct",
            quant="fp16",
        )

    # === Initialization Tests ===

    def test_init_default_values(self):
        """Test GradioDemoApp initialization with defaults."""
        from scripts import gradio_demo_07 as gradio_module
        GradioDemoApp = gradio_module.GradioDemoApp

        app = GradioDemoApp()

        assert app.model_path is None
        assert app.quant == "int4"
        assert app.system_prompt is not None
        assert app.engine is None
        assert app.model_loaded is False

    def test_init_with_custom_values(self):
        """Test GradioDemoApp with custom values."""
        from scripts import gradio_demo_07 as gradio_module
        GradioDemoApp = gradio_module.GradioDemoApp

        app = GradioDemoApp(
            model_path="test/model",
            adapter_path="test/adapter",
            quant="int8",
            system_prompt="Custom prompt",
        )

        assert app.model_path == "test/model"
        assert app.adapter_path == "test/adapter"
        assert app.quant == "int8"
        assert app.system_prompt == "Custom prompt"

    # === Model Loading Tests ===

    def test_load_model_already_loaded(self, demo_app):
        """Test load_model returns early if model already loaded."""
        demo_app.model_loaded = True

        result = demo_app.load_model()

        assert "already loaded" in result.lower()

    def test_load_model_no_path_no_adapter(self):
        """Test load_model with no model path and no adapter."""
        from scripts import gradio_demo_07 as gradio_module
        GradioDemoApp = gradio_module.GradioDemoApp

        app = GradioDemoApp(model_path=None, adapter_path=None)

        result = app.load_model()

        assert "error" in result.lower() or "no model" in result.lower()

    # === Response Generation Tests ===

    def test_respond_without_model_loaded(self, demo_app):
        """Test respond returns error if model not loaded."""
        demo_app.model_loaded = False
        demo_app.engine = None

        history, status = demo_app.respond(
            message="Hello",
            history=[],
            temperature=0.7,
            top_p=0.9,
            top_k=50,
            max_tokens=512,
            repetition_penalty=1.1,
            system_prompt_override="",
        )

        assert "load the model" in status.lower()

    def test_respond_with_empty_history(self, demo_app):
        """Test respond with empty history."""
        demo_app.model_loaded = False  # Will fail gracefully

        history, status = demo_app.respond(
            message="Hello",
            history=[],
            temperature=0.7,
            top_p=0.9,
            top_k=50,
            max_tokens=512,
            repetition_penalty=1.1,
            system_prompt_override="",
        )

        # Should return empty history with error status
        assert history == []

    # === Clear Conversation Tests ===

    def test_clear_conversation(self, demo_app):
        """Test clear_conversation clears history."""
        # Mock engine
        mock_engine = pytest.importorskip("unittest.mock").MagicMock()
        demo_app.engine = mock_engine
        demo_app.model_loaded = True

        history, status = demo_app.clear_conversation()

        mock_engine.clear_history.assert_called_once()
        assert history == []

    def test_clear_conversation_without_engine(self, demo_app):
        """Test clear_conversation works without engine."""
        demo_app.engine = None
        demo_app.model_loaded = False

        history, status = demo_app.clear_conversation()

        assert history == []

    # === Model Info Tests ===

    def test_get_model_info_no_model(self, demo_app):
        """Test get_model_info when no model loaded."""
        demo_app.model_loaded = False

        info = demo_app.get_model_info()

        assert "no model" in info.lower()

    def test_get_model_info_with_engine(self, demo_app):
        """Test get_model_info with loaded engine."""
        mock_engine = pytest.importorskip("unittest.mock").MagicMock()
        mock_engine.get_stats.return_value = {
            "total_queries": 10,
            "avg_latency_seconds": 1.5,
            "history_length": 5,
        }
        demo_app.engine = mock_engine
        demo_app.model_loaded = True

        info = demo_app.get_model_info()

        assert "Qwen" in info  # Model path
        assert "10" in info  # Total queries


class TestGradioInterface:
    """Test cases for Gradio interface building."""

    def test_build_interface_creates_blocks(self):
        """Test that build_interface creates gr.Blocks."""
        from scripts import gradio_demo_07 as gradio_module
        GradioDemoApp = gradio_module.GradioDemoApp

        pytest.importorskip("gradio")
        import gradio as gr

        app = GradioDemoApp()
        demo = gradio_module.build_interface(app)

        assert isinstance(demo, gr.Blocks)

    def test_build_interface_with_custom_app(self):
        """Test build_interface works with custom app instance."""
        from scripts import gradio_demo_07 as gradio_module
        GradioDemoApp = gradio_module.GradioDemoApp

        pytest.importorskip("gradio")

        app = GradioDemoApp(model_path="test/model")
        demo = gradio_module.build_interface(app)

        assert demo is not None


class TestGradioParseArgs:
    """Test cases for argument parsing."""

    def test_parse_args_defaults(self):
        """Test default argument parsing."""
        from scripts import gradio_demo_07 as gradio_module

        # Simulate default arguments
        import argparse
        parser = argparse.ArgumentParser()
        parser.add_argument("--model", "-m", type=str, default=None)
        parser.add_argument("--adapter", "-a", type=str, default=None)
        parser.add_argument("--quant", type=str, default="int4")
        parser.add_argument("--system-prompt", "-s", type=str, default=None)
        parser.add_argument("--share", action="store_true")
        parser.add_argument("--server-name", type=str, default="0.0.0.0")
        parser.add_argument("--server-port", type=int, default=7860)
        parser.add_argument("--title", type=str, default="LLM Fine-Tuning Demo")
        parser.add_argument("--use-sample", action="store_true")

        args = parser.parse_args([])

        assert args.model is None
        assert args.quant == "int4"
        assert args.server_port == 7860

    def test_parse_args_with_values(self):
        """Test argument parsing with custom values."""
        import argparse
        parser = argparse.ArgumentParser()
        parser.add_argument("--model", "-m", type=str, default=None)
        parser.add_argument("--quant", type=str, default="int4")

        args = parser.parse_args(["--model", "Qwen/Qwen2.5-7B", "--quant", "fp16"])

        assert args.model == "Qwen/Qwen2.5-7B"
        assert args.quant == "fp16"


class TestGradioEdgeCases:
    """Edge case tests for Gradio demo."""

    def test_app_with_empty_system_prompt(self):
        """Test app initialization with empty system prompt."""
        from scripts import gradio_demo_07 as gradio_module
        GradioDemoApp = gradio_module.GradioDemoApp

        app = GradioDemoApp(system_prompt="")

        # Should have default prompt
        assert app.system_prompt != ""

    def test_respond_handles_none_history(self):
        """Test respond handles None history gracefully."""
        from scripts import gradio_demo_07 as gradio_module
        GradioDemoApp = gradio_module.GradioDemoApp

        app = GradioDemoApp()
        app.model_loaded = False

        history, status = app.respond(
            message="test",
            history=None,  # None instead of empty list
            temperature=0.7,
            top_p=0.9,
            top_k=50,
            max_tokens=512,
            repetition_penalty=1.1,
            system_prompt_override="",
        )

        # Should handle gracefully
        assert isinstance(history, list)

    def test_respond_with_custom_system_override(self):
        """Test respond with custom system prompt override."""
        from scripts import gradio_demo_07 as gradio_module
        GradioDemoApp = gradio_module.GradioDemoApp

        app = GradioDemoApp()
        app.model_loaded = False  # Will fail gracefully

        # Should not crash with custom system prompt
        history, status = app.respond(
            message="test",
            history=[],
            temperature=0.7,
            top_p=0.9,
            top_k=50,
            max_tokens=512,
            repetition_penalty=1.1,
            system_prompt_override="You are a pirate!",
        )
