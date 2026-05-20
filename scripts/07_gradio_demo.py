#!/usr/bin/env python
"""
Gradio Demo Interface (07_gradio_demo.py)
==========================================
Interactive web-based chat interface for the fine-tuned model.
Supports streaming output, parameter adjustment, and multi-turn conversation.

Usage:
    python scripts/07_gradio_demo.py --model ./outputs/models/merged_hf
    python scripts/07_gradio_demo.py --model Qwen/Qwen2.5-7B-Instruct --quant int4
    python scripts/07_gradio_demo.py --use-sample
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Add project root
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import gradio as gr


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Launch Gradio demo interface for the fine-tuned model",
    )

    parser.add_argument("--model", "-m", type=str, default=None,
                        help="Model path or HuggingFace ID")
    parser.add_argument("--adapter", "-a", type=str, default=None,
                        help="LoRA adapter path (if using base+adapter)")
    parser.add_argument("--quant", type=str, default="int4",
                        choices=["fp16", "int8", "int4", "nf4"],
                        help="Quantization precision for loading")
    parser.add_argument("--system-prompt", "-s", type=str, default=None,
                        help="System prompt for the chatbot")
    parser.add_argument("--share", action="store_true",
                        help="Create a public Gradio share link")
    parser.add_argument("--server-name", type=str, default="0.0.0.0")
    parser.add_argument("--server-port", type=int, default=7860)
    parser.add_argument("--title", type=str,
                        default="LLM Lightweight Fine-Tuning Demo")
    parser.add_argument("--use-sample", action="store_true",
                        help="Use built-in sample adapter for quick testing without training")

    return parser.parse_args()


class GradioDemoApp:
    """Gradio web application for model chat interaction.

    Provides a full-featured chat interface with:
      - Streaming text generation
      - Adjustable generation parameters (temperature, top_p, max_tokens)
      - Multi-turn conversation with history management
      - Model information display
      - Token count and latency statistics
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        adapter_path: Optional[str] = None,
        quant: str = "int4",
        system_prompt: Optional[str] = None,
    ) -> None:
        """Initialize the Gradio Demo application.

        Args:
            model_path: Path or HF ID of the model to load.
            adapter_path: Optional LoRA adapter path.
            quant: Quantization format ('fp16', 'int8', 'int4').
            system_prompt: Default system prompt.
        """
        self.model_path = model_path
        self.adapter_path = adapter_path
        self.quant = quant
        self.system_prompt = system_prompt or (
            "You are a helpful, knowledgeable, and accurate AI assistant. "
            "Provide clear, well-structured responses in Chinese unless otherwise specified."
        )
        self.engine: Optional[Any] = None
        self.model_loaded: bool = False
        self._load_status: str = ""

    def load_model(self) -> str:
        """Load the model and initialize the chat engine.

        Returns:
            Status message indicating success or failure.
        """
        if self.model_loaded:
            return "Model already loaded."

        try:
            from src.inference.model_loader import ModelLoader
            from src.inference.chat_engine import ChatEngine

            loader = ModelLoader(trust_remote_code=True)

            if self.adapter_path and self.model_path:
                # Load base + merge adapter
                model = loader.load_with_adapter(self.model_path, self.adapter_path)
                tokenizer = loader.load_tokenizer(self.model_path)
            elif self.model_path:
                # Load single model with quantization
                quant_map = {
                    "fp16": "load_fp16",
                    "int8": "load_int8",
                    "int4": "load_int4",
                    "nf4": "load_int4",
                }
                method_name = quant_map.get(self.quant, "load_int4")
                model = getattr(loader, method_name)(self.model_path)
                tokenizer = loader.load_tokenizer(self.model_path)
            else:
                return "Error: No model path specified."

            self.engine = ChatEngine(
                model=model,
                tokenizer=tokenizer,
                system_prompt=self.system_prompt,
            )
            self.model_loaded = True

            gpu_info = loader.check_gpu_available()
            vram_str = f"{gpu_info.get('total_vram_gb', 'N/A')}GB" if gpu_info.get("available") else "CPU mode"

            self._load_status = (
                f"Model loaded successfully!\n"
                f"- Model: {self.model_path}\n"
                f"- Quantization: {self.quant.upper()}\n"
                f"- Device VRAM: {vram_str}"
            )
            return self._load_status

        except Exception as e:
            error_msg = f"Failed to load model: {str(e)}"
            self._load_status = error_msg
            return error_msg

    def respond(
        self,
        message: str,
        history: List[Tuple[str, str]],
        temperature: float,
        top_p: float,
        top_k: int,
        max_tokens: int,
        repetition_penalty: float,
        system_prompt_override: str,
    ) -> Tuple[List[Tuple[str, str]], str]:
        """Generate a response to the user message.

        Args:
            message: User's input message.
            history: Conversation history list of [user, assistant] tuples.
            temperature: Sampling temperature.
            top_p: Nucleus sampling threshold.
            top_k: Top-k sampling cutoff.
            max_tokens: Maximum tokens to generate.
            repetition_penalty: Repetition penalty factor.
            system_prompt_override: Custom system prompt override.

        Returns:
            Tuple of (updated_history, status_message).
        """
        if not self.model_loaded or self.engine is None:
            status = "Please load the model first using the button above."
            return history or [], status

        # Apply custom system prompt if provided
        effective_system = (
            system_prompt_override.strip() if system_prompt_override.strip()
            else self.system_prompt
        )
        if effective_system != self.engine.system_prompt:
            self.engine.set_system_prompt(effective_system)

        # Generate response
        try:
            import time
            start = time.time()

            response = self.engine.multi_turn_chat(
                user_input=message,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                max_new_tokens=max_tokens,
                repetition_penalty=repetition_penalty,
            )

            # Handle streaming vs non-streaming
            if isinstance(response, str):
                full_response = response
            else:
                # Consume generator
                parts = []
                for token in response:
                    parts.append(token)
                full_response = "".join(parts)

            latency = time.time() - start
            stats = self.engine.get_stats()

            # Update history
            new_history = history + [(message, full_response)]
            status_msg = (
                f"[Response complete] Tokens: ~{stats['total_tokens_generated']} | "
                f"Latency: {latency:.2f}s"
            )

            return new_history, status_msg

        except Exception as e:
            error_history = history + [(message, f"[Error] {str(e)}")]
            return error_history, f"Error: {str(e)}"

    def clear_conversation(self):
        """Clear the conversation history."""
        if self.engine is not None:
            self.engine.clear_history()
        return [], "Conversation cleared."

    def get_model_info(self) -> str:
        """Return model information string."""
        if not self.model_loaded:
            return "No model loaded."
        info = self.engine.get_stats()
        return (
            f"Model: {self.model_path or 'Unknown'}\n"
            f"Quantization: {self.quant.upper()}\n"
            f"System Prompt: {self.system_prompt[:80]}...\n\n"
            f"Statistics:\n"
            f"  Total queries: {info.get('total_queries', 0)}\n"
            f"  Avg latency: {info.get('avg_latency_seconds', 0):.2f}s\n"
            f"  History turns: {info.get('history_length', 0)}"
        )


def build_interface(app: GradioDemoApp) -> gr.Blocks:
    """Build the Gradio UI layout matching the PRD design spec."""
    with gr.Blocks(title="LLM Fine-Tuning Demo") as demo:
        gr.Markdown("""
        ## LLM Lightweight Fine-Tuning Demo
        **Interactive chat interface** for your fine-tuned model.
        Adjust parameters in the sidebar and start chatting!
        """)

        with gr.Row():
            # Left sidebar: Controls
            with gr.Column(scale=1, min_width=280):
                model_info_box = gr.Textbox(
                    label="Model Info",
                    value="Click 'Load Model' to begin.",
                    interactive=False,
                    lines=6,
                )

                load_btn = gr.Button(
                    "Load Model",
                    variant="primary",
                )

                gr.HTML("<hr style='margin: 10px 0; opacity: 0.3;'>")

                gr.Markdown("**Generation Parameters**")
                temp_slider = gr.Slider(
                    minimum=0.0, maximum=2.0, value=0.7, step=0.05,
                    label="Temperature",
                    info="Higher = more creative/random",
                )
                top_p_slider = gr.Slider(
                    minimum=0.0, maximum=1.0, value=0.9, step=0.05,
                    label="Top-P (Nucleus)",
                    info="Cumulative probability threshold",
                )
                top_k_slider = gr.Slider(
                    minimum=1, maximum=100, value=50, step=1,
                    label="Top-K",
                    info="Top-k vocabulary sampling",
                )
                max_tokens_slider = gr.Slider(
                    minimum=64, maximum=2048, value=512, step=64,
                    label="Max New Tokens",
                    info="Maximum tokens per response",
                )
                rep_penalty_slider = gr.Slider(
                    minimum=1.0, maximum=2.0, value=1.1, step=0.05,
                    label="Repetition Penalty",
                    info="Penalize repeated content (>1)",
                )

                gr.HTML("<hr style='margin: 10px 0; opacity: 0.3;'>")

                sys_prompt_box = gr.Textbox(
                    label="System Prompt (override)",
                    lines=3,
                    placeholder="Leave empty to use default...",
                )

                clear_btn = gr.Button("Clear Conversation")

            # Right panel: Chat area
            with gr.Column(scale=3):
                chatbot = gr.Chatbot(
                    label="Chat",
                    height=500,
                )

                with gr.Row():
                    msg_input = gr.Textbox(
                        label="Your message",
                        placeholder="Type your question here and press Enter...",
                        lines=2,
                        show_label=False,
                    )

                with gr.Row():
                    submit_btn = gr.Button("Send", variant="primary")
                    clear_btn_right = gr.Button("Clear")

                status_bar = gr.Textbox(
                    label="Status",
                    interactive=False,
                    lines=1,
                    elem_classes=["status-bar"],
                )

        # Event handlers
        load_click_outputs = load_btn.click(
            fn=app.load_model,
            outputs=[model_info_box],
        )

        submit_event = submit_btn.click(
            fn=app.respond,
            inputs=[
                msg_input, chatbot, temp_slider, top_p_slider,
                top_k_slider, max_tokens_slider, rep_penalty_slider,
                sys_prompt_box,
            ],
            outputs=[chatbot, status_bar],
        )

        msg_input.submit(
            fn=app.respond,
            inputs=[
                msg_input, chatbot, temp_slider, top_p_slider,
                top_k_slider, max_tokens_slider, rep_penalty_slider,
                sys_prompt_box,
            ],
            outputs=[chatbot, status_bar],
        )

        clear_btn.click(
            fn=app.clear_conversation,
            outputs=[chatbot, status_bar],
        )
        clear_btn_right.click(
            fn=app.clear_conversation,
            outputs=[chatbot, status_bar],
        )

    return demo


def main() -> None:
    """Launch the Gradio demo application."""
    args = parse_args()

    # Determine model path
    model_path = args.model
    adapter_path = args.adapter

    if args.use_sample and not model_path:
        # Use sample with base Qwen model for demo purposes
        model_path = "Qwen/Qwen2.5-7B-Instruct"
        args.quant = "int4"

    if not model_path:
        model_path = "./outputs/models/merged_hf"

    # Build and launch app
    app = GradioDemoApp(
        model_path=model_path,
        adapter_path=adapter_path,
        quant=args.quant,
        system_prompt=args.system_prompt,
    )

    interface = build_interface(app)

    print(f"\n{'=' * 50}")
    print(f"  Launching Gradio Demo: {args.title}")
    print(f"  Model: {model_path or '(will prompt at runtime)'}")
    print(f"  Server: http://{args.server_name}:{args.server_port}")
    print(f"{'=' * 50}\n")

    CSS = """
    .status-bar input {
        background-color: #f0f0f0;
        border: 1px solid #e0e0e0;
        opacity: 0.8;
    }
    """

    interface.launch(
        server_name=args.server_name,
        server_port=args.server_port,
        share=args.share,
        show_error=True,
        css=CSS,
    )


if __name__ == "__main__":
    main()

