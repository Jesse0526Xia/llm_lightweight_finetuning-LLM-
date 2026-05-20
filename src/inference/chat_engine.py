"""
Multi-turn chat generation engine.
Supports streaming output, conversation history management, and
configurable generation parameters (temperature, top_p, etc.).
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, Generator, List, Optional


class ChatEngine:
    """Conversation-based text generation engine.

    Manages multi-turn conversation context, handles streaming token-by-token
    generation, and provides configurable decoding parameters for controlling
    output quality and creativity.

    The chat engine maintains an internal conversation history that grows with
    each exchange. History can be truncated when it exceeds the configured
    maximum context length to prevent OOM errors.

    Example:
        >>> engine = ChatEngine(model, tokenizer)
        >>> response = engine.chat("What is machine learning?")
        >>> response = engine.multi_turn_chat("And deep learning?")
        >>> engine.clear_history()
    """

    DEFAULT_GEN_KWARGS: Dict[str, Any] = {
        "temperature": 0.7,
        "top_p": 0.9,
        "top_k": 50,
        "max_new_tokens": 512,
        "repetition_penalty": 1.1,
        "do_sample": True,
        "pad_token_id": None,
    }

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        system_prompt: Optional[str] = None,
        max_history_turns: int = 20,
        max_context_length: int = 4096,
    ) -> None:
        """Initialize the Chat Engine.

        Args:
            model: Loaded language model (HuggingFace PreTrainedModel).
            tokenizer: Corresponding tokenizer for the model.
            system_prompt: Default system prompt prepended to all conversations.
                          If None, no system message is added.
            max_history_turns: Maximum number of conversation turns to keep
                               in history before truncation.
            max_context_length: Maximum token length for context window.
                                 Older messages are pruned when exceeded.
        """
        self.model = model
        self.tokenizer = tokenizer
        self.system_prompt = system_prompt
        self.max_history_turns = max_history_turns
        self.max_context_length = max_context_length

        # Conversation history: list of {"role": "...", "content": "..."}
        self.conversation_history: List[Dict[str, str]] = []

        # Generation statistics
        self.stats: Dict[str, Any] = {
            "total_queries": 0,
            "total_tokens_generated": 0,
            "total_latency_seconds": 0.0,
        }

        # Set default pad_token_id from tokenizer
        self.DEFAULT_GEN_KWARGS["pad_token_id"] = getattr(
            tokenizer, "pad_token_id", None
        ) or getattr(tokenizer, "eos_token_id", None)

    def chat(
        self,
        user_input: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 50,
        max_new_tokens: int = 512,
        repetition_penalty: float = 1.1,
        do_sample: bool = True,
        stream: bool = False,
    ) -> Generator[str, None, None] | str:
        """Generate a single-turn response (without updating history).

        Produces a response to the user input using the model's generation
        capabilities. Does NOT modify the internal conversation history;
        use multi_turn_chat() for conversational interactions.

        Args:
            user_input: The user's question or prompt.
            system_prompt: Override the default system prompt for this query.
            temperature: Sampling temperature (0=deterministic, 2=max creative).
            top_p: Nucleus sampling probability threshold.
            top_k: Top-k sampling cutoff.
            max_new_tokens: Maximum tokens to generate.
            repetition_penalty: Penalty for repeated tokens (>1 discourages repetition).
            do_sample: Use sampling vs greedy decoding.
            stream: If True, returns a generator yielding tokens one by one.

        Yields/Returns:
            Generated response text (streaming generator or complete string).
        """
        gen_kwargs = self._build_gen_kwargs(
            temperature=temperature, top_p=top_p, top_k=top_k,
            max_new_tokens=max_new_tokens, repetition_penalty=repetition_penalty,
            do_sample=do_sample,
        )

        # Build messages with system prompt override
        sys_prompt = system_prompt or self.system_prompt
        messages = []
        if sys_prompt:
            messages.append({"role": "system", "content": sys_prompt})
        messages.append({"role": "user", "content": user_input})

        if stream:
            yield from self._generate_stream(messages, gen_kwargs)
        else:
            return self._generate_full(messages, gen_kwargs)

    def multi_turn_chat(
        self,
        user_input: str,
        **kwargs,
    ) -> Generator[str, None, None] | str:
        """Generate a response in multi-turn conversational mode.

        Adds the user input to conversation history, generates a response,
        appends the response to history, and returns the generated text.
        Automatically manages context window by truncating old messages.

        Args:
            user_input: The user's latest message.
            **kwargs: Same generation parameters as chat() method.

        Yields/Returns:
            Generated response (streaming or complete string).
        """
        # Add user message to history
        self.conversation_history.append({
            "role": "user",
            "content": user_input,
        })

        # Truncate history if needed
        self._truncate_history_if_needed()

        # Build full message list
        messages = self._build_messages()

        # Get generation parameters (with defaults)
        gen_kwargs = self._build_gen_kwargs(**kwargs)

        # Determine if streaming
        is_stream = kwargs.get("stream", False)

        start_time = time.time()
        if is_stream:
            response_parts: List[str] = []
            for token in self._generate_stream(messages, gen_kwargs):
                response_parts.append(token)
                yield token
            full_response = "".join(response_parts)
        else:
            full_response = self._generate_full(messages, gen_kwargs)

        latency = time.time() - start_time

        # Add assistant response to history
        self.conversation_history.append({
            "role": "assistant",
            "content": full_response,
        })

        # Update stats
        self.stats["total_queries"] += 1
        self.stats["total_latency_seconds"] += latency
        self.stats["total_tokens_generated"] += len(
            self.tokenizer.encode(full_response)
        )

        if not is_stream:
            return full_response

    def clear_history(self) -> None:
        """Clear the entire conversation history."""
        self.conversation_history.clear()

    def get_history(self) -> List[Dict[str, str]]:
        """Return a copy of the current conversation history."""
        return list(self.conversation_history)

    def set_system_prompt(self, prompt: str) -> None:
        """Update the default system prompt.

        Args:
            prompt: New system prompt text.
        """
        self.system_prompt = prompt

    def get_stats(self) -> Dict[str, Any]:
        """Return generation statistics."""
        avg_latency = (
            self.stats["total_latency_seconds"] / max(self.stats["total_queries"], 1)
        )
        return {
            **self.stats,
            "avg_latency_seconds": round(avg_latency, 3),
            "history_length": len(self.conversation_history),
        }

    def _build_messages(self) -> List[Dict[str, str]]:
        """Build the full message list including system prompt and history."""
        messages: List[Dict[str, str]] = []

        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})

        messages.extend(self.conversation_history)
        return messages

    def _build_gen_kwargs(self, **overrides) -> Dict[str, Any]:
        """Merge default generation kwargs with user overrides."""
        kwargs = dict(self.DEFAULT_GEN_KWARGS)
        kwargs.update(overrides)
        # Ensure pad_token_id is set
        if kwargs.get("pad_token_id") is None:
            kwargs["pad_token_id"] = (
                getattr(self.tokenizer, "pad_token_id", None)
                or getattr(self.tokenizer, "eos_token_id", None)
            )
        return kwargs

    def _apply_chat_template(
        self, messages: List[Dict[str, str]]
    ) -> str:
        """Apply the tokenizer's chat template to format messages.

        Falls back to simple concatenation if chat template fails.

        Args:
            messages: List of role/content message dictionaries.

        Returns:
            Formatted text string ready for tokenization.
        """
        try:
            formatted = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            return formatted
        except Exception:
            # Fallback formatting
            parts: List[str] = []
            for msg in messages:
                role = msg.get("role", "unknown")
                content = msg.get("content", "")
                if role == "system":
                    parts.append(f"<|system|>\n{content}\n<|/system|>\n")
                elif role == "user":
                    parts.append(f"<|user|>\n{content}\n<|/user|>\n")
                elif role == "assistant":
                    parts.append(f"<|assistant|)\n{content}\n<|/assistant|>\n")
            parts.append("<|assistant|)\n")
            return "".join(parts)

    def _generate_full(
        self,
        messages: List[Dict[str, str]],
        gen_kwargs: Dict[str, Any],
    ) -> str:
        """Generate complete response (non-streaming).

        Args:
            messages: Formatted message list.
            gen_kwargs: Generation parameters.

        Returns:
            Complete generated response string.
        """
        text = self._apply_chat_template(messages)
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_context_length - gen_kwargs.get("max_new_tokens", 512),
        ).to(self.model.device)

        with self._maybe_no_grad():
            output_ids = self.model.generate(
                **inputs,
                **gen_kwargs,
            )

        # Decode only the new tokens (exclude input)
        new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
        response = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        return response.strip()

    def _generate_stream(
        self,
        messages: List[Dict[str, str]],
        gen_kwargs: Dict[str, Any],
    ) -> Generator[str, None, None]:
        """Generate response with streaming token-by-token output.

        Args:
            messages: Formatted message list.
            gen_kwargs: Generation parameters.

        Yields:
            Individual tokens as they are generated.
        """
        text = self._apply_chat_template(messages)
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_context_length - gen_kwargs.get("max_new_tokens", 512),
        ).to(self.model.device)

        stream_kwargs = dict(gen_kwargs)
        stream_kwargs["streamer"] = TextIteratorStreamer(
            self.tokenizer, skip_prompt=True, skip_special_tokens=True
        )

        from threading import Thread

        thread = Thread(
            target=self.model.generate,
            kwargs={**inputs, **stream_kwargs},
        )
        thread.start()

        try:
            for token_text in stream_kwargs["streamer"]:
                yield token_text
        finally:
            thread.join(timeout=120)

    @staticmethod
    def _maybe_no_grad():
        """Get torch.no_grad() context manager if available."""
        try:
            import torch
            return torch.no_grad()
        except ImportError:
            class NoOpContext:
                def __enter__(self): return self
                def __exit__(self, *args): pass
            return NoOpContext()

    def _truncate_history_if_needed(self) -> None:
        """Truncate old conversation history if it exceeds limits.

        Keeps the system prompt and most recent messages within
        max_history_turns while removing older exchanges.
        """
        if len(self.conversation_history) > self.max_history_turns * 2:
            # Keep only the last N turns (each turn = user + assistant)
            keep = self.max_history_turns * 2
            self.conversation_history = self.conversation_history[-keep:]

        # Also check token count
        try:
            full_text = self._apply_chat_template(self._build_messages())
            token_count = len(self.tokenizer.encode(full_text))

            if token_count > self.max_context_length * 0.9:
                # Aggressively truncate: keep only last 5 turns
                keep = min(10, len(self.conversation_history))
                self.conversation_history = self.conversation_history[-keep:]
        except Exception:
            pass  # Token counting failed, continue as-is


# Streaming support class
class TextIteratorStreamer:
    """Simple text iterator for streaming generation outputs."""

    def __init__(self, tokenizer, skip_prompt=False, skip_special_tokens=True):
        self.tokenizer = tokenizer
        self.skip_prompt = skip_prompt
        self.skip_special_tokens = skip_special_tokens
        self.queue: List[str] = []

    def put(self, value):
        if value is not None:
            text = self.tokenizer.decode(value, skip_special_tokens=self.skip_special_tokens)
            if text:
                self.queue.append(text)

    def end(self):
        pass

    def __iter__(self):
        return iter(self.queue)
