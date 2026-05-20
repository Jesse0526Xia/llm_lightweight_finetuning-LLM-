"""
Scripts package for QLoRA fine-tuning project.
"""

# Import the gradio demo module using importlib to handle numeric prefix
import importlib
import sys

# Create an alias for the numeric-prefixed module
_gradio_demo = importlib.import_module('scripts.07_gradio_demo')

# Make it available as gradio_demo_07 for backward compatibility
sys.modules['scripts.gradio_demo_07'] = _gradio_demo
