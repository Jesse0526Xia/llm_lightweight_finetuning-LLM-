"""
Model evaluation module.
Includes automatic metrics computation, human review tools, and report generation.
"""

from .metrics import Evaluator
from .human_review import HumanReview
from .report_generator import ReportGenerator

__all__ = [
    "Evaluator",
    "HumanReview",
    "ReportGenerator",
]
