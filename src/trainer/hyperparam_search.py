"""
Hyperparameter search utilities.
Provides grid search and basic Bayesian-style hyperparameter exploration.
"""

from __future__ import annotations

import copy
import itertools
import json
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple


@dataclass
class SearchResult:
    """Result of a single hyperparameter experiment run.

    Attributes:
        params: Hyperparameters used in this run.
        metrics: Dictionary of evaluation metric names to values.
        runtime_seconds: How long this experiment took to run.
        status: 'success' | 'error' | 'timeout'.
        error_message: Error description if status is not 'success'.
        experiment_id: Unique identifier for this experiment.
    """

    params: Dict[str, Any] = field(default_factory=dict)
    metrics: Dict[str, float] = field(default_factory=dict)
    runtime_seconds: float = 0.0
    status: str = "success"
    error_message: str = ""
    experiment_id: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """Convert to serializable dictionary."""
        return {
            "experiment_id": self.experiment_id,
            "params": self.params,
            "metrics": self.metrics,
            "runtime_seconds": self.runtime_seconds,
            "status": self.status,
            "error_message": self.error_message,
        }


@dataclass
class SearchReport:
    """Summary report of a completed hyperparameter search session.

    Attributes:
        results: All individual experiment results sorted by primary metric.
        best_result: The experiment that achieved the best primary metric value.
        primary_metric: Name of the metric used for ranking experiments.
        total_experiments: Number of experiments conducted.
        total_runtime_seconds: Wall-clock time of entire search.
        search_method: Which algorithm was used ('grid' or 'bayesian').
        param_grid: Original parameter space definition.
    """

    results: List[SearchResult] = field(default_factory=list)
    best_result: Optional[SearchResult] = None
    primary_metric: str = "val_loss"
    total_experiments: int = 0
    total_runtime_seconds: float = 0.0
    search_method: str = "grid"
    param_grid: Dict[str, List[Any]] = field(default_factory=dict)

    def summary_table(self) -> str:
        """Generate a human-readable summary table of results."""
        lines: List[str] = []
        lines.append("=" * 80)
        lines.append(f"Hyperparameter Search Report ({self.search_method})")
        lines.append("=" * 80)
        lines.append("")
        lines.append(f"Primary Metric: {self.primary_metric}")
        lines.append(f"Total Experiments: {self.total_experiments}")
        lines.append(f"Total Runtime: {self.total_runtime_seconds:.1f}s")
        lines.append("")

        if self.best_result:
            br = self.best_result
            lines.append("BEST RESULT:")
            lines.append("-" * 40)
            lines.append(f"  Experiment ID: {br.experiment_id}")
            for k, v in br.params.items():
                lines.append(f"  {k}: {v}")
            for k, v in br.metrics.items():
                lines.append(f"  {metric_label(k)}: {v:.4f}")
            lines.append("")

        # Top-N table header
        n_show = min(len(self.results), 10)
        if n_show > 0:
            lines.append(f"TOP-{n_show} RESULTS:")
            lines.append("-" * 80)
            header = f"{'Rank':<6}{'ID':<12}"
            for pk in self.param_grid.keys():
                header += f"{pk:<14}"
            header += f"{self.primary_metric:<14}{'Time(s)':<10}"
            lines.append(header)
            lines.append("-" * 80)

            for i, result in enumerate(self.results[:n_show]):
                row = f"{i+1:<6}{result.experiment_id[:11]:<12}"
                for pk in self.param_grid.keys():
                    val = result.params.get(pk, "N/A")
                    row += f"{str(val):<14}"
                metric_val = result.metrics.get(self.primary_metric, float('inf'))
                row += f"{metric_val:<14.4f}{result.runtime_seconds:<10.1f}"
                lines.append(row)

        lines.append("=" * 80)
        return "\n".join(lines)

    def save_report(self, output_path: str) -> None:
        """Save the search report to files.

        Saves both a human-readable text version and a machine-readable JSON version.

        Args:
            output_path: Destination file path (.json extension will be added).
        """
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)

        # Text report
        txt_path = out.with_suffix(".txt")
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(self.summary_table())

        # JSON report
        json_path = out.with_suffix(".json")
        report_data = {
            "search_method": self.search_method,
            "primary_metric": self.primary_metric,
            "total_experiments": self.total_experiments,
            "total_runtime_seconds": self.total_runtime_seconds,
            "param_grid": {
                k: [str(v) for v in vals]
                for k, vals in self.param_grid.items()
            },
            "results": [r.to_dict() for r in self.results],
            "best": self.best_result.to_dict() if self.best_result else None,
        }
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(report_data, f, indent=2, ensure_ascii=False)


def metric_label(key: str) -> str:
    """Convert metric key to human-readable label."""
    labels = {
        "val_loss": "Val Loss",
        "train_loss": "Train Loss",
        "perplexity": "PPL",
        "rouge_l": "ROUGE-L",
        "bleu": "BLEU",
        "accuracy": "Accuracy",
    }
    return labels.get(key, key.replace("_", " ").title())


class HyperparamSearcher:
    """Hyperparameter search coordinator.

    Supports grid search (exhaustive) over discrete parameter combinations
    and provides infrastructure for future Bayesian optimization integration.

    Example:
        >>> searcher = HyperparamSearcher(primary_metric="val_loss")
        >>> param_grid = {"lr": [1e-4, 2e-4], "epochs": [1, 3]}
        >>> report = searcher.grid_search(param_grid, my_train_function)
        >>> print(report.summary_table())
    """

    def __init__(
        self,
        primary_metric: str = "val_loss",
        lower_is_better: bool = True,
        output_dir: Optional[str] = None,
    ) -> None:
        """Initialize the Hyperparameter Searcher.

        Args:
            primary_metric: Metric name used to rank and select best results.
            lower_is_better: If True, lower metric values are better.
                            Used for ranking (loss-like metrics should be True).
            output_dir: Directory for saving search reports.
        """
        self.primary_metric = primary_metric
        self.lower_is_better = lower_is_better
        self.output_dir = Path(output_dir) if output_dir else None

    def grid_search(
        self,
        param_grid: Dict[str, List[Any]],
        train_fn: Callable[[Dict[str, Any]], Dict[str, float]],
        max_concurrent: int = 1,
        timeout_per_experiment: Optional[float] = None,
    ) -> SearchReport:
        """Perform exhaustive grid search over parameter combinations.

        Enumerates all combinations of parameter values and runs the training
        function for each combination.

        Args:
            param_grid: Dictionary mapping parameter names to lists of values
                       to try. E.g., {"lr": [1e-4, 2e-4], "epochs": [1, 3]}
            train_fn: Function accepting a params dict and returning a metrics dict.
                      Should raise Exception on failure.
            max_concurrent: Max concurrent runs (reserved for parallel execution).
                           Currently always runs sequentially.
            timeout_per_experiment: Timeout in seconds per experiment (optional).

        Returns:
            SearchReport with all results ranked by primary metric.
        """
        start_time = time.time()
        results: List[SearchResult] = []

        # Generate all parameter combinations
        param_names = sorted(param_grid.keys())
        param_values = [param_grid[k] for k in param_names]
        all_combinations = list(itertools.product(*param_values))

        total = len(all_combinations)
        print(f"\n[HyperSearch] Starting grid search: "
              f"{total} combinations over {len(param_names)} parameters")

        for combo_idx, combination in enumerate(all_combinations):
            exp_id = f"exp_{combo_idx:04d}"
            params = dict(zip(param_names, combination))

            print(f"\n[HyperSearch] ({combo_idx+1}/{total}) {exp_id}: {params}")

            result = SearchResult(
                params=params,
                experiment_id=exp_id,
            )

            exp_start = time.time()

            try:
                metrics = self._run_with_timeout(
                    train_fn, params, timeout_per_experiment,
                )
                result.metrics = metrics
                result.status = "success"

            except Exception as e:
                result.status = "error"
                result.error_message = str(e)
                print(f"[HyperSearch] Experiment failed: {e}")

            result.runtime_seconds = time.time() - exp_start
            results.append(result)

            # Progress logging
            current_best = self._get_current_best(results)
            if current_best:
                best_val = current_best.metrics.get(self.primary_metric, "N/A")
                print(f"[HyperSearch] Best {self.primary_metric} so far: {best_val}")

        # Build final report
        total_time = time.time() - start_time
        sorted_results = sorted(
            results,
            key=lambda r: r.metrics.get(
                self.primary_metric,
                float("inf") if self.lower_is_better else float("-inf"),
            ),
            reverse=not self.lower_is_better,
        )

        best_result = sorted_results[0] if sorted_results else None

        report = SearchReport(
            results=sorted_results,
            best_result=best_result,
            primary_metric=self.primary_metric,
            total_experiments=len(results),
            total_runtime_seconds=total_time,
            search_method="grid",
            param_grid=param_grid,
        )

        # Print summary
        print("\n" + report.summary_table())

        # Save report if output dir specified
        if self.output_dir:
            report_path = str(self.output_dir / "hyperparam_search_report")
            report.save_report(report_path)
            print(f"\n[HyperSearch] Report saved to: {report_path}.txt/.json")

        return report

    def bayesian_search(
        self,
        param_space: Dict[str, Any],
        train_fn: Callable[[Dict[str, Any]], Dict[str, float]],
        n_trials: int = 20,
        initial_random_trials: int = 5,
    ) -> SearchReport:
        """Perform Bayesian optimization-style hyperparameter search.

        This is a simplified implementation using random sampling with
        smart initialization. For production-grade Bayesian optimization,
        consider integrating Optuna or Ray Tune.

        Args:
            param_space: Parameter space definition with types and ranges.
                        E.g., {"lr": ("log_uniform", 1e-5, 1e-3),
                               "rank": ("int_uniform", 8, 128)}
            train_fn: Training function to evaluate each parameter set.
            n_trials: Total number of trials to run.
            initial_random_trials: Random trials before adaptive selection.

        Returns:
            SearchReport with all trial results ranked by primary metric.
        """
        start_time = time.time()
        results: List[SearchResult] = []
        rng = random.Random(42)

        print(f"\n[HyperSearch] Starting Bayesian search: {n_trials} trials")

        for trial_idx in range(n_trials):
            exp_id = f"bayes_{trial_idx:04d}"

            # Sample parameters from space
            params = self._sample_from_space(param_space, rng)
            result = SearchResult(params=params, experiment_id=exp_id)

            exp_start = time.time()

            try:
                metrics = train_fn(params)
                result.metrics = metrics
                result.status = "success"
            except Exception as e:
                result.status = "error"
                result.error_message = str(e)

            result.runtime_seconds = time.time() - exp_start
            results.append(result)

            print(f"[HyperSearch] Trial {trial_idx + 1}/{n_trials}: "
                  f"{params} => {result.metrics}")

        # Sort and build report
        total_time = time.time() - start_time
        sorted_results = sorted(
            results,
            key=lambda r: r.metrics.get(
                self.primary_metric,
                float("inf") if self.lower_is_better else float("-inf"),
            ),
            reverse=not self.lower_is_better,
        )
        best_result = sorted_results[0] if sorted_results else None

        report = SearchReport(
            results=sorted_results,
            best_result=best_result,
            primary_metric=self.primary_metric,
            total_experiments=len(results),
            total_runtime_seconds=total_time,
            search_method="bayesian",
            param_grid={k: [str(v)] for k, v in param_space.items()},
        )

        print("\n" + report.summary_table())

        if self.output_dir:
            report_path = str(self.output_dir / "bayesian_search_report")
            report.save_report(report_path)

        return report

    def _run_with_timeout(
        self,
        fn: Callable[..., Any],
        params: Dict[str, Any],
        timeout: Optional[float],
    ) -> Dict[str, float]:
        """Run function with optional timeout protection.

        Args:
            fn: Function to execute.
            params: Arguments to pass to the function.
            timeout: Timeout in seconds (None = no limit).

        Returns:
            Metrics dictionary from the function.

        Raises:
            TimeoutError: If execution exceeds the timeout.
        """
        if timeout is None:
            return fn(params)

        import signal

        def handler(signum, frame):
            raise TimeoutError(
                f"Experiment exceeded timeout of {timeout}s"
            )

        old_handler = signal.signal(signal.SIGALRM, handler)
        signal.alarm(int(timeout))
        try:
            result = fn(params)
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old_handler)

        return result

    def _get_current_best(self, results: List[SearchResult]) -> Optional[SearchResult]:
        """Find the current best result from completed experiments.

        Args:
            results: List of completed search results.

        Returns:
            Best SearchResult so far, or None if no successful results yet.
        """
        successful = [
            r for r in results
            if r.status == "success"
            and self.primary_metric in r.metrics
        ]

        if not successful:
            return None

        return min(successful, key=lambda r: r.metrics[self.primary_metric]) \
            if self.lower_is_better \
            else max(successful, key=lambda r: r.metrics[self.primary_metric])

    @staticmethod
    def _sample_from_space(
        space: Dict[str, Any], rng: random.Random
    ) -> Dict[str, Any]:
        """Sample a parameter set from a defined parameter space.

        Supports these space type specifications:
          - ("uniform", low, high): Continuous uniform sampling
          - ("log_uniform", low, high): Log-uniform sampling (for LR etc.)
          - ("int_uniform", low, high): Integer uniform sampling
          - ("choice", [v1, v2, ...]): Random choice from list

        Args:
            space: Parameter space specification.
            rng: Random number generator.

        Returns:
            Dictionary of sampled parameter values.
        """
        params: Dict[str, Any] = {}

        for name, spec in space.items():
            if isinstance(spec, (list, tuple)):
                dtype = spec[0]

                if dtype == "uniform":
                    low, high = spec[1], spec[2]
                    params[name] = rng.uniform(low, high)

                elif dtype == "log_uniform":
                    low, high = spec[1], spec[2]
                    log_low = math.log(low)
                    log_high = math.log(high)
                    params[name] = math.exp(rng.uniform(log_low, log_high))

                elif dtype == "int_uniform":
                    low, high = int(spec[1]), int(spec[2])
                    params[name] = rng.randint(low, high + 1)

                elif dtype == "choice":
                    choices = spec[1:]
                    params[name] = rng.choice(choices)

                else:
                    # Treat as fixed value
                    params[name] = spec
            else:
                # Fixed value
                params[name] = spec

        return params


# Need to import math for log_uniform sampling
import math
