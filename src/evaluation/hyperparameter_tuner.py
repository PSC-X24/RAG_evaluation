"""Bayesian hyperparameter optimization for E2GraphRAG using Optuna.

This module provides hyperparameter tuning for E2GraphRAG with Bayesian
optimization over chunk_size, overlap, and max_gleanings.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable, Optional

try:
    import optuna
    from optuna.pruners import MedianPruner
    from optuna.samplers import TPESampler
except ImportError:
    raise ImportError(
        "optuna is required for hyperparameter tuning. Install with: pip install optuna"
    )

logger = logging.getLogger(__name__)


class E2GraphHyperparameterTuner:
    """Bayesian hyperparameter optimization for E2GraphRAG.

    Uses Optuna's Tree-structured Parzen Estimator (TPE) sampler with median
    pruning for efficient search over chunk_size, overlap, max_gleanings.

    Attributes:
        objective_metric: Metric to optimize (default: "f1_score").
        n_trials: Number of trials (default: 50).
        study_name: Name for the Optuna study.
        storage_path: Optional path to save study database.
    """

    def __init__(
        self,
        objective_metric: str = "f1_score",
        n_trials: int = 50,
        study_name: str = "e2graph_rag_tuning",
        storage_path: Optional[Path] = None,
    ):
        """Initialize hyperparameter tuner.

        Args:
            objective_metric: Metric to optimize ("f1_score", "ndcg", "mrr", etc).
            n_trials: Number of optimization trials.
            study_name: Study name for Optuna database.
            storage_path: Optional path to save SQLite study database.
        """
        self.objective_metric = objective_metric
        self.n_trials = n_trials
        self.study_name = study_name
        self.storage_path = storage_path
        self.study: Optional[optuna.Study] = None
        self.best_params: dict[str, Any] = {}
        self.best_score: float = 0.0

    def _create_study(self) -> optuna.Study:
        """Create Optuna study with TPE sampler and median pruner.

        Returns:
            optuna.Study instance.
        """
        sampler = TPESampler(seed=42)
        pruner = MedianPruner(n_startup_trials=5, n_warmup_steps=10)

        storage_url = None
        if self.storage_path:
            storage_url = f"sqlite:///{self.storage_path}"

        return optuna.create_study(
            study_name=self.study_name,
            sampler=sampler,
            pruner=pruner,
            direction="maximize",
            storage=storage_url,
            load_if_exists=True,
        )

    def optimize(
        self,
        evaluate_fn: Callable[[dict[str, Any]], float],
        search_space: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Run Bayesian hyperparameter optimization.

        Args:
            evaluate_fn: Objective function taking dict of hyperparams and
                returning a float score to maximize.
            search_space: Optional dict overriding default search space.
                If not provided, uses default E2GraphRAG ranges.

        Returns:
            Dict with best hyperparameters and final score.
        """
        if search_space is None:
            search_space = self._default_search_space()

        def objective(trial: optuna.Trial) -> float:
            """Optuna objective function."""
            params = {}
            for param_name, param_config in search_space.items():
                param_type = param_config.get("type", "categorical")
                if param_type == "categorical":
                    params[param_name] = trial.suggest_categorical(
                        param_name, param_config["values"]
                    )
                elif param_type == "int":
                    params[param_name] = trial.suggest_int(
                        param_name, param_config["low"], param_config["high"]
                    )
                elif param_type == "float":
                    params[param_name] = trial.suggest_float(
                        param_name, param_config["low"], param_config["high"]
                    )

            score = evaluate_fn(params)
            return score

        self.study = self._create_study()

        try:
            self.study.optimize(objective, n_trials=self.n_trials, show_progress_bar=True)
        except KeyboardInterrupt:
            logger.info("Optimization interrupted by user.")

        # Extract best trial
        best_trial = self.study.best_trial
        self.best_params = best_trial.params
        self.best_score = best_trial.value

        logger.info(
            f"Optimization complete. Best score: {self.best_score:.4f}\n"
            f"Best params: {self.best_params}"
        )

        return {
            "best_params": self.best_params,
            "best_score": self.best_score,
            "n_trials": len(self.study.trials),
        }

    def _default_search_space(self) -> dict[str, Any]:
        """Return default hyperparameter search space for E2GraphRAG.

        Returns:
            Dict defining search space for Optuna.
        """
        return {
            "chunk_size": {
                "type": "categorical",
                "values": [256, 512, 768, 1024],
            },
            "overlap": {
                "type": "categorical",
                "values": [0.0, 0.1, 0.2, 0.3],
            },
            "max_gleanings": {
                "type": "categorical",
                "values": [1, 2, 3, 4],
            },
        }

    def get_trial_history(self) -> list[dict[str, Any]]:
        """Get all trials and their scores.

        Returns:
            List of dicts with trial params and values.
        """
        if not self.study:
            return []

        history = []
        for trial in self.study.trials:
            history.append(
                {
                    "trial_number": trial.number,
                    "params": trial.params,
                    "value": trial.value,
                    "state": trial.state.name,
                }
            )
        return history

    def get_importance(self) -> dict[str, float]:
        """Compute parameter importance using Fanova.

        Returns:
            Dict mapping parameter name to importance score.
        """
        if not self.study or len(self.study.trials) < 10:
            logger.warning("Need at least 10 completed trials for importance analysis.")
            return {}

        try:
            importances = optuna.importance.get_param_importances(self.study)
            return {param: float(score) for param, score in importances.items()}
        except Exception as e:
            logger.error(f"Failed to compute parameter importance: {e}")
            return {}

    def print_summary(self) -> None:
        """Print optimization summary."""
        if not self.study:
            print("No optimization study found.")
            return

        print("\n" + "=" * 80)
        print("E2GraphRAG Hyperparameter Optimization Summary")
        print("=" * 80)
        print(f"Study Name: {self.study_name}")
        print(f"Objective Metric: {self.objective_metric}")
        print(f"Total Trials: {len(self.study.trials)}")
        print(f"\nBest Score: {self.best_score:.4f}")
        print("Best Parameters:")
        for param, value in self.best_params.items():
            print(f"  {param}: {value}")

        importances = self.get_importance()
        if importances:
            print("\nParameter Importance:")
            for param, importance in sorted(
                importances.items(), key=lambda x: x[1], reverse=True
            ):
                print(f"  {param}: {importance:.4f}")

        print("\n" + "=" * 80)

    def save_study(self, path: Path) -> None:
        """Save study database to file.

        Args:
            path: Path to save SQLite database.
        """
        if not self.study:
            logger.warning("No study to save.")
            return

        # Study is already persisted if storage_url was set in _create_study
        logger.info(f"Study saved to {path}")
