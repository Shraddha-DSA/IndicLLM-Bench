from __future__ import annotations

from typing import Dict, Type, Any


class Registry:
    """
    Global registry for all benchmark components.

    Stores:
    - Models
    - Datasets
    - Tasks
    - Metrics
    - Evaluators
    """

    _models: Dict[str, Type[Any]] = {}
    _datasets: Dict[str, Type[Any]] = {}
    _tasks: Dict[str, Type[Any]] = {}
    _metrics: Dict[str, Type[Any]] = {}
    _evaluators: Dict[str, Type[Any]] = {}

    # ---------------- MODELS ---------------- #

    @classmethod
    def register_model(cls, name: str):

        def decorator(model_cls):
            cls._models[name.lower()] = model_cls
            return model_cls

        return decorator

    @classmethod
    def get_model(cls, name: str):

        if name.lower() not in cls._models:
            raise ValueError(f"Unknown model: {name}")

        return cls._models[name.lower()]

    @classmethod
    def models(cls):
        return list(cls._models.keys())

    # ---------------- DATASETS ---------------- #

    @classmethod
    def register_dataset(cls, name: str):

        def decorator(dataset_cls):
            cls._datasets[name.lower()] = dataset_cls
            return dataset_cls

        return decorator

    @classmethod
    def get_dataset(cls, name: str):

        if name.lower() not in cls._datasets:
            raise ValueError(f"Unknown dataset: {name}")

        return cls._datasets[name.lower()]

    @classmethod
    def datasets(cls):
        return list(cls._datasets.keys())

    # ---------------- TASKS ---------------- #

    @classmethod
    def register_task(cls, name: str):

        def decorator(task_cls):
            cls._tasks[name.lower()] = task_cls
            return task_cls

        return decorator

    @classmethod
    def get_task(cls, name: str):

        if name.lower() not in cls._tasks:
            raise ValueError(f"Unknown task: {name}")

        return cls._tasks[name.lower()]

    @classmethod
    def tasks(cls):
        return list(cls._tasks.keys())

    # ---------------- METRICS ---------------- #

    @classmethod
    def register_metric(cls, name: str):

        def decorator(metric_cls):
            cls._metrics[name.lower()] = metric_cls
            return metric_cls

        return decorator

    @classmethod
    def get_metric(cls, name: str):

        if name.lower() not in cls._metrics:
            raise ValueError(f"Unknown metric: {name}")

        return cls._metrics[name.lower()]

    @classmethod
    def metrics(cls):
        return list(cls._metrics.keys())

    # ---------------- EVALUATORS ---------------- #

    @classmethod
    def register_evaluator(cls, name: str):

        def decorator(eval_cls):
            cls._evaluators[name.lower()] = eval_cls
            return eval_cls

        return decorator

    @classmethod
    def get_evaluator(cls, name: str):

        if name.lower() not in cls._evaluators:
            raise ValueError(f"Unknown evaluator: {name}")

        return cls._evaluators[name.lower()]

    @classmethod
    def evaluators(cls):
        return list(cls._evaluators.keys())

    # ---------------- SUMMARY ---------------- #

    @classmethod
    def summary(cls):

        return {
            "models": cls.models(),
            "datasets": cls.datasets(),
            "tasks": cls.tasks(),
            "metrics": cls.metrics(),
            "evaluators": cls.evaluators(),
        }