from __future__ import annotations

from pathlib import Path
from datetime import datetime
from typing import TYPE_CHECKING

from benchmark.core.config import (
    BenchmarkConfig,
    ModelConfig,
    DatasetConfig,
)

if TYPE_CHECKING:
    from benchmark.core.experiment import ExperimentResult


class ReportGenerator:

    @staticmethod
    def generate(
        config: BenchmarkConfig,
        model: ModelConfig,
        dataset: DatasetConfig,
        result: "ExperimentResult",
        output_dir: str | Path,
    ):

        output_dir = Path(output_dir)

        timestamp = datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        )

        # -----------------------
        # Markdown Report
        # -----------------------

        report = f"""# Benchmark Report

Generated: {timestamp}

---

## Model

{model.model_id}

## Dataset

{dataset.name}

## Task

{config.task}

---

## Metrics

"""

        for metric, value in result.metrics.items():
            report += f"- **{metric}**: {value}\n"

        report += """

---

## Samples

| Prediction | Reference |
|------------|-----------|
"""

        for pred, ref in zip(
            result.predictions[:5],
            result.references[:5],
        ):
            pred = pred.replace("|", "\\|")
            ref = ref.replace("|", "\\|")
            report += f"| {pred} | {ref} |\n"

        with open(
            output_dir / "report.md",
            "w",
            encoding="utf-8",
        ) as f:
            f.write(report)

        # -----------------------
        # HTML Report
        # -----------------------

        metrics_html = "".join(
            f"<tr><td>{k}</td><td>{v}</td></tr>"
            for k, v in result.metrics.items()
        )

        samples_html = "".join(
            f"<tr><td>{p}</td><td>{r}</td></tr>"
            for p, r in zip(
                result.predictions[:5],
                result.references[:5],
            )
        )

        html = f"""
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>IndicLLM-Bench Report</title>

<style>
body {{
    font-family: Arial, sans-serif;
    margin: 40px;
}}

table {{
    border-collapse: collapse;
    width: 100%;
}}

th, td {{
    border: 1px solid #ddd;
    padding: 8px;
}}

th {{
    background: #f5f5f5;
}}

h1 {{
    color: #2563eb;
}}
</style>

</head>

<body>

<h1>IndicLLM-Bench Report</h1>

<p><b>Generated:</b> {timestamp}</p>

<p><b>Model:</b> {model.model_id}</p>

<p><b>Dataset:</b> {dataset.name}</p>

<p><b>Task:</b> {config.task}</p>

<h2>Metrics</h2>

<table>
<tr>
<th>Metric</th>
<th>Value</th>
</tr>

{metrics_html}

</table>

<h2>Predictions</h2>

<table>

<tr>
<th>Prediction</th>
<th>Reference</th>
</tr>

{samples_html}

</table>

</body>
</html>
"""

        with open(
            output_dir / "report.html",
            "w",
            encoding="utf-8",
        ) as f:
            f.write(html)