#!/usr/bin/env python3
"""Aggregate per-platform evaluation outputs into one pooled result directory."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


SPECIAL_KEYS = {"method", "coverage", "total"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aggregate multiple eval result directories into one pooled summary.",
    )
    parser.add_argument("--input-dirs", nargs="+", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def _iter_metric_entries(result: dict) -> list[tuple[str, str, dict | str]]:
    entries = []
    for group_name, group_data in result.items():
        if group_name in SPECIAL_KEYS or not isinstance(group_data, dict):
            continue
        for metric_name, metric_value in group_data.items():
            if metric_name == "group_mean":
                continue
            entries.append((group_name, metric_name, metric_value))
    return entries


def _combine_stats(weighted_stats: list[tuple[int, dict]]) -> dict[str, float]:
    total_n = sum(weight for weight, _ in weighted_stats)
    if total_n <= 0:
        return {"mean": 0.0, "std": 0.0}

    mean = sum(weight * float(stats["mean"]) for weight, stats in weighted_stats) / total_n

    if total_n == 1:
        return {"mean": round(mean, 4), "std": 0.0}

    ss = 0.0
    for weight, stats in weighted_stats:
        if weight <= 0:
            continue
        local_mean = float(stats["mean"])
        local_std = float(stats.get("std", 0.0))
        if weight > 1:
            ss += (weight - 1) * (local_std ** 2)
        ss += weight * ((local_mean - mean) ** 2)

    variance = ss / max(total_n - 1, 1)
    combined = {"mean": round(mean, 4), "std": round(math.sqrt(max(variance, 0.0)), 4)}

    extra_keys = {
        key
        for _, stats in weighted_stats
        for key in stats
        if key not in {"mean", "std"}
    }
    for key in sorted(extra_keys):
        values = [stats[key] for _, stats in weighted_stats if key in stats]
        if values and all(isinstance(value, (int, float)) for value in values):
            total = sum(values)
            combined[key] = int(total) if all(isinstance(value, int) for value in values) else round(total, 4)

    return combined


def aggregate_method_results(method: str, results: list[dict]) -> dict:
    aggregated = {
        "method": method,
        "coverage": sum(int(result.get("coverage", 0)) for result in results),
        "total": sum(int(result.get("total", 0)) for result in results),
    }

    grouped_metrics: dict[str, dict[str, list[tuple[int, dict | str]]]] = {}
    for result in results:
        coverage = int(result.get("coverage", 0))
        for group_name, metric_name, metric_value in _iter_metric_entries(result):
            grouped_metrics.setdefault(group_name, {}).setdefault(metric_name, []).append(
                (coverage, metric_value)
            )

    for group_name in sorted(grouped_metrics):
        aggregated[group_name] = {}
        for metric_name in sorted(grouped_metrics[group_name]):
            metric_values = grouped_metrics[group_name][metric_name]
            if any(value == "n/a" for _, value in metric_values):
                aggregated[group_name][metric_name] = "n/a"
                continue

            numeric_values = [
                (weight, value)
                for weight, value in metric_values
                if isinstance(value, dict) and "mean" in value
            ]
            if numeric_values:
                aggregated[group_name][metric_name] = _combine_stats(numeric_values)
            else:
                aggregated[group_name][metric_name] = "n/a"

    return aggregated


def _normalize_group_means(results: list[dict]) -> list[dict]:
    metric_values: dict[str, list[float]] = {}
    for result in results:
        for _, metric_name, metric_value in _iter_metric_entries(result):
            if isinstance(metric_value, dict) and "mean" in metric_value:
                metric_values.setdefault(metric_name, []).append(float(metric_value["mean"]))

    metric_range: dict[str, tuple[float, float]] = {}
    for metric_name, values in metric_values.items():
        metric_range[metric_name] = (min(values), max(values)) if values else (0.0, 1.0)

    def normalize(metric_name: str, value: float) -> float:
        lo, hi = metric_range.get(metric_name, (0.0, 1.0))
        if hi - lo < 1e-9:
            return 0.5
        if metric_name == "lpips":
            return 1.0 - (value - lo) / (hi - lo)
        return (value - lo) / (hi - lo)

    for result in results:
        for group_name, group_data in result.items():
            if group_name in SPECIAL_KEYS or not isinstance(group_data, dict):
                continue
            metric_names = [name for name in group_data if name != "group_mean"]
            if any(group_data[name] == "n/a" for name in metric_names):
                group_data["group_mean"] = "n/a"
                continue

            scores = [
                normalize(metric_name, float(group_data[metric_name]["mean"]))
                for metric_name in metric_names
                if isinstance(group_data[metric_name], dict) and "mean" in group_data[metric_name]
            ]
            group_data["group_mean"] = round(sum(scores) / len(scores), 4) if scores else "n/a"
    return results


def load_results(input_dirs: list[Path]) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {}
    for input_dir in input_dirs:
        for path in sorted(input_dir.glob("*.json")):
            if path.name == "comparison.json":
                continue
            payload = json.loads(path.read_text())
            grouped.setdefault(payload["method"], []).append(payload)
    return grouped


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    method_results = load_results(args.input_dirs)
    aggregated = [
        aggregate_method_results(method, results)
        for method, results in sorted(method_results.items())
    ]
    aggregated = _normalize_group_means(aggregated)

    for result in aggregated:
        out_path = args.output_dir / f"{result['method']}.json"
        out_path.write_text(json.dumps(result, indent=2) + "\n")

    comparison_path = args.output_dir / "comparison.json"
    comparison_path.write_text(json.dumps(aggregated, indent=2) + "\n")

    print(f"Aggregated {len(aggregated)} method(s) into {args.output_dir}")
    for result in aggregated:
        print(f"  {result['method']}: coverage={result['coverage']} total={result['total']}")


if __name__ == "__main__":
    main()
