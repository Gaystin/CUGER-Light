import os
import json
from typing import Dict, List, Iterable, Union
import numpy as np


def calculate_average(
    input_path: str,
    metrics: Iterable[str] = ("UDI", "cDA", "DA", "Daylight Factor"),
    precision: int = 6,
    strict: bool = False
) -> Dict[str, float]:
    """
    Calculate the average value of specified daylight metrics from a JSON file.

    The function assumes each metric is stored as a 2D numerical array
    (e.g., List[List[float]]), typically representing spatial grids.

    Parameters
    ----------
    input_path : str
        Path to the input JSON file.
    metrics : Iterable[str], optional
        Metric names to be averaged.
    precision : int, optional
        Number of decimal places for rounding.
    strict : bool, optional
        If True, raise an exception when a metric is missing or malformed.
        If False, skip invalid metrics with a warning.

    Returns
    -------
    Dict[str, float]
        Dictionary mapping metric names to their averaged values.
    """
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    results: Dict[str, float] = {}

    for metric in metrics:
        if metric not in data:
            msg = f"Metric '{metric}' not found in {input_path}."
            if strict:
                raise KeyError(msg)
            else:
                print(f"[Warning] {msg}")
                continue

        values = data[metric]
        flattened = np.array([v for row in values for v in row], dtype=float)

        if flattened.size == 0:
            msg = f"Metric '{metric}' is empty."
            if strict:
                raise ValueError(msg)
            else:
                print(f"[Warning] {msg}")
                continue

        results[metric] = round(float(flattened.mean()), precision)

    return results


def label_to_datajson(results, output_dir):
    output_path = os.path.join(output_dir, "label.json" )
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=4)
