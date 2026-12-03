from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from typing import Any, Mapping, Sequence
from pathlib import Path
import json

from tensors import (
    SCALE_BYTES,
    ZERO_BYTES,
    Sample,
    Tensor,
    TensorError,
    load_model,
    dtype_bytes,
    elements,
    total_parameters,
    materialise_samples,
)

from quantize_helper import (
    _channel_slice,
    _qmin_qmax,
    _range_of,
    _round_half_up,
    _scale_zero,
    CALIBRATIONS,
    CLIP_METHODS,
    DEFAULT_BITS,
    DEFAULT_PERCENTILE,
    GRANULARITIES,
    MSE_CANDIDATES,
    PRECISIONS,
)

from quantize import(
    select_calibration,
    precision_row
)

def sweep_precisions (model: Mapping[str, Any], 
                      configs: Sequence[Mapping[str, Any]], ) -> tuple[dict, ...]:

    ##  Step 1
    original_tensors = list(model["tensors"])

    if not model["activations"]:
        raise(TensorError("activations is missing or empty so no INT8 build can be calibrated without activation data"))

    activations_tuple = tuple(model["activations"])

    flattened_activations_values_tuple = select_calibration(activations_tuple)

    ## Step 2
    report_rows = []
    seen_config_labels = set()

    ## Step 4.1
    if not configs:
        raise(TensorError("configs is empty"))

    ## Step 3
    for c in configs:
        if "label" in c:
            label = c["label"]
        elif "precision" in c:
            label = c["precision"]
        else:
            label = ""

        if label in seen_config_labels:
            raise(TensorError(f"duplicate {label} config labels"))
        else:
            seen_config_labels.add(label)

            if "calibration" not in c:
                selected_calib_values = select_calibration(activations_tuple, "all")
            else:
                selected_calib_values = select_calibration(activations_tuple, c["calibration"])

            row = precision_row(model["name"], c, original_tensors, selected_calib_values, flattened_activations_values_tuple)
            report_rows.append(row)

    ## Step 4.2
    return tuple(report_rows)

## Testing
if __name__ == "__main__":
    json_path = Path("model.json")

    model_spec = load_model(json_path)
    
    raw_samples = materialise_samples(layer="conv3", width=40, count=32, seed=model_spec["seed"] + 100)
    
    model_spec["activations"] = raw_samples

    configs = [
        {"label": "FP32 Baseline", "precision": "fp32"},
        {"label": "FP16", "precision": "fp16"},
        {
            "label": "INT8 Per-Tensor (All)",
            "precision": "int8",
            "granularity": "per_tensor",
            "symmetric": False,
            "clip": "minmax",
            "calibration": "all",
        },
        {
            "label": "INT8 Per-Channel (All)",
            "precision": "int8",
            "granularity": "per_channel",
            "symmetric": True,
            "clip": "minmax",
            "calibration": "all",
        },
        {
            "label": "INT8 Per-Channel (Class 0 Only)",
            "precision": "int8",
            "granularity": "per_channel",
            "symmetric": True,
            "clip": "minmax",
            "calibration": "one_class",
        },
    ]
    
    output = sweep_precisions(model_spec, configs)

    output_file = Path("assignment_3_outputs.json")
    with open(output_file, "w") as f:
        json.dump(output, f, indent=4)

    print(f"sweep_precisions output saved to {output_file.resolve()}")


    







    
