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

    if "activations" not in model:
        raise(TensorError)
    elif model["activations"] == None:
        raise(TensorError)

    activations_tuple = tuple(model["activations"])

    flattened_activations_values_tuple = select_calibration(activations_tuple)

    ## Step 2
    report_rows = []
    seen_config_labels = set()

    ## Step 3
    for c in configs:
        if "label" in c:
            label = c["label"]
        elif "precision" in c:
            label = c["precision"]
        else:
            label = ""

        if label in seen_config_labels:
            raise(TensorError)
        else:
            seen_config_labels.add(label)

            selected_calib_values = select_calibration(model["activations"], c["calibration"])

            row = precision_row(model["name"], c, original_tensors, selected_calib_values, flattened_activations_values_tuple)
            report_rows.append(row)

    ## Step 4
    if not configs:
        raise(TensorError)
    else:
        return tuple(report_rows)


    







    
