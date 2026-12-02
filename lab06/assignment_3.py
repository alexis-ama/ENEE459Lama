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
    select_calibration
)

def sweep_precisions (model: Mapping[str, Any], 
                      configs: Sequence[Mapping[str, Any]], ) -> tuple[dict, ...]:
    
    tensors_list = list(model["tensors"])

    if "activations" not in model:
        raise(TensorError)
    elif model["activations"] == None:
        raise(TensorError)

    activations_tuple = tuple(model["activations"])

    flattened_activations_tuple = select_calibration(model["activations"])

    report_rows = []
    seen_config_labels = set()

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

            selected = select_calibration(model["activations"], c["calibration"])






    
