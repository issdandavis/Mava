# Copyright 2022 InstaDeep Ltd. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import os
import time
from pathlib import Path
from threading import Lock
from typing import Any, Dict, Protocol

import numpy as np
from numpy.typing import NDArray

_SCBE_TELEMETRY_LOCK = Lock()
_SCBE_TELEMETRY_WRITE_COUNT = 0


class TelemetryHiddenStates(Protocol):
    """Structural type for Sable hidden states used by SCBE telemetry."""

    encoder: Any
    decoder_self_retn: Any
    decoder_cross_retn: Any


def scbe_telemetry_path() -> str:
    """Return the configured SCBE telemetry path, or an empty string when disabled."""
    return os.environ.get("SCBE_SABLE_TELEMETRY_PATH", "").strip()


def scbe_telemetry_enabled() -> bool:
    """Return True when SCBE telemetry export is enabled."""
    return bool(scbe_telemetry_path())


def scbe_telemetry_max_records() -> int:
    """Return the maximum number of records to write before dropping additional telemetry."""
    raw_value = os.environ.get("SCBE_SABLE_TELEMETRY_MAX_RECORDS", "1000").strip()
    try:
        parsed = int(raw_value)
    except ValueError:
        return 1000
    return max(parsed, 0)


def reset_scbe_telemetry_state() -> None:
    """Reset the global writer state. This is intended for tests."""
    global _SCBE_TELEMETRY_WRITE_COUNT
    with _SCBE_TELEMETRY_LOCK:
        _SCBE_TELEMETRY_WRITE_COUNT = 0


def compute_decay_kappas(n_head: int, decay_scaling_factor: float) -> NDArray[np.float32]:
    """Replicate Sable's hidden-state decay vector for external telemetry calculations."""
    if n_head <= 0:
        raise ValueError("n_head must be positive")
    if decay_scaling_factor < 0 or decay_scaling_factor > 1:
        raise ValueError("decay_scaling_factor must be between 0 and 1")

    decay_kappas = 1 - np.exp(np.linspace(np.log(1 / 32), np.log(1 / 512), n_head))
    decay_kappas = decay_kappas * decay_scaling_factor
    return decay_kappas.reshape(1, n_head, 1, 1, 1).astype(np.float32)


def _summarise_tensor(prefix: str, tensor: Any) -> Dict[str, float]:
    array = np.asarray(tensor, dtype=np.float64)
    if array.size == 0:
        return {
            f"{prefix}_l2": 0.0,
            f"{prefix}_mean_abs": 0.0,
            f"{prefix}_max_abs": 0.0,
            f"{prefix}_non_finite_count": 0.0,
        }

    abs_array = np.abs(array)
    non_finite_count = float(array.size - np.isfinite(array).sum())
    return {
        f"{prefix}_l2": float(np.linalg.norm(array)),
        f"{prefix}_mean_abs": float(abs_array.mean()),
        f"{prefix}_max_abs": float(abs_array.max()),
        f"{prefix}_non_finite_count": non_finite_count,
    }


def _summarise_hstates(prefix: str, hstates: TelemetryHiddenStates) -> Dict[str, float]:
    summary: Dict[str, float] = {}
    families = {
        "encoder": hstates.encoder,
        "decoder_self": hstates.decoder_self_retn,
        "decoder_cross": hstates.decoder_cross_retn,
    }
    for family_name, tensor in families.items():
        summary.update(_summarise_tensor(f"{prefix}_{family_name}", tensor))
    return summary


def build_hidden_state_summary(
    previous_hstates: TelemetryHiddenStates,
    decayed_hstates: TelemetryHiddenStates,
    updated_hstates: TelemetryHiddenStates,
    persisted_hstates: TelemetryHiddenStates,
    done: Any,
    step_count: Any,
) -> Dict[str, Any]:
    """Build a JSON-serialisable summary of a single Sable hidden-state transition."""
    done_array = np.asarray(done, dtype=bool)
    step_array = np.asarray(step_count)

    summary: Dict[str, Any] = {
        "event": "scbe_sable_hidden_state_transition",
        "timestamp_unix_s": time.time(),
        "batch_size": int(done_array.shape[0]) if done_array.ndim > 0 else 1,
        "done_any": bool(done_array.any()),
        "done_count": int(done_array.sum()),
        "step_count_min": int(step_array.min()),
        "step_count_max": int(step_array.max()),
        "step_count_mean": float(step_array.mean()),
    }
    summary.update(_summarise_hstates("previous", previous_hstates))
    summary.update(_summarise_hstates("decayed", decayed_hstates))
    summary.update(_summarise_hstates("updated", updated_hstates))
    summary.update(_summarise_hstates("persisted", persisted_hstates))
    summary.update(
        {
            "delta_encoder_l2": float(
                np.linalg.norm(
                    np.asarray(updated_hstates.encoder) - np.asarray(decayed_hstates.encoder)
                )
            ),
            "delta_decoder_self_l2": float(
                np.linalg.norm(
                    np.asarray(updated_hstates.decoder_self_retn)
                    - np.asarray(decayed_hstates.decoder_self_retn)
                )
            ),
            "delta_decoder_cross_l2": float(
                np.linalg.norm(
                    np.asarray(updated_hstates.decoder_cross_retn)
                    - np.asarray(decayed_hstates.decoder_cross_retn)
                )
            ),
            "reset_encoder_l2": float(
                np.linalg.norm(
                    np.asarray(persisted_hstates.encoder) - np.asarray(updated_hstates.encoder)
                )
            ),
            "reset_decoder_self_l2": float(
                np.linalg.norm(
                    np.asarray(persisted_hstates.decoder_self_retn)
                    - np.asarray(updated_hstates.decoder_self_retn)
                )
            ),
            "reset_decoder_cross_l2": float(
                np.linalg.norm(
                    np.asarray(persisted_hstates.decoder_cross_retn)
                    - np.asarray(updated_hstates.decoder_cross_retn)
                )
            ),
        }
    )
    return summary


def _append_summary(summary: Dict[str, Any]) -> None:
    global _SCBE_TELEMETRY_WRITE_COUNT

    output_path = scbe_telemetry_path()
    if not output_path:
        return

    with _SCBE_TELEMETRY_LOCK:
        max_records = scbe_telemetry_max_records()
        if max_records and _SCBE_TELEMETRY_WRITE_COUNT >= max_records:
            return

        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(summary, sort_keys=True) + "\n")

        _SCBE_TELEMETRY_WRITE_COUNT += 1


def scbe_hidden_state_callback(
    previous_hstates: TelemetryHiddenStates,
    decayed_hstates: TelemetryHiddenStates,
    updated_hstates: TelemetryHiddenStates,
    persisted_hstates: TelemetryHiddenStates,
    done: Any,
    step_count: Any,
) -> None:
    """Host callback used from JAX to export hidden-state summaries to JSONL."""
    if not scbe_telemetry_enabled():
        return

    summary = build_hidden_state_summary(
        previous_hstates=previous_hstates,
        decayed_hstates=decayed_hstates,
        updated_hstates=updated_hstates,
        persisted_hstates=persisted_hstates,
        done=done,
        step_count=step_count,
    )
    _append_summary(summary)
