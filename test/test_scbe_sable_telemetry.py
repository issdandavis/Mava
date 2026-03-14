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
import tempfile
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pytest

from mava.systems.sable.scbe_telemetry import (
    build_hidden_state_summary,
    compute_decay_kappas,
    reset_scbe_telemetry_state,
    scbe_hidden_state_callback,
)


class DummyHiddenStates(NamedTuple):
    encoder: np.ndarray
    decoder_self_retn: np.ndarray
    decoder_cross_retn: np.ndarray


def _make_hstates(scale: float) -> DummyHiddenStates:
    shape = (2, 2, 1, 2, 2)
    encoder = np.full(shape, scale, dtype=np.float32)
    decoder_self = np.full(shape, scale * 2, dtype=np.float32)
    decoder_cross = np.full(shape, scale * 3, dtype=np.float32)
    return DummyHiddenStates(
        encoder=encoder,
        decoder_self_retn=decoder_self,
        decoder_cross_retn=decoder_cross,
    )


def test_compute_decay_kappas_has_expected_shape_and_bounds() -> None:
    decay_kappas = compute_decay_kappas(n_head=4, decay_scaling_factor=0.5)

    assert decay_kappas.shape == (1, 4, 1, 1, 1)
    assert np.all(decay_kappas >= 0.0)
    assert np.all(decay_kappas <= 1.0)


def test_compute_decay_kappas_rejects_invalid_input() -> None:
    with pytest.raises(ValueError, match="n_head must be positive"):
        compute_decay_kappas(n_head=0, decay_scaling_factor=0.5)

    with pytest.raises(ValueError, match="decay_scaling_factor must be between 0 and 1"):
        compute_decay_kappas(n_head=4, decay_scaling_factor=1.5)


def test_build_hidden_state_summary_emits_expected_fields() -> None:
    previous_hstates = _make_hstates(1.0)
    decayed_hstates = _make_hstates(0.5)
    updated_hstates = _make_hstates(0.75)
    persisted_hstates = _make_hstates(0.0)

    summary = build_hidden_state_summary(
        previous_hstates=previous_hstates,
        decayed_hstates=decayed_hstates,
        updated_hstates=updated_hstates,
        persisted_hstates=persisted_hstates,
        done=np.array([True, False]),
        step_count=np.array([[3, 3], [4, 4]], dtype=np.int32),
    )

    assert summary["event"] == "scbe_sable_hidden_state_transition"
    assert summary["done_any"] is True
    assert summary["done_count"] == 1
    assert summary["step_count_min"] == 3
    assert summary["step_count_max"] == 4
    assert summary["previous_encoder_l2"] > 0.0
    assert summary["decayed_decoder_self_l2"] > 0.0
    assert summary["updated_decoder_cross_l2"] > 0.0
    assert summary["persisted_encoder_l2"] == 0.0
    assert summary["delta_encoder_l2"] > 0.0
    assert summary["reset_decoder_cross_l2"] > 0.0


def test_scbe_hidden_state_callback_writes_jsonl_with_record_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as temp_dir:
        output_path = Path(temp_dir) / "telemetry" / "sable.jsonl"
        monkeypatch.setenv("SCBE_SABLE_TELEMETRY_PATH", str(output_path))
        monkeypatch.setenv("SCBE_SABLE_TELEMETRY_MAX_RECORDS", "2")
        reset_scbe_telemetry_state()

        previous_hstates = _make_hstates(1.0)
        decayed_hstates = _make_hstates(0.5)
        updated_hstates = _make_hstates(0.75)
        persisted_hstates = _make_hstates(0.0)

        for _ in range(3):
            scbe_hidden_state_callback(
                previous_hstates=previous_hstates,
                decayed_hstates=decayed_hstates,
                updated_hstates=updated_hstates,
                persisted_hstates=persisted_hstates,
                done=np.array([False, False]),
                step_count=np.array([[1, 1], [2, 2]], dtype=np.int32),
            )

        lines = output_path.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 2

        payload = json.loads(lines[0])
        assert payload["batch_size"] == 2
        assert payload["done_any"] is False
