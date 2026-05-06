"""Tests for input-device discovery helpers."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from macscribe.core import audio_devices


class _FakeSounddevice:
    """Stub that mimics the slice of the sounddevice API we touch."""

    def __init__(self, devices: list[dict], default_input_index: int | None = None) -> None:
        self._devices = devices
        if default_input_index is None:
            self.default = SimpleNamespace(device=(-1, -1))
        else:
            self.default = SimpleNamespace(device=(default_input_index, -1))

    def query_devices(self, index=None):  # noqa: D401 (stub)
        if index is None:
            return self._devices
        return self._devices[index]


@pytest.fixture
def fake_sd_factory(monkeypatch):
    """Inject a configurable fake sounddevice into sys.modules."""

    def _factory(devices, default_input_index=None):
        fake = _FakeSounddevice(devices, default_input_index)
        monkeypatch.setitem(sys.modules, "sounddevice", fake)
        return fake

    return _factory


def test_list_input_devices_filters_input_capable(fake_sd_factory) -> None:
    fake_sd_factory(
        [
            {"name": "MacBook Air Microphone", "max_input_channels": 1},
            {"name": "External Speakers", "max_input_channels": 0},
            {"name": "iPhone Microphone", "max_input_channels": 1},
        ]
    )
    assert audio_devices.list_input_devices() == [
        "MacBook Air Microphone",
        "iPhone Microphone",
    ]


def test_list_input_devices_returns_empty_on_failure(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "sounddevice", object())
    assert audio_devices.list_input_devices() == []


def test_pick_default_input_device_prefers_macbook(fake_sd_factory) -> None:
    fake_sd_factory(
        [
            {"name": "iPhone Microphone", "max_input_channels": 1},
            {"name": "MacBook Air Microphone", "max_input_channels": 1},
        ]
    )
    assert audio_devices.pick_default_input_device() == "MacBook Air Microphone"


def test_pick_default_input_device_falls_back_when_no_macbook(fake_sd_factory) -> None:
    fake_sd_factory([{"name": "iPhone Microphone", "max_input_channels": 1}])
    assert audio_devices.pick_default_input_device() is None


def test_get_system_default_input_name_returns_indexed_name(fake_sd_factory) -> None:
    fake_sd_factory(
        [
            {"name": "iPhone Microphone", "max_input_channels": 1},
            {"name": "MacBook Air Microphone", "max_input_channels": 1},
        ],
        default_input_index=1,
    )
    assert audio_devices.get_system_default_input_name() == "MacBook Air Microphone"


def test_get_system_default_input_name_none_when_default_unset(fake_sd_factory) -> None:
    fake_sd_factory(
        [{"name": "MacBook Air Microphone", "max_input_channels": 1}],
        default_input_index=None,
    )
    assert audio_devices.get_system_default_input_name() is None


def test_get_system_default_input_name_skips_output_only_default(fake_sd_factory) -> None:
    fake_sd_factory(
        [
            {"name": "External Speakers", "max_input_channels": 0},
            {"name": "MacBook Air Microphone", "max_input_channels": 1},
        ],
        default_input_index=0,
    )
    assert audio_devices.get_system_default_input_name() is None
