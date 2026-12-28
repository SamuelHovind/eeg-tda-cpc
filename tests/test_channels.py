import math

import pytest

from eegtda.preprocessing.channels import (
    map_channel_names,
    missing_channels,
    unit_scale_to_uv,
    unmapped,
)
from eegtda.schemas import CHANNELS_1020

from .conftest import EEG_OLD, EXTRAS

ALIASES = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}
NON_EEG = ["ekg", "emg1", "emg2", "emg3", "a1", "a2", "mk"]


def test_old_names_map_to_modern_and_extras_are_left_out():
    mapping = map_channel_names(EEG_OLD + EXTRAS, ALIASES)
    assert len(mapping) == 19
    assert mapping["T3"] == "T7" and mapping["T6"] == "P8" and mapping["Fp1"] == "Fp1"
    assert missing_channels(mapping) == []
    assert set(mapping.values()) == set(CHANNELS_1020)
    assert unmapped(EEG_OLD + EXTRAS, mapping, NON_EEG) == []


def test_case_and_whitespace_insensitive():
    mapping = map_channel_names([" fp1 ", "CZ", "t3"], ALIASES)
    assert mapping == {" fp1 ": "Fp1", "CZ": "Cz", "t3": "T7"}


def test_missing_and_unknown_labels_are_reported():
    labels = [c for c in EEG_OLD if c != "Pz"] + ["EKG", "WEIRD"]
    mapping = map_channel_names(labels, ALIASES)
    assert missing_channels(mapping) == ["Pz"]
    assert unmapped(labels, mapping, NON_EEG) == ["WEIRD"]


def test_duplicate_targets_raise():
    with pytest.raises(ValueError, match="both map to T7"):
        map_channel_names(["T3", "T7"], ALIASES)


def test_units():
    assert unit_scale_to_uv("uV") == 1.0
    assert unit_scale_to_uv("µV") == 1.0
    assert unit_scale_to_uv("mV") == 1000.0
    assert unit_scale_to_uv("V") == 1e6
    assert math.isnan(unit_scale_to_uv("furlongs"))


def test_a_label_that_occurs_twice_is_refused():
    with pytest.raises(ValueError):
        map_channel_names(["Fp1", "Fp1", "Fp2"], {})
