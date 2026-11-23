"""Shared constants and table schemas.

Outcome-blindness is enforced structurally: anything known only *because of* the outcome lives in
the outcome-linked table (OUTCOME_COLUMNS), never in the patient/covariate table.
"""

from __future__ import annotations

# 19-channel 10-20 set (modern T7/T8/P7/P8 naming). Map site-specific names in preprocessing.channels.
CHANNELS_1020: tuple[str, ...] = (
    "Fp1", "Fp2",
    "F7", "F3", "Fz", "F4", "F8",
    "T7", "C3", "Cz", "C4", "T8",
    "P7", "P3", "Pz", "P4", "P8",
    "O1", "O2",
)  # fmt: skip
N_CHANNELS: int = len(CHANNELS_1020)  # 19
N_EDGES: int = N_CHANNELS * (N_CHANNELS - 1) // 2  # 171

BACKGROUND_CLASSES: tuple[str, ...] = (
    "continuous",
    "discontinuous",
    "burst_suppression",
    "suppressed",
)

ARTIFACT_FLAGS: tuple[str, ...] = (
    "flatline",
    "extreme_amplitude",
    "high_frequency",  # EMG
    "line_noise",
    "electrode_pop",
    "ecg",
    "bad_channel",  # window is dropped, never interpolated (interpolation fakes connectivity)
)

CPC_CATEGORIES: tuple[int, ...] = (1, 2, 3, 4, 5)

# --- Patient / covariate table (outcome-blind) -------------------------------------------------
# What the current dataset (metadata.csv) provides:
PATIENT_COLUMNS: tuple[str, ...] = (
    "patient_id",  # = patient_key
    "sex",
    "n_recordings",  # number of EDF files
    "first_day_from_arrest",
    "last_day_from_arrest",
    "total_edf_h",
    "total_recording_h",
)
# Planned covariates that metadata.csv does NOT contain (add columns here if they exist elsewhere):
OPTIONAL_PATIENT_COLUMNS: tuple[str, ...] = (
    "site",
    "age",
    "shockable_rhythm",
    "ttm",  # targeted temperature management
    "sedation_timeline",
)

# --- Outcome-linked table (only readable outside outcome-blind stages) -------------------------
OUTCOME_COLUMNS: tuple[str, ...] = (
    "patient_id",
    "cpc",  # 1-5, CPC AT DISCHARGE (not 3-6 months)
)
# Not in metadata.csv, but needed for planned sensitivities: cause_of_death, wlst_time_h, eeg_end_reason.

# --- Recording index (one row per EDF; outcome-blind) ------------------------------------------
RECORDING_COLUMNS: tuple[str, ...] = (
    "recording_id",  # = recording_key
    "patient_id",
    "edf_path",
    "json_path",
    "edf_sequence",
    "days_from_arrest",
    "edf_duration_s",
    "recording_duration_s",
    "json_duration_s",  # max(sample_count / sampling_rate_hz) over channels, from the JSON sidecar
    "n_channels",
    "layout_id",  # short hash of the ordered (label, sampling rate) list: a hardware/montage proxy
    "eeg_complete",  # all 19 scalp channels present after alias mapping
    "eeg_fs_hz",  # common EEG sampling rate, NaN if EEG channels differ
    "eeg_unit",  # physical dimension of the EEG channels (e.g. uV)
    "eeg_unit_scale_to_uv",  # multiplier to microvolts, NaN if the unit is unknown or mixed
    "layout_issue",  # "" or a short code, e.g. duplicate_channel_mapping
)

# --- Window table (one row per window; written by Stage 2, extended by Stage 3) ----------------
WINDOW_COLUMNS: tuple[str, ...] = (
    "patient_id",
    "window_id",
    "start_s",
    "t_since_rosc_h",
    "clock_bin",
    "artifact_flags",
    "is_valid",
    "background_class",  # one of BACKGROUND_CLASSES (absolute uV rules)
    "sedation_status",  # if recorded
)

# Appended at Stage 3
WINDOW_BENCHMARK_COLUMNS: tuple[str, ...] = (
    "amplitude_uv",
    "suppression_fraction",
    "band_power_abs_delta",
    "band_power_abs_theta_alpha",
    "band_power_rel_delta",
    "band_power_rel_theta_alpha",
    "mean_dwpli",
)
