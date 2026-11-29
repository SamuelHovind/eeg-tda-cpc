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

# Nearest scalp neighbours in the 10-20 layout, used by the optional Laplacian reference.
NEIGHBOURS_1020: dict[str, tuple[str, ...]] = {
    "Fp1": ("Fp2", "F7", "F3"), "Fp2": ("Fp1", "F4", "F8"),
    "F7": ("Fp1", "F3", "T7"), "F3": ("Fp1", "F7", "Fz", "C3"), "Fz": ("F3", "F4", "Cz"),
    "F4": ("Fp2", "Fz", "F8", "C4"), "F8": ("Fp2", "F4", "T8"),
    "T7": ("F7", "C3", "P7"), "C3": ("F3", "T7", "Cz", "P3"), "Cz": ("Fz", "C3", "C4", "Pz"),
    "C4": ("F4", "Cz", "T8", "P4"), "T8": ("F8", "C4", "P8"),
    "P7": ("T7", "P3", "O1"), "P3": ("C3", "P7", "Pz", "O1"), "Pz": ("Cz", "P3", "P4"),
    "P4": ("C4", "Pz", "P8", "O2"), "P8": ("T8", "P4", "O2"),
    "O1": ("P7", "P3", "O2"), "O2": ("P8", "P4", "O1"),
}  # fmt: skip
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
    "n_analysed_recordings",  # recordings with `analysed` True (analysis days, 19 channels, not a copy)
    "analysed_h",  # EDF hours of those recordings
    "eligible",  # at least one analysed recording; ineligible patients get subset "ineligible"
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
    "recording_id",  # = recording_key; duplicated keys get a suffix (see cohort.metadata.unique_recording_ids)
    "patient_id",
    "edf_path",
    "json_path",
    "edf_sequence",  # as given; NOT unique within a patient in the real data
    "file_order",  # 0-based rank within the patient by (days_from_arrest, edf_sequence, recording_id)
    "order_ambiguous",  # True if another file of the patient ties on (days_from_arrest, edf_sequence)
    "days_from_arrest",
    "edf_duration_s",  # from metadata.csv if it has the column, else = json_duration_s
    "recording_duration_s",
    "json_duration_s",  # max(sample_count / sampling_rate_hz) over channels, from the JSON sidecar
    "n_channels",
    "layout_id",  # short hash of the ordered (label, sampling rate) list: a hardware/montage proxy
    "eeg_complete",  # all 19 scalp channels present after alias mapping
    "eeg_fs_hz",  # common EEG sampling rate, NaN if EEG channels differ
    "eeg_unit",  # physical dimension of the EEG channels (e.g. uV)
    "eeg_unit_scale_to_uv",  # multiplier to microvolts, NaN if the unit is unknown or mixed
    "layout_issue",  # "" or a short code, e.g. duplicate_channel_mapping
    "header_start_s",  # EDF header start time of day (s since midnight); NaN if unreadable
    "in_analysis_days",  # days_from_arrest in cohort.analysis_days (days 1-2)
    "duplicate_of",  # "" or the recording_id this one copies (same patient, day, layout, length, start)
    "possible_duplicate",  # same patient, day, layout and length as another file, start time unknown (kept)
    "gap_from_previous_s",  # start minus end of the previous analysed file of the same day; NaN otherwise
    "analysed",  # in_analysis_days and eeg_complete and not a duplicate: the only rows Stages 1-3 use
)

# --- Window table (one row per window; written by Stage 2, extended by Stage 3) ----------------
WINDOW_COLUMNS: tuple[str, ...] = (  # pipeline v2; band-specific columns: window_columns()
    "patient_id",
    "window_id",  # running number over the patient's windows in (scale, file_order, start_s) order
    "recording_id",  # file boundaries stay visible: windows never span two files
    "file_order",
    "scale",  # "primary" (window_length_s) or "variability" (variability_window_s)
    "window_idx",  # position inside the recording at this scale, 0-based
    "start_sample",  # exact first sample at the harmonized rate (start_s * sfreq)
    "n_samples",
    "start_s",  # seconds from the start of the recording
    "stop_s",
    "days_from_arrest",
    "clock_hour",  # hour of day (0-24) from the EDF header start time; NaN if unavailable
    "t_since_rosc_h",  # NaN: only the calendar day since arrest is known (docs/dataset.md)
    "clock_bin",  # <NA> for the same reason
    "artifact_flags",  # ";"-joined schemas.ARTIFACT_FLAGS raised by any sub-epoch, "" if none
    "is_valid",  # usable in the primary band (decision `band`)
    "background_class",  # one of BACKGROUND_CLASSES (absolute uV rules, whole window)
    "suppression_fraction",  # share of the window in suppression (<threshold, >= min duration)
    "n_bursts",
    # the three columns above follow decision `background_channel_rule`; every rule is also kept so
    # the pilot can choose without rerunning Stage 2 (windows/background.py CHANNEL_RULES)
    "background_channel_rule",
    "background_class_all",
    "background_class_75pct",
    "background_class_median",
    "suppression_fraction_all",
    "suppression_fraction_75pct",
    "suppression_fraction_median",
    "amplitude_rms_uv",  # median over channels of the window RMS (re-referenced, filtered)
    "sedation_status",  # "unknown": not in metadata.csv
)

BAND_WINDOW_COLUMNS: tuple[str, ...] = (  # one set per band in connectivity.bands_hz
    "n_subepochs_{band}",  # sub-epochs that fit in the window (n_max)
    "k_{band}",  # clean sub-epochs required, and used by Stage 3
    "n_clean_{band}",
    "clean_mask_{band}",  # "1"/"0" per sub-epoch in order
    "usable_{band}",  # n_clean >= k
)


def window_columns(bands: list[str] | tuple[str, ...]) -> tuple[str, ...]:
    """WINDOW_COLUMNS followed by the band-specific columns, bands in the given order."""
    return WINDOW_COLUMNS + tuple(c.format(band=b) for b in bands for c in BAND_WINDOW_COLUMNS)


# Appended at Stage 3 (suppression_fraction is already a Stage 2 column); per band:
WINDOW_BENCHMARK_COLUMNS: tuple[str, ...] = (
    "amplitude_uv",  # median over channels of the SD over the used sub-epochs (primary band)
    "frac_edges_above_null",  # share of edges above the pooled surrogate 95th percentile (primary band)
    "null_gap_ok",  # every channel pair >= 2 sub-epochs apart in every surrogate
    "spectral_entropy",  # normalized Shannon entropy of the 1-45 Hz spectrum (primary band sub-epochs)
    "power_rel_beta",  # 13-30 Hz power relative to 1-45 Hz (primary band sub-epochs): sedation proxy
)
BAND_BENCHMARK_COLUMNS: tuple[str, ...] = (
    "n_used_{band}",  # sub-epochs that entered the estimate (decision subepoch_count_rule)
    "mean_dwpli_{band}",
    "band_power_abs_{band}",  # uV^2, mean over channels
    "band_power_rel_{band}",  # relative to 1-45 Hz
)


def window_benchmark_columns(bands: list[str] | tuple[str, ...]) -> tuple[str, ...]:
    return WINDOW_BENCHMARK_COLUMNS + tuple(
        c.format(band=b) for b in bands for c in BAND_BENCHMARK_COLUMNS
    )
