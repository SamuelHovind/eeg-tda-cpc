# 4. Data and limitations

Only counts and structure are given here. No patient data are in the project or the program folder.

## Files
- `manifest.csv`: one row per EEG file.
- `edfs/`: one EDF (signal) and one JSON (channel description) per row.

| Column | Meaning | Note |
|---|---|---|
| `edf_file`, `json_file` | file names | |
| `recording_key` | recording | 15 values repeat; repeats get a suffix |
| `patient_key` | patient | |
| `edf_sequence` | order of files | repeats within patients, so files are ordered by day first |
| `sex` | | the only background variable |
| `cpc_discharge` | CPC 1-5 at discharge | |
| `days_from_arrest` | whole days since the arrest | day 0 = the day of the arrest |
| `recording_duration_seconds` | duration | the duration used is taken from the JSON file |

## Numbers

| | |
|---|---|
| Files / patients | 2799 / 1258 |
| CPC 1-2 / 3 / 4-5 | 491 / 141 / 626 patients |
| Files with all 19 electrodes | 2612 (168 have only 8) |
| Patients with a 19-electrode recording on days 1-2 | 551 |
| Recorded minutes for these 551 | median 20; the middle 80 % have 15-38 |
| At least 10 / 30 / 60 minutes | 515 / 105 / 26 patients |
| Sampling rates | 256, 500, 512, 1000, 1024, 2000, 2048 Hz |
| Longest file | about 24 hours |

These are **recorded** minutes. Usable minutes, and so the number of patients analysed, are known only after Stage 2.

## How the program handles differences between files
- Files are ordered by day, then by `edf_sequence`; the start time in the EDF file decides when that is equal.
- A file listed for more than one patient is used for none of them.
- Old electrode names (T3, T4, T5, T6) are translated to T7, T8, P7, P8; "-Ref" endings are removed.
- ECG, EMG and ear electrodes are not used.
- All sampling rates are converted to 128 Hz.
- Copies of the same recording are removed.
- If several files share a name and the folder does not settle which is right, the file counts as not found. It is never guessed.
- A file in which one electrode name occurs twice is left out.
- Everything left out is counted in `data_use.txt`.

## Limitations to state in the thesis

| Not known or not possible | Consequence |
|---|---|
| **Sedation** | Changes the EEG, also at 4-13 Hz, and may differ between CPC groups |
| **Withdrawal of life support and cause of death** | EEG may have influenced the decision to withdraw care, so EEG can "predict" death partly through that decision. Some CPC 5 deaths may not be neurological |
| **Hour of the arrest** | Days 1-2 can be anything from just after the arrest to 72 hours |
| **Age, heart rhythm, temperature treatment** | Only sex can be adjusted for |
| **Hospital and recording reference** | Differences in equipment cannot be separated fully; electrode layout and sampling rate are a rough stand-in |
| **Seizures and periodic discharges are not labelled** | A signal finding may come from them |
| **CPC at discharge, not later** | Later recovery is not seen |
| **Repeating discharges are not measured by any ordinary measure** | They form loops too, so a signal finding may come from them |
| **Loose electrodes, electrode pops and heartbeat signals** | Below 500 microvolts they are kept, and the average reference spreads them. Patients with one very strong electrode are counted in `data_use.txt` |
| **19 scalp electrodes** | The network describes scalp signals, not brain circuits |
| **Mostly one short recording per patient** | Nothing can be said about change over hours or days |
| **Who was recorded, and for how long** | Probably depends on the patient's condition. Losses are therefore shown per CPC group |

An association with CPC is not evidence that a measure can be used for prognosis.

## Test data
The program was developed on made-up EEG with random CPC values. It only tests that the program runs. It is not coma EEG, and no result on it means anything. It is not taken to the secure side.
