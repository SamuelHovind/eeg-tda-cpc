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
| **Seizures and periodic discharges are not labelled** | It cannot be checked whether they explain a finding |
| **CPC at discharge, not later** | Later recovery is not seen |
| **Repeating discharges are not measured by any ordinary measure** | They can raise or lower the signal score, or leave it as it is. A signal finding may come from them, and "not shown" says nothing about them |
| **Loose electrodes, electrode pops and heartbeat signals** | Below 500 microvolts they are kept, and the average reference spreads them. Patients with one very strong electrode are counted in `data_use.txt`. In the signal part a pop lowers the score, so artifacts can hide loops as well as imitate them |
| **Overlapping files** | Exact copies are removed, but a shortened copy is not recognised. Its minutes could end up in both halves and make measures look more repeatable. Such files and patients are counted in `data_use.txt` |
| **A flat reference or dead electrode** | Makes minutes unusable and can cost the patient. If the recording reference is a scalp electrode stored as zeros, all its files are lost. The program cannot tell this from a dead electrode, so it counts such files and says so in the log, with `--status` and in `data_use.txt` |
| **Very weak, slow EEG** | Can count as suppressed although it never stops, because it also stays under 10 microvolts for half a second. In made-up EEG this happened up to about 17 microvolts peak to peak within a second (now and then up to 21), mostly when nearly all activity was very slow. A patient passes the 50 % limit, and leaves the main analysis, below about 12-13.5 microvolts. By the ACNS 2021 terms this is low voltage, not suppression |
| **Flat EEG with fast noise** | The opposite error: 1.5 microvolts (SD) of noise above 20 Hz made flat EEG count as not suppressed in made-up EEG |
| **Suppressed patients are left out** | This also removes survivors: in a study of 1000 patients, 17-24 % of those with suppression survived to discharge (Dey 2026, 10.1212/wn9.0000000000000099, abstract) |
| **Lag that changes direction** | All minutes are pooled, so coupling is lost if the lag turns: in made-up EEG a strong ring lost about 40 % of its score with 2 of 8 minutes turned, and all of it with 4 |
| **First usable minutes** | Usually the start of the recording is used. Sedation and stimulation at that time are unknown |
| **Strong, slow bursts** | Suppression is measured after the 0.5 Hz filter, and the filter lets very strong slow bursts spread into the flat stretches beside them. In made-up EEG the share was right for bursts up to about 30 microvolts SD, up to 15 percentage points too low at 60, and far too low at 100 (0.07-0.73 instead of 0.54-0.88). Some patients with strong bursts can therefore count as less suppressed than they are |
| **Coupling without a time lag** | Not seen. In made-up EEG a ring with no lag was missed completely and one with 8 ms lag was seen partly. A signal in phase over the whole head is removed by the average reference |
| **Muscle activity on quiet EEG** | The muscle rule compares with the strength of the EEG, so weak EEG loses minutes first. Patients with muscle twitches (myoclonus) on suppressed EEG can be lost |
| **19 scalp electrodes** | The network describes scalp signals, not brain circuits |
| **Mostly one short recording per patient** | Nothing can be said about change over hours or days |
| **Who was recorded, and for how long** | Probably depends on the patient's condition. Losses are therefore shown per CPC group |

An association with CPC is not evidence that a measure can be used for prognosis.

## Test data
The program was developed on made-up EEG with random CPC values. It only tests that the program runs. It is not coma EEG, and no result on it means anything. It is not taken to the secure side.
