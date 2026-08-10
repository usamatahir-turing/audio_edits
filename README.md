# Editing — conversation audio tools

Tools for scoring and editing multi-channel conversation WAVs under `Workspace/`.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

DNSMOS uses **CUDA** when available (`onnxruntime-gpu` + CUDA 12 / cuDNN wheels). It falls back to CPU if GPU init fails.

## Folder layout

```
Workspace/
  <conversation>/
    original/
      <channel>.wav
      <channel>.seglst.json              # speech annotations (do not edit)
    edited/
      <channel>_non_speech_muted.wav     # from mute_non_speech_regions.py
      <channel>_noise_removed.wav        # optional denoise / other edit
      <channel>_muffled_regions.seglst.json   # you create (muffled intervals)
      <channel>_muffled_free.wav         # from fix_muffled_regions.py
      <channel>_dropped_regions.seglst.json   # you create (turns to drop)
      <channel>_dropped.wav              # from drop_segments.py
      <channel>_kept.seglst.json         # from drop_segments.py (for DNSMOS)
      <channel>_shifted.seglst.json      # from shift_seglst.py
```

Common CLI flags across scripts:

| Flag | Meaning |
|------|---------|
| `--workspace` | Root of conversations (default: `./Workspace`) |
| `--conversation` | One conversation folder name |
| `--channel` | One channel, e.g. `SPK02` |
| `--wav` | Explicit input WAV path (mute / fix / drop / DNSMOS) |
| `--seglst` | Explicit seglst path (mute / shift / drop / DNSMOS) |

## Typical workflow

1. **Score original** with DNSMOS SIG  
2. **Mute non-speech** (optional) using `original` seglst  
3. **Mark muffled dips** / fix them (optional)  
4. **Drop irreparable turns** via `_dropped_regions.seglst.json`  
5. **Re-score edited** with DNSMOS (`--source edited`; uses `_kept.seglst.json` if present)

```bash
python dnsmos_calculation.py --conversation NV-JA-SS08-CONVO24

python mute_non_speech_regions.py --conversation NV-JA-SS08-CONVO24 --channel SPK02

# Create edited/SPK02_muffled_regions.seglst.json with start_time / end_time entries
python fix_muffled_regions.py --conversation NV-JA-SS08-CONVO24 --channel SPK02

# Create edited/SPK02_dropped_regions.seglst.json for bad turns to remove
python drop_segments.py --conversation NV-JA-SS08-CONVO24 --channel SPK02

python dnsmos_calculation.py --conversation NV-JA-SS08-CONVO24 --channel SPK02 --source edited
```

---

## `dnsmos_calculation.py`

Prints **DNSMOS SIG** (personalized polyfit, speech-timeline mask, CUDA when available).

- Seglst: `edited/<channel>_kept.seglst.json` if present, else
  `edited/<channel>_shifted.seglst.json`, else `original/<channel>.seglst.json`
  (override with `--seglst PATH`)
- Scoring window: speech intervals kept, non-speech zeroed (NSV-only rows dropped)
- `--source edited` prefers, per channel:  
  `_dropped` → `_muffled_free` → `_noise_removed` → `_non_speech_muted` → plain `.wav`

```bash
python dnsmos_calculation.py --conversation NV-JA-SS08-CONVO24
python dnsmos_calculation.py --conversation NV-JA-SS08-CONVO24 --channel SPK02
python dnsmos_calculation.py --conversation NV-JA-SS08-CONVO24 --source edited
python dnsmos_calculation.py --wav Workspace/NV-JA-SS08-CONVO24/edited/SPK02_muffled_free.wav
python dnsmos_calculation.py \
  --wav Workspace/NV-JA-SS08-CONVO24/edited/SPK02_muffled_free.wav \
  --seglst Workspace/NV-JA-SS08-CONVO24/edited/SPK02_shifted.seglst.json
```

Example output:

```
DNSMOS ONNX providers: ['CUDAExecutionProvider', 'CPUExecutionProvider']
NV-JA-SS08-CONVO24\original\SPK02.wav  SIG=2.767701
```

---

## `mute_non_speech_regions.py`

Zeros audio **outside** seglst intervals (optional edge fade; default `--fade-ms 0`).

- Input WAV (default): `original/<channel>.wav` (override with `--wav PATH`)
- Seglst (default): `original/<channel>.seglst.json` (override with `--seglst PATH`)
- Output: `edited/<channel>_non_speech_muted.wav`

```bash
python mute_non_speech_regions.py --conversation NV-JA-SS08-CONVO24
python mute_non_speech_regions.py --conversation NV-JA-SS08-CONVO24 --channel SPK02
python mute_non_speech_regions.py --conversation NV-JA-SS08-CONVO24 --channel SPK02 --fade-ms 10

# Mute a muffled-free WAV using a shifted seglst
python mute_non_speech_regions.py --conversation NV-AR-SS10-CONVO25 --channel SPK04 \
  --wav Workspace/NV-AR-SS10-CONVO25/edited/SPK04_muffled_free.wav \
  --seglst Workspace/NV-AR-SS10-CONVO25/edited/SPK04_shifted.seglst.json
```

---

## `fix_muffled_regions.py`

Fixes **sudden quiet / muffled dips** you annotate. For each region, measures level from nearby audio and applies a clamped boost only inside that span.

- Regions file (required): `edited/<channel>_muffled_regions.seglst.json`
- Input WAV (`--source auto` default):  
  `edited/<channel>_non_speech_muted.wav` → `edited/<channel>.wav` → `original/<channel>.wav`
  (override with `--wav PATH`)
- Output: `edited/<channel>_muffled_free.wav`

### Muffled regions seglst format

Same style as speech seglst — a JSON array of objects with `start_time` / `end_time` (seconds):

```json
[
  {
    "session_id": "NV-JA-SS13-CONVO38",
    "speaker": "SPK07",
    "start_time": "12.40",
    "end_time": "13.85",
    "words": "[muffled]"
  }
]
```

```bash
python fix_muffled_regions.py --conversation NV-JA-SS13-CONVO38 --channel SPK07
python fix_muffled_regions.py --conversation NV-JA-SS13-CONVO38 --channel SPK07 --source original
```

Useful knobs: `--context-s`, `--max-boost-db`, `--min-boost-db`, `--floor-dbfs`, `--edge-fade-ms`.

---

## `drop_segments.py`

Drops irreparable turns: mutes those spans in the WAV and writes a filtered seglst for DNSMOS.

- Regions file (required): `edited/<channel>_dropped_regions.seglst.json`
- Input WAV (`--source auto`): latest edited artifact → `original/` (override with `--wav PATH`)
- Outputs:
  - `edited/<channel>_dropped.wav` — audio with dropped spans silenced
  - `edited/<channel>_kept.seglst.json` — original seglst minus overlapping rows

Leave `original/<channel>.seglst.json` untouched. Base seglst for `_kept` is
`edited/<channel>_shifted.seglst.json` if present, else original (override with
`--seglst`). Any base seglst row that **overlaps** a dropped region is removed
from `_kept.seglst.json`.

### Dropped regions seglst format

Only `start_time` and `end_time` are required (seconds; string or number):

```json
[
  {"start_time": "45.10", "end_time": "48.20"},
  {"start_time": 90.0, "end_time": 92.5}
]
```

```bash
python drop_segments.py --conversation NV-AR-SS10-CONVO25 --channel SPK04
python drop_segments.py --conversation NV-AR-SS10-CONVO25 --channel SPK04 --source original
python drop_segments.py --conversation NV-AR-SS10-CONVO25 --channel SPK04 \
  --seglst Workspace/NV-AR-SS10-CONVO25/edited/SPK04_shifted.seglst.json
python drop_segments.py --conversation NV-AR-SS10-CONVO25 --channel SPK04 \
  --wav Workspace/NV-AR-SS10-CONVO25/edited/SPK04_muffled_free.wav

# Then score with the kept seglst automatically:
python dnsmos_calculation.py --conversation NV-AR-SS10-CONVO25 --channel SPK04 --source edited
```

---

## `shift_seglst.py`

Shifts all seglst timestamps when a 3P edit nudges audio left/right.

- Input (default): `original/<channel>.seglst.json` (override with `--seglst PATH`)
- Required: `--shift` (seconds, decimals allowed; **+** = later/right, **-** = earlier/left)
- Output: `edited/<channel>_shifted.seglst.json`

```bash
python shift_seglst.py --conversation NV-JA-SS08-CONVO24 --channel SPK02 --shift 0.25

# Audio was delayed by 0.1 s -> move seglst earlier
python shift_seglst.py --conversation NV-JA-SS08-CONVO24 --channel SPK02 --shift -0.1

# Explicit input path (e.g. shift an already-kept seglst)
python shift_seglst.py --conversation NV-JA-SS08-CONVO24 --channel SPK02 --shift 0.25 \
  --seglst Workspace/NV-JA-SS08-CONVO24/edited/SPK02_kept.seglst.json
```

DNSMOS will use `_shifted.seglst.json` automatically when `_kept.seglst.json` is absent.

### Shift then drop (aligned timelines)

1. Shift annotations to match the nudged audio:
   ```bash
   python shift_seglst.py --conversation NV-AR-SS10-CONVO25 --channel SPK04 --shift 0.25
   ```
2. Put drop times in the **shifted** timeline in `edited/SPK04_dropped_regions.seglst.json`.
3. Drop using that shifted seglst as the base for `_kept`:
   ```bash
   python drop_segments.py --conversation NV-AR-SS10-CONVO25 --channel SPK04 \
     --seglst Workspace/NV-AR-SS10-CONVO25/edited/SPK04_shifted.seglst.json
   ```
   (If `_shifted.seglst.json` exists, drop uses it automatically even without `--seglst`.)

---

## Output filename suffixes

| Edit type | Filename |
|-----------|----------|
| Non-speech muted | `<channel>_non_speech_muted.wav` |
| Noise removed | `<channel>_noise_removed.wav` |
| Muffled regions fixed | `<channel>_muffled_free.wav` |
| Muffled region labels | `<channel>_muffled_regions.seglst.json` |
| Dropped turns (audio) | `<channel>_dropped.wav` |
| Dropped region labels | `<channel>_dropped_regions.seglst.json` |
| Kept seglst after drops | `<channel>_kept.seglst.json` |
| Shifted seglst | `<channel>_shifted.seglst.json` |

---

## Notes

- Keep `original/` immutable; write derived audio only under `edited/`.
- DNSMOS model is downloaded to `models/sig_bak_ovr.onnx` on first run (or copied from an installed `speechmos` package if present).
- Reference / one-off scripts with `_reference` in the name are not part of the main CLI.
