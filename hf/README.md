---
license: apache-2.0
library_name: onnx
pipeline_tag: audio-classification
base_model: timm/convnext_atto.d2_in1k
tags:
- audio
- spectrogram
- lossless
- transcode-detection
- flac
- onnx
- timm
- onnxruntime-web
metrics:
- accuracy
model-index:
- name: audiocheck-transcode
  results:
  - task:
      type: audio-classification
      name: Lossless vs transcoded (3 s patches)
    dataset:
      type: custom
      name: audiocheck-transcode test split (64 tracks x 8 versions)
    metrics:
    - type: accuracy
      value: 0.928
      name: lossless/lossy accuracy (patches)
    - type: accuracy
      value: 0.870
      name: 8-way version accuracy (patches)
---

<div align="center">

# audiocheck-transcode

A 3.4M-parameter spectrogram model that tells real lossless audio from MP3, AAC, Opus or upsampled audio dressed up as FLAC or WAV. It runs in the browser.

[Code](https://github.com/Gitguy268/audiocheck-transcode) · [How good it is](#how-good-it-is) · [Use it](#use-it) · [Train it](#train-it) · [Limits](#limits) · [Credits](#credits)

![Licence: Apache-2.0](https://img.shields.io/badge/licence-Apache--2.0-blue)
![Parameters: 3.4M](https://img.shields.io/badge/parameters-3.4M-informational)
![ONNX: 13.6 MB](https://img.shields.io/badge/ONNX-13.6%20MB-informational)
![Runs: onnxruntime-web](https://img.shields.io/badge/runs-onnxruntime--web-informational)

</div>

I built this for [audiocheck](https://github.com/Gitguy268/audiocheck), a web page that checks music files without uploading them. audiocheck finds transcodes by looking for the low-pass edge an encoder leaves. That misses encoders with a high or no edge. This model looks at the whole top half of the spectrum, so it also sees what a codec does below its edge.

It reads the same spectrogram audiocheck draws (FFT 8192, Hann, −130 to −20 dB), cut into 3-second patches of 512 frequency rows by 32 frames. Two heads come out of a timm `convnext_atto`: lossless or not, and which of 8 versions the patch looks like. A file's verdict is the mean over up to 8 loud patches.

## How good it is

Held-out test set: 64 tracks (49 real recordings, 15 generated), each made into all 8 versions, so 512 files. No track or upload in it was used for training. File verdicts use 8 patches and the threshold 0.565, which was picked on the validation set, not on these files.

| Version of the file | Model flags it (files) | audiocheck's cutoff rule (per patch) |
|---|---|---|
| Real lossless | 1 of 64 (0 of 28 acoustic or ambient) | 2.2% |
| MP3 128 kbps | 64 of 64 | 91% |
| MP3 320 kbps | 64 of 64 | 91% |
| AAC 128 kbps | 60 of 64 | 81% |
| AAC 256 kbps | 32 of 64 | 2% |
| Opus 96 kbps | 64 of 64 | 94% |
| Opus 160 kbps | 64 of 64 | 93% |
| Upsampled from 22.05, 24 or 32 kHz | 64 of 64 | 91% |

The cutoff rule column is per 3-second patch, because the test data keeps patches, not whole files. On single patches the model gets the lossless/lossy call right 92.8% of the time, the cutoff rule 80.2%.

<details>
<summary>Per-patch numbers, false positives by kind of music, confusion matrix</summary>

Per patch, at threshold 0.565 (15,600 patches, 1,950 per version):

| | Model | Cutoff rule (21 kHz) |
|---|---|---|
| Lossless/lossy right | 92.8% | 80.2% |
| Exact version right | 87.0% | |
| Lossless patches flagged, all | 4.2% | 2.2% |
| Real music | 4.8% | 2.5% |
| Acoustic and ambient real music (909 patches) | 2.6% | 1.1% |
| Musopen and GuitarSet studio recordings (136 patches) | 0.7% | 1.5% |
| Generated audio with a gentle natural rolloff (101 patches) | 2.0% | 0% |

The real-music test tracks were filtered with the cutoff rule before training (see [Data](#data)), so the rule's own false positives on them are low by construction. Averaging 8 patches per file is what brings the model's false positives down to 1 of 64 files.

By sample rate: 44.1 kHz 90.4% lossless/lossy right, 48 kHz 96.8%.

Confusion matrix, rows are the true version, columns the predicted one:

| | lossless | mp3_128 | mp3_320 | aac_128 | aac_256 | opus_96 | opus_160 | upsampled |
|---|---|---|---|---|---|---|---|---|
| lossless | 1577 | 14 | 17 | 3 | 332 | 0 | 0 | 7 |
| mp3_128 | 4 | 1772 | 161 | 0 | 0 | 9 | 3 | 1 |
| mp3_320 | 3 | 54 | 1869 | 0 | 1 | 10 | 10 | 3 |
| aac_128 | 7 | 13 | 20 | 1724 | 158 | 9 | 14 | 5 |
| aac_256 | 613 | 7 | 18 | 7 | 1299 | 1 | 0 | 5 |
| opus_96 | 0 | 3 | 1 | 0 | 0 | 1691 | 255 | 0 |
| opus_160 | 0 | 3 | 9 | 0 | 0 | 243 | 1694 | 1 |
| upsampled | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1950 |

Everything is in [artifacts/metrics.json](metrics.json), with the same numbers at threshold 0.5.

</details>

### Tested

| What | Result |
|---|---|
| ONNX against PyTorch, 64 test patches | max difference 3.8e-5, within rtol 1e-3 / atol 1e-4 |
| onnxruntime-web in Node against PyTorch | same probabilities within 1e-4 (audiocheck's unit test) |
| audiocheck's JS patches against the Python ones | equal within 1 level of 255, with leading silence |
| Encoders not seen in training, 8 test tracks each | MP3 192 CBR 8/8 flagged, Opus 128 8/8, FFmpeg AAC 192 6/8, Vorbis q6 5/8, LAME V0 4/8, Apple AAC 256 3/8, originals 0/8 |
| Training memory on a 16 GB M4 Air | 1.8 GB peak footprint, 12,000 steps in about 30 minutes |
| Speed, 5-minute stereo file, M4 | 75 ms for 8 patches, 130 ms for the model (single-threaded WASM) |

### Not tested

| What | Why it matters |
|---|---|
| Sample rates other than 44.1 and 48 kHz | the model refuses them; audiocheck's own hi-res checks cover upsampled 88.2/96 kHz |
| FDK AAC, Nero AAC, older LAME versions, MP2 | encoders leave different marks |
| Chains (MP3 to AAC to FLAC) and lossy files mastered again after decoding | not in the training data |
| Firefox and Safari | only Node and the onnxruntime-web WASM backend were run |
| Large real-world collections | the test set has 49 real recordings |

## Use it

In the browser, with audiocheck: [`src/transcode.ts`](https://github.com/Gitguy268/audiocheck/blob/transcode-model/src/transcode.ts) turns decoded channels into patches and runs the model with onnxruntime-web. Its [docs/transcode-model.md](https://github.com/Gitguy268/audiocheck/blob/transcode-model/docs/transcode-model.md) explains the setup and the CSP changes.

From the command line (needs ffmpeg):

```sh
git clone https://github.com/Gitguy268/audiocheck-transcode.git
cd audiocheck-transcode
uv venv --python 3.12 && source .venv/bin/activate
uv pip install numpy==2.5.5 onnxruntime==1.32.0 huggingface_hub
hf download Lucasgitguy-co/audiocheck-transcode transcode_detector.onnx labels.json --local-dir artifacts
python predict.py song.flac
```

```
song.flac: lossy or upsampled, most like mp3_320 (p_lossy 1.000, threshold 0.565, 8 patches)
```

Inputs and outputs of the ONNX file:

| Name | Shape | Meaning |
|---|---|---|
| `patches` | `[batch, 1, 512, 32]` float32 | patch bytes / 255 (see `features.py`) |
| `binary_logits` | `[batch, 2]` | lossless, transcoded or upsampled |
| `codec_logits` | `[batch, 8]` | the 8 versions in `labels.json` order |

The codec guess only means something when the file is flagged: real lossless audio is read as `aac_256` about one patch in six.

## Train it

Everything runs on an Apple silicon Mac with ffmpeg (libmp3lame, libopus) installed. About 10 GB of disk.

```sh
source env.sh && uv venv --python 3.12 && uv pip install -r requirements.txt
python fetch_sources.py                       # 7 GB of CC0 / CC BY / CC BY-SA FLAC + GuitarSet into raw/
python fetch_sources.py --only classical --tracks 14
python build_dataset.py                       # patches into data/, about an hour, resumable
python train.py --steps 12000 --cooldown-seconds 30     # about 30 minutes on an M4 Air
python eval.py && python export.py && python scripts/unseen_encoders.py
```

`train.py` saves every 250 steps and continues with `--resume`. `--cooldown-seconds` pauses every 1,000 steps so a fanless Mac doesn't throttle.

<details>
<summary>How the data is made</summary>

### Data

Real recordings: 213 tracks from 84 archive.org uploads under CC0, CC BY or CC BY-SA, 24 of them Musopen recordings (CC0 or marked public domain), and 60 GuitarSet recordings. They cover classical, electronic, rock, pop, jazz, hip hop, folk, ambient and field recordings. [ATTRIBUTION.md](https://github.com/Gitguy268/audiocheck-transcode/blob/main/ATTRIBUTION.md) lists every one. Plus 150 generated tracks: harmonic notes up to Nyquist, drum-like noise bursts, and 50 with a gentle 6 to 18 dB per octave rolloff, which are still lossless.

"Lossless" uploads are not always lossless. I dropped:

- 36 tracks with a brick-wall cutoff found by a port of audiocheck's `findCutoff`, either in the resampled excerpt or at the file's own rate. Some of these may be real recordings with little treble, so the filter is conservative.
- 1 track at 32 kHz, 1 silent one.
- Uploads whose file names showed commercial releases posted by someone else, a covers album and a mashup archive (`fetch_sources.SKIP`).

Each track is cut to a 150-second excerpt, given a random gain of 0 to −6 dB and quantised to its own bit depth. About 30% are resampled to 48 kHz first. Then FFmpeg makes the 8 versions in memory: lossless, MP3 128/320 (LAME CBR), AAC 128/256 (FFmpeg's encoder), Opus 96/160, and upsampled from 22.05/24/32 kHz. Every version is decoded back to the same bit depth, so the versions differ only by codec. Up to 40 loud patches per track.

Splits: 315 / 44 / 64 tracks. An upload never spans two splits, except the big Musopen collections and GuitarSet, which are split by track. So the same pianist, room or guitar can be in both training and test.

The ffmpeg builds here have no soxr, so resampling uses FFmpeg's own resampler with a long filter.

### Training

timm `convnext_atto` from ImageNet weights, first layer summed to one channel, plus two linear heads. AdamW, learning rate 1e-3 with cosine decay, batch 32, fp16 autocast on MPS, 12,000 steps. The lossless class is weighted 7 times in the binary loss because it is 1 in 8 patches. No frequency masking, because blanking a band draws a fake cutoff. Best validation checkpoint: step 11,000.

</details>

## Limits

- A pass is not proof. High-bitrate AAC (half of AAC 256 files pass) and LAME V0 often look lossless to it.
- On single patches it flags more real lossless audio than the cutoff rule (4.2% against 2.2%). Use whole files, not patches.
- 64 test tracks is a small test set. Each "of 64" figure has a few files of uncertainty in it.
- It was trained on FFmpeg's encoders only. Apple's AAC 256 passed 5 of 8 times in my check.
- The real recordings are archive.org uploads. I checked them by file name and spectrum, but I cannot prove each one is the artist's own lossless master.

## Credits

| What | By | Licence |
|---|---|---|
| [convnext_atto weights](https://github.com/huggingface/pytorch-image-models) | Ross Wightman (timm) | Apache-2.0 |
| [audiocheck](https://github.com/Gitguy268/audiocheck) spectrogram and `findCutoff` | me, after [fakeflac](https://github.com/mevdschee/fakeflac) by Maurits van der Schee | MIT |
| [GuitarSet](https://zenodo.org/records/3371780) | Xi, Bittner, Pauwels, Ye, Bello | CC BY 4.0 |
| archive.org and Musopen recordings | listed in [ATTRIBUTION.md](https://github.com/Gitguy268/audiocheck-transcode/blob/main/ATTRIBUTION.md) | CC0, CC BY, CC BY-SA, public domain |

Code and model: Apache-2.0, see [LICENSE](https://github.com/Gitguy268/audiocheck-transcode/blob/main/LICENSE) and [NOTICE](https://github.com/Gitguy268/audiocheck-transcode/blob/main/NOTICE). No audio is in this repository or in the model. To contribute, see [CONTRIBUTING.md](https://github.com/Gitguy268/audiocheck-transcode/blob/main/CONTRIBUTING.md). Security problems: [SECURITY.md](https://github.com/Gitguy268/audiocheck-transcode/blob/main/SECURITY.md).
