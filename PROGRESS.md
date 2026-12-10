# Progress

## 2026-12-10, v1

- Data: 320 archive.org + GuitarSet tracks downloaded (7.4 GB, raw/), 34 dropped (32 already had a
  brick-wall cutoff, 1 at 32 kHz, 1 silent; data/dropped.jsonl). Commercial releases uploaded under a CC
  licence by someone else were excluded by name (fetch_sources.SKIP). 150 generated tracks (50 gentle rolloff).
- Splits: 329 / 41 / 66 tracks, 70.8k / 8.9k / 15.7k patches, 8 balanced classes, 147 tracks at 48 kHz.
  Grouped by upload, except uploads with more than 3 tracks (Musopen, GuitarSet), which split by track.
- No ffmpeg on this Mac has soxr: resampling uses swr (filter_size 128, cutoff 0.98).
- Train: convnext_atto, 3.38M params, 12k steps batch 32 fp16 autocast on MPS, ~7.8 it/s, 30 s cooldown per
  1000 steps, peak memory footprint 1.80 GB (/usr/bin/time -l). Best val at step 11000.
- Test (artifacts/metrics.json), threshold 0.93 chosen on val for <=2% FP:
  codec top-1 88.2% (chunks) / 90.5% (files); binary 92.6% vs 80.7% for audiocheck's cutoff rule;
  lossless FP 3.4% chunks (heuristic 3.2%), 0% files. AAC 256 is the weak class: 48% caught (heuristic 3%).

## 2026-12-10, v1 final (published)

- v1 above was trained on data that still had three bad uploads (commercial rock, covers, mashups) and
  lossy-sourced "lossless" tracks: a Musopen Mazurka stops at 18.65 kHz, found because the model flagged it.
  build_dataset now also runs the cutoff check at each file's own rate (data/native_cutoffs.jsonl) for every
  split; 36 tracks dropped for a cutoff in total. v1 and v1b are in runs/ and were never published.
- Threshold: picking it on ~42 val lossless files overfits (0.24 flagged 14/65 test files). Rule now: <=2% FP
  on val chunks (~1,230), applied to file means: 0.565.
- Final (runs/main/best.pt, step 11000): files 1/64 lossless flagged (0/28 acoustic+ambient), MP3 and Opus
  64/64, AAC 128 60/64, AAC 256 32/64, upsampled 64/64. Patches: binary 92.8% vs cutoff rule 80.2%, lossless
  FP 4.2% vs 2.2%. Unseen encoders (artifacts/unseen_encoders.json): MP3 192 8/8, Opus 128 8/8, FFmpeg AAC 192
  6/8, Vorbis q6 5/8, LAME V0 4/8, Apple AAC 256 3/8, originals 0/8.
- v2 idea for AAC 256: pool 4 or 2 bins instead of 8 (2-4x compute, full re-extraction).
