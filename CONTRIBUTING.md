# Contributing

Thanks for helping with audiocheck-transcode.

By taking part you agree to the [Code of Conduct](CODE_OF_CONDUCT.md). Report security problems privately: see [SECURITY.md](SECURITY.md).

## Wrong verdicts

Open an [issue](https://github.com/Gitguy268/audiocheck-transcode/issues/new/choose) with the file's format, sample rate, where it came from and what the model said. Don't attach music you don't have the rights to share.

## Making a change

1. Fork the repository and create a branch from `main`.
2. Set up and rebuild the data (see "Train it" in the README). `python build_dataset.py --smoke` is a quick check on 4 tracks.
3. If you change `features.py`, change `src/transcode.ts` in audiocheck the same way, regenerate its fixture with `python scripts/js_fixture.py tests/parity_fixture.npz <audiocheck>/tests/unit/transcode-fixture.json`, and run its `node --test tests/unit/*.test.ts`.
4. Train, then run `python eval.py`, `python export.py` (it fails if ONNX and PyTorch disagree) and `python scripts/unseen_encoders.py`.
5. Don't change the test split to make a number go up. New hard cases go into training or validation, and the pull request says so.
6. Open a pull request with the template filled in.
