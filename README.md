# Chilpa Mood plugin

> [!WARNING]
> **Experimental.** Mood analysis runs locally with offline models. Audio,
> library information and analysis results are not sent to an external provider.
> Classification can be inaccurate. The only network use is the optional,
> explicit initial download of model files; cached models work offline.

This process plugin classifies a 60-second local audio excerpt into six scores
and produces a 1,280-value similarity vector. Chilpa stores the results and
updates five Mood playlists plus two similarity playlists after Analyze.

The models are **not included** in the package. They download from the
[Essentia model repository](https://essentia.upf.edu/models/) only after Mood
is enabled in the plugin settings. Every file has a pinned size and SHA-256;
a mismatch is rejected before use. Verified models stay in the plugin's cache.
In Chilpa, open Settings > Library > Analysis > Mood models > Manage to
enable the plugin and follow the download. The settings show the current file,
verified bytes and total progress. Cancel stops the transfer and keeps fully
verified files so Retry downloads only what is missing. Disabling analysis
stops it and keeps the models, so enabling it again needs no download. "Remove
models" deletes them.

Run "Generate Mood playlists" in the same settings group after the models are
ready. The generated lists appear in the Mood folder under Playlists in the
sidebar. "Analyze the library" also updates them after the built-in analysis.
Only local library files are analyzed: the host needs decoded audio and does
not request source-plugin streams for this feature.

The seven MTG models are licensed under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
They allow noncommercial use with attribution and share-alike terms. The
plugin's own code is MIT. Essentia is used only to verify the audio frontend
during development; the package contains neither Essentia nor its code.

## Contract

JSON-RPC 2.0 over standard input and output, protocol 1. Chilpa decodes the
local file and sends PCM; the plugin never reads the music folder or uploads
audio.

| Method | Takes | Answers |
| --- | --- | --- |
| `analysis.status` | | `enabled`, `ready`, `downloading`, `state`, `model`, `version`, `concurrency`; `progress` while downloading; `error` when a download did not finish |
| `analysis.begin` | `sample_rate_hz`, 8000 to 384000 | `stream` |
| `analysis.append` | `stream`, `pcm_i16_le`: base64 little-endian signed 16-bit mono | `received`, in bytes |
| `analysis.finish` | `stream`, with 1 to 65 seconds received | `model`, `version`, six `scores`, `embedding` |
| `analysis.abort` | `stream` | `aborted` |

`state` is `disabled`, `missing`, `downloading` or `ready`. `model` and
`version` say what a result belongs to: results of two of them are not
comparable. `concurrency` is how many streams may be open at once, counting
the ones in `analysis.finish`. A stream with no call for 60 seconds is
dropped.

An error may carry `error.data.reason`:

| Reason | Meaning |
| --- | --- |
| `disabled`, `missing`, `downloading` | The analyzer cannot work now. Nothing is wrong with the track |
| `busy` | `concurrency` streams are open already |
| `audio` | This audio is outside the contract |
| `unknown_stream` | The stream ended, was dropped or never existed |
| `aborted` | `analysis.abort` ended it during `analysis.finish` |

An error with no reason is a failure while analyzing that track.

## Build

Create a Python 3.13 environment, install the pinned packages in
`requirements.txt` plus `pyinstaller==6.16.0`, then run `tools/build-native`.
The build script checks Chilpa's ZIP limits. Builds are native to their target
platform, so build separately on Linux, macOS and Windows.

Linux releases use the pinned Debian Bookworm image so bundled libraries
also run on Ubuntu 24.04. Packaging rejects hosts newer than glibc 2.39.
Build the image once, then package and test without network access:

```sh
docker build -t chilpa-mood-builder -f tools/package-linux.Dockerfile .
docker run --rm --network none --user "$(id -u):$(id -g)" \
  -v "$PWD:/source" chilpa-mood-builder python tools/build-native
docker run --rm --network none --user "$(id -u):$(id -g)" \
  -e PYTHONPATH=/source/src -v "$PWD:/source:ro" \
  chilpa-mood-builder python -m unittest discover -s tests
```

The mel frontend matched Essentia 2.1b6.dev1389 on four test frames with a
maximum absolute difference below `4e-7`. The 96-by-257 basis in
`assets/mel-basis-16k.npy` is numerical filter output generated from the
documented 16 kHz Slaney, linear, unit-triangle configuration. It is data,
not Essentia source code.
