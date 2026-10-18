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
removes its models. "Remove models" also clears the cache.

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

The process contract is JSON-RPC 2.0, protocol 1. `analysis.begin` accepts a
sample rate, `analysis.append` receives base64 little-endian signed 16-bit
mono PCM, and `analysis.finish` returns six scores and an embedding. Chilpa
decodes the local file and sends PCM; the plugin never reads the music folder
or uploads audio.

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
