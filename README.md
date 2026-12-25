# Aurora Chat

Aurora Chat is an offline Android app that runs both a chat model and a 256×256 image generator on the phone itself. No network connection is needed after installation.

## Features

- **Chat:** Aurora2.5-400M-A20M-SFT, a 400M-parameter MoE model running through a native C++ inference engine.
- **Image generation:** AuroraIMG2-100M, a 256×256 diffusion model accelerated by the MediaTek NPU.
- **CPU fallback:** image generation automatically switches to CPU when the MediaTek NPU is missing, unsupported, or fails at runtime.
- **Batch prompts:** load a `.txt` file with one prompt per line. Images are saved to `Pictures/AuroraIMG/Batch_<timestamp>/` with progress and a live preview.
- **Real Time T2I Demo:** continuously generates images from the current prompt, with its own step count (default 8).
- **Defaults:** temperature 0.3, top-K 20, top-P 0.98, repeat penalty 1.15, image steps 8.

## Download

Compiled APKs are available in [Releases](https://github.com/ThatHungarian/Aurora-Chat/releases/latest).

The build targets Android 9+ (API 29+) and arm64-v8a. It is optimized for MediaTek NPU devices and falls back to CPU otherwise.

```powershell
adb install -r aurora.apk
```

## Build

Requirements:

- Android SDK with build-tools 37.0.0 and platform android-37.2
- JDK 17 or newer
- Android NDK r27c
- Python 3
- MediaTek Neuron / TFLite bridge AARs unpacked into `_work/aarx` (or set `AURORA_AARX`)
- Git LFS when cloning the repository

PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File build.ps1
```

Bash / Git Bash:

```bash
bash build.sh
```

Output: `build/aurora.apk`

Optional environment overrides: `AURORA_AARX`, `AURORA_BUILD_TOOLS`, `AURORA_ANDROID_JAR`, `AURORA_JDK`, `AURORA_NDK` (or `ANDROID_NDK_HOME`).

### Signing

Release builds are signed with a private keystore. Copy `keystore.properties.example` to `keystore.properties` (ignored by git) and point it at your keystore, or set `AURORA_KEYSTORE`, `AURORA_KEYSTORE_PASS`, `AURORA_KEY_ALIAS`, and `AURORA_KEY_PASS`.

If no keystore is configured, the build scripts create a local debug key in `_work/signing/` for testing only. Do not publish debug-signed builds.

## Performance

Measured on a 2407FPN8EG (MediaTek MT6989, 12 GB, Android 16):

| Test | Workload | Prefill / Text | Decode / Denoise | First token / VAE | Speed | Total |
|------|----------|----------------|------------------|-------------------|-------|-------|
| Chat | 22-token prompt | Prefill 22 ms | Decode 46 tok · 81 ms | First token 23 ms | 566 tok/s | 104 ms |
| Chat | 30-token prompt | Prefill 37 ms | Decode 105 tok · 149 ms | First token 37 ms | 706 tok/s | 186 ms |
| Chat | 89-token prompt | Prefill 51 ms | Decode 104 tok · 105 ms | First token 52 ms | 990 tok/s | 157 ms |
| Chat | 209-token prompt | Prefill 105 ms | Decode 103 tok · 95 ms | First token 106 ms | 1,089 tok/s | 201 ms |
| Image | 8 steps | Text 100 ms | Denoise 890 ms | VAE 135 ms | 111 ms/step | 1.18 s |
| Image | 20 steps | Text 106 ms | Denoise 2,208 ms | VAE 134 ms | 110 ms/step | 2.49 s |

Startup warmup is around 80–100 ms for chat and 600–800 ms for image generation. Model files are cached after the first run.

## Project layout

- `app/src/com/freebuff/aurora/MainActivity.java` — JNI bridge, image pipeline, CPU fallback, batch processing
- `app/src/com/freebuff/aurora/ChatEngine.java` — chat wrapper, tokenization, generation
- `app/src/com/freebuff/aurora/ChatTokenizer.java`, `Tokenizer.java` — text tokenizers
- `app/src/native/` — native MoE engine and JNI bindings
- `app/assets/index.html` — WebView UI and settings
- `app/assets/` — model weights (large files stored with Git LFS)
- `build.ps1`, `build.sh` — build scripts

## License

MIT — see [LICENSE](LICENSE).
