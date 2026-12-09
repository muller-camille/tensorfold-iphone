<p align="center">
  <img src="Resources/tensorfold-logo.png" alt="TensorFold logo" height="104">
  &nbsp;&nbsp;&nbsp;&nbsp;
  <img src="Resources/thinkoff-heart.png" alt="ThinkOff logo" height="104">
</p>

<h1 align="center">TensorFold for iPhone</h1>

<p align="center">
  <strong>Offline voice and text chat for iPhone running Qwen4-35B-A3B (NVFP4) completely on device</strong>
</p>

<p align="center">
  <a href="#demo-video">Watch the Offline Demo</a> ·
  <a href="#measured-numbers">Measured Numbers</a> ·
  <a href="#build-from-source">Build from Source</a> ·
  <a href="#getting-a-model-without-a-cable">Model Download</a> ·
  <a href="#api-server-openai-llamacpp-and-ollama-compatible">API Server</a> ·
  <a href="#iphone-17-pro-and-other-12-gb-iphones">iPhone 17 Pro</a> ·
  <a href="#licences">Licences</a>
</p>

<p align="center">
  <strong>Two licences:</strong> the app in this repository (UI, voice, model download) is <a href="LICENSE">AGPL-3.0</a>.<br>
  The <a href="https://github.com/ThinkOffApp/TensorFold/tree/phone-preview">TensorFold engine</a> that runs the model is <a href="https://github.com/ThinkOffApp/TensorFold/blob/phone-preview/LICENSE">Apache 2.0</a> and lives in its own repository. <a href="#licences">Details</a>
</p>

---

> [!NOTE]
> **Preview release.** Measured on an **iPhone 16 Pro Max** only (8 GB RAM); no other iPhone has been tried yet. This app links the `phone-preview` branch of [ThinkOffApp/TensorFold](https://github.com/ThinkOffApp/TensorFold/blob/phone-preview/docs/ios-phone.md) (pinned in [`ENGINE_PINS.json`](ENGINE_PINS.json)). The public app + public engine commit pair compiles, signs and passes all 34 macOS unit tests, and an earlier pin ran on the iPhone 16 Pro Max on 8 Dec 2026 (three short spoken turns, 5.2 to 5.8 tok/s, model copied over USB beforehand). The demo video and the table below come from builds of the same code in our working tree.

## Demo Video

https://github.com/user-attachments/assets/de6771bd-ee98-49c8-a8c2-82c18269571a

A spoken, hands-free conversation with the phone in airplane mode, recorded on an iPhone 16 Pro Max on 8 Dec 2026. It has sound: GitHub's player starts muted, so tap the speaker icon to hear the phone listen and answer aloud (1 min 48 s).

<p align="center">
  <img src="docs/img/demo-still.jpg" alt="TensorFold on an iPhone 16 Pro Max: a spoken conversation with Qwen4-35B-A3B, airplane mode on, 5.7 tok/s and 4.33 GiB peak in the status line" width="300">
</p>

- If the player does not show: [the same video as a file](docs/video/demo.mp4) (7 MB)
- [The announcement with this video on X](https://x.com/i/status/2130312162014880205)
- Earlier demo on X: [a spoken conversation about quantum gravity and consciousness](https://x.com/i/status/2130257525756821724) (real time, not sped up; two long answer parts were cut for length)

---

## How It Works

![TensorFold for iPhone: On-Device Voice and Chat Pipeline](docs/img/app-overview.png)

No cloud calls: the 35B language model, speech recognition, and spoken replies all run locally on your iPhone. An optional [API server](#api-server-openai-llamacpp-and-ollama-compatible), off until you turn it on, lets your own computers on the same network use the model too.

- **On-device voice chat (`Sources/Voice/`):** `SpeechCapture` streams microphone input through Apple's on-device `SFSpeechRecognizer` (network disabled). `SentenceChunker` splits streamed tokens into speakable sentences, `SpokenLanguage` picks a natural on-device voice per sentence, and `VoiceChat` speaks answers aloud via `AVSpeechSynthesizer` while the model is still generating. A spoken question starts a hands-free conversation: after each answer has been read out the microphone opens again by itself, until nothing is said for 10 seconds. Tap the mic button or Stop to interrupt.
- **Flash-streamed 35B engine (`Sources/Engine/`):** `Qwen4Engine` adapts the prebuilt `libtfqwen4.a` Metal engine through a clean Swift protocol (`load`, `generate`, `reset`, `close`, `greedyCheck`, memory telemetry). Only the active routed experts are streamed from flash into a bounded expert cache (`1536 MB`), keeping peak memory around `4.3 GiB`.
- **In-app model management (`Sources/Models/`):** Pinned Hugging Face manifests with SHA-256 verification and resumable Wi-Fi background downloads, or copy the model folder over USB.

---

## Measured Numbers

![Measured Footprint and Throughput on iPhone 16 Pro Max](docs/img/iphone-metrics.png)

Measured on an **iPhone 16 Pro Max** on **8 Dec 2026** (see [docs/ios-phone.md](https://github.com/ThinkOffApp/TensorFold/blob/phone-preview/docs/ios-phone.md) for the full switch list):

| Metric | Measured Result | Notes |
| --- | --- | --- |
| **Model** | `RadixArk/Qwen4-35B-A3B-NVFP4` | 46.9 GB (43.7 GiB) on disk, 40 layers, 256 experts/layer |
| **Short answers (cool phone)** | **5.9 - 6.0 tok/s** | ~110-token replies starting cool |
| **Long spoken conversation** | **4.2 - 5.8 tok/s** | Sustained spoken chat |
| **Reading a long prompt (prefill)** | **11.9 tok/s** | 163-token prompt in 13.7 s. The same build with the whole-prompt pass switched off: 6.7 tok/s (24.3 s). Flash read while reading the prompt: 8.3 GB against 24.1 GB |
| **Reading a short prompt (prefill)** | **5.8 tok/s** | 19-token prompt; too short for the whole-prompt pass to help |
| **Time to first token** | **3.0 - 4.1 s** | Short spoken question, from sending it to the first token of the reply |
| **Model load** | **13 s** | From opening the model to ready |
| **Peak app memory** | **~4.3 GiB** | Inside 8 GB iPhone RAM (`1536 MB` expert cache) |
| **Reply verification** | **Reference-identical (short benchmarks)** | Short benchmark replies identical to the engine's own reference for this 8-bit profile |

> [!IMPORTANT]
> **Scope & caveats:**
> - Tested on **iPhone 16 Pro Max** only.
> - Prompt reading: a prompt longer than 16 tokens is now read layer by layer, so each layer's experts come off flash once for the whole prompt instead of once per 16-token step. On the 163-token prompt above that is 1.8x faster with the same reply word for word. The two prompt-reading rows were measured with this engine code in a build of our working tree; the pinned public engine commit was checked on a Mac with the phone's settings (reference replies identical, and about 7x fewer flash reads on a 1,162-token prompt) and compiled for iOS, but this exact public pair has not been run on the phone. Prompts of many hundreds of tokens have not been timed on the phone yet.
> - Large shared matrices are stored at 8-bit (`RESIDENT_Q8`) to fit in 8 GB RAM; no formal quality benchmark of that step has been run yet.
> - Building and running with the `1536 MB` expert cache (~4.3 GiB peak) requires Apple's `com.apple.developer.kernel.increased-memory-limit` entitlement (paid Apple Developer account).

---

## iPhone 17 Pro and Other 12 GB iPhones

The iPhone 17 Pro, 17 Pro Max and iPhone Air have 12 GB of RAM instead of 8 GB. For this model the extra RAM matters more than the faster chip. Every token reads its experts from flash, and a larger expert cache means fewer of those reads. The app reads the phone's RAM at launch (`Sources/Engine/DeviceProfile.swift`) and picks its settings from it:

| Setting | 8 GB phones (measured) | 12 GB phones (not measured yet) |
| --- | --- | --- |
| Expert cache, default | `1536 MB` | `3072 MB` (about 6 GB peak with the engine) |
| Expert cache, menu | 256 MB to 3 GB | 512 MB to 6 GB |
| Context per conversation | 4,096 tokens | 8,192 tokens |

- **Not measured on a 12 GB phone yet.** The 12 GB column comes from the memory arithmetic, not from a run. The app still caps the cache at what iOS says the app may use, minus what the engine needs at that context.
- **The 8 GB column is unchanged** and keeps its stored setting. A 12 GB phone stores its cache size under a key of its own, so a size picked on an 8 GB phone does not follow a backup onto a new phone.
- **Compare both profiles on one phone** by launching with `TF_MEMORY_CLASS=8` (or `12`), for example `xcrun devicectl device process launch --environment-variables '{"TF_MEMORY_CLASS":"8"}' ...`. The status line and `Library/Caches/tf-events.log` name the phone and its class.
- **Kernel switches were tuned on the A18 Pro.** `TF_QWEN4_TG32`, `TF_QWEN4_MOE_SERIAL` and the GPU warm-keep switches (see the [engine's switch list](https://github.com/ThinkOffApp/TensorFold/blob/phone-preview/docs/ios-phone.md#the-measured-configuration)) may have different best values on the A19 Pro. A value in the launch environment wins over the app's, so they can be swept without a rebuild.
- **16-bit shared weights.** `TF_QWEN4_RESIDENT_Q8=1` exists to fit 8 GB. On 12 GB, launching with `TF_QWEN4_RESIDENT_Q8=0` keeps those matrices at BF16. That should be closer to the original model but slower to decode (twice the bytes per token for the dense part), and it uses more RAM; the greedy check's reference is for the 8-bit profile and will differ.
- **Engine work, not in this app:** the A19 Pro has matrix units in each GPU core (reachable through Metal 4 tensor operations). That would mostly speed up prompt reading, which is compute-bound, rather than decoding, which waits on flash.

---

## Repository Structure

| Path | Role |
| --- | --- |
| `Sources/Engine/TensorFoldEngine.swift` | Shared engine protocol (`load`, `EngineConfig` with explicit `cacheMB`, `generate`, `reset`, `close`, `greedyCheck`, memory figures) and `Qwen4Engine` adapter for `libtfqwen4.a` |
| `Sources/App/ChatSession.swift` | Single active engine lifecycle, chat turns, Stop handling, and headless measurement hooks (`TF_AUTOCHAT`, `TF_QWEN4_AUTOCHAT`) |
| `Sources/UI/` | Chat interface, expert cache menu, live telemetry bar (prefill, decode tok/s, peak memory), voice picker, model download sheet, and greedy reference check |
| `Sources/Voice/` | On-device `SpeechCapture`, `SentenceChunker`, `SpokenLanguage`, and `VoiceChat` (no network) |
| `Sources/Models/` | Pinned-manifest resumable HTTP Range downloader (`Sources/Models/Core`) and background `URLSession` coordinator (`ModelDownloadCenter.swift`) |
| `Sources/Server/` | Optional API server (OpenAI and Ollama APIs): protocol logic in `Core` (tested on macOS and Linux), `NWListener` server in `APIServer.swift`, its sheet in `Sources/UI/ServerView.swift` |
| `Sources/Engine/DeviceProfile.swift` | RAM class of the phone (8 GB or 12 GB), which sets the default expert cache, the cache menu and the context length |
| `ENGINE_PINS.json` | Exact engine repository, branch, and commit (`498b8e12b`) this app is built against |

---

## Build from Source

### Prerequisites

- **macOS** with **Xcode** and the iOS SDK
- **Zig 0.17.0** (matching `.zig-version` in the engine repo)
- **`xcodegen`** (`brew install xcodegen`)
- **Apple Developer account** with a provisioning profile granting `com.apple.developer.kernel.increased-memory-limit`
- **iPhone** with 8 GB RAM and about **47 GB** of free storage (measured on iPhone 16 Pro Max)

### Step 1: Build the iOS Engine Static Library (`libtfqwen4.a`)

Clone [ThinkOffApp/TensorFold](https://github.com/ThinkOffApp/TensorFold/tree/phone-preview), check out the `phone-preview` branch, and run the two build steps from its [`docs/ios-phone.md`](https://github.com/ThinkOffApp/TensorFold/blob/phone-preview/docs/ios-phone.md):

```sh
ZIG=/path/to/zig-0.17.0/zig
LIB=$("$ZIG" env | sed -n 's/.*\.lib_dir = "\(.*\)".*/\1/p')
tools/ios/zig_lib_ios.sh "$LIB" /tmp/zig-lib-ios

"$ZIG" build qwen4-app-lib -Dios-zig-lib=/tmp/zig-lib-ios
# Produces zig-out/ios/libtfqwen4.a and tools/ios/tfqwen4.h
```

### Step 2: Build and Sign the iPhone App

From this repository, point `QWEN_REPO` at your TensorFold checkout and run the build script (it never installs anything automatically):

```zsh
QWEN_REPO=/path/to/TensorFold BUNDLE_ID=your.bundle.id scripts/build_ios.sh OUT_DIR [PROFILE]
```

- The signing team is read from your provisioning profile. Omit `[PROFILE]` to let the script pick an installed development profile matching `BUNDLE_ID` (or a wildcard profile).
- Output is a signed `OUT_DIR/TensorFold.app`.

### Step 3: Run the macOS Unit Tests

The downloader core and manifest verification tests run locally on macOS against a local HTTP Range test server (`scripts/dev_range_server.py`) with a synthetic test model:

```zsh
swift test
```

On Linux, `swift test` runs the voice and API server tests (the model download needs CryptoKit, so it is left out there).

### Step 4: Install and Load the Model

> [!NOTE]
> Installing with `xcrun devicectl` and loading a model folder copied over USB is the path we ran on a phone from this public cut. The in-app download is described from the app code: the downloader has passed all 34 macOS unit tests against a local server and a small-file fetch test against Hugging Face, and has not yet been run end-to-end on an iPhone.

1. Install `OUT_DIR/TensorFold.app` onto your iPhone with Xcode (**Window -> Devices and Simulators**) or `xcrun devicectl`.
2. Get `Qwen4-35B-A3B-NVFP4` (about **47 GB** free storage required) onto the phone in either of two ways:
   - **In-app download:** open **Models** in the app menu to download over Wi-Fi with SHA-256 verification.
   - **Over USB cable:** copy the `Qwen4-35B-A3B-NVFP4` folder (containing `config.json` and the `.safetensors` shards) into the app's **Documents** folder using Finder or the iOS Files app.
3. Open the app once while the phone is online. iOS has to verify the developer certificate of a freshly installed development build and shows "Unable to Verify App" in airplane mode. After that first launch the app runs fully offline.

---

## Getting a Model Without a Cable

*(Described from the code; macOS unit tests pass, end-to-end iPhone download test pending.)*

A model that is not already in **Documents** can be downloaded inside the app (model picker, or **Models** in the menu). The app displays the download size, available free space, model licence, and attribution first, downloads over Wi-Fi in the background, verifies every file by SHA-256, and only makes the folder visible once every check passes. A folder copied by cable continues to work as before.

- `Resources/Models/qwen4.manifest.json`: pinned Hugging Face repo, full commit revision, licence, attribution, and per-file size and SHA-256 (generated by `scripts/make_manifest.py`). A manifest without a full commit hash is refused.
- `Sources/Models/Core`: resumable HTTP Range downloader writing into `<folder>.partial` until every file passes verification.
- `Sources/Models/ModelDownloadCenter.swift`: background `URLSession` manager and app delegate hook.

---

## API Server (OpenAI, llama.cpp and Ollama compatible)

*(Unit tested, and checked over a real socket against a stand-in engine on Linux with curl, the official OpenAI Python SDK and the official `ollama` Python library; not yet run on an iPhone.)*

Turn on **API server** in the menu and other devices on the same Wi-Fi (or on the phone's Personal Hotspot) can use the model through two APIs on one port:

- **OpenAI's chat API**, which llama.cpp's `llama-server` and TensorFold's desktop `tensorfold serve` also speak, at `http://PHONE-IP:8080/v1`
- **Ollama's API** at `http://PHONE-IP:8080` (no `/v1`), for the `ollama` command, its Python and JavaScript libraries, Open WebUI and other Ollama apps

The sheet shows both base URLs, the API key and ready-to-copy examples.

### OpenAI and llama.cpp

```sh
curl http://192.168.1.23:8080/v1/chat/completions \
  -H 'Authorization: Bearer tf-...' -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hello!"}],"stream":true}'
```

```python
from openai import OpenAI
client = OpenAI(base_url="http://192.168.1.23:8080/v1", api_key="tf-...")
reply = client.chat.completions.create(model="qwen4", messages=[{"role": "user", "content": "Hello!"}])
```

| Route | |
| --- | --- |
| `POST /v1/chat/completions` | Streaming (server-sent events) or whole answers. `max_tokens` / `max_completion_tokens` / `n_predict` (default 1024), `temperature` (default 0.7, 0 is greedy), `stop`, `stream_options.include_usage`, llama.cpp's `cache_prompt`. Answers carry `usage` and llama.cpp's `timings` (`prompt_n`, `cache_n`, `predicted_per_second`, ...) |
| `GET /v1/models` | The loaded model and its context length |
| `GET /health`, `GET /` | Open without a key; `/health` answers 503 while the model loads |

- **Not supported:** raw completions (`/v1/completions` answers 501: the engine only runs chat turns), images, tool calls, `n` > 1. `top_p`, `top_k`, `seed` and penalties are ignored (the engine samples with top-k 20, top-p 0.95), and so is `model`.

### Ollama

```sh
OLLAMA_HOST=192.168.1.23:8080 ollama run qwen4 "Hello!"     # with the key turned off
```

```python
from ollama import Client
client = Client(host="http://192.168.1.23:8080", headers={"Authorization": "Bearer tf-..."})
reply = client.chat(model="qwen4", messages=[{"role": "user", "content": "Hello!"}])
```

| Route | |
| --- | --- |
| `POST /api/chat` | Streams newline-delimited JSON unless `"stream": false`, as Ollama does. `options.temperature`, `options.num_predict` (-1 means the server's default, 1024), `options.stop`. The last object carries `done_reason` and the durations in nanoseconds (`prompt_eval_count`, `eval_count`, ...). A request with no messages answers at once with `done_reason: "load"` |
| `POST /api/generate` | `prompt` and `system` as one turn of its own; each request starts the conversation over |
| `GET /api/tags`, `GET /api/ps`, `POST /api/show` | The loaded model, whatever name is asked for: size on disk, `qwen4` family, `NVFP4`, its context length in `model_info` and the `completion` capability |
| `GET /api/version`, `HEAD /` | Open without a key, for clients that check the server is up |

- **Keys:** the `ollama` command and most Ollama apps send no key. Turn **Require the key** off for them, on a network you trust. Clients that can send a header (the Python and JavaScript libraries, Open WebUI) work with the key on.
- **Refused with a clear error:** `format` (structured output), images, `raw` prompts, `suffix` (fill in the middle), custom `template`s (400); `/api/pull`, `/api/push`, `/api/create`, `/api/copy`, `/api/delete`, `/api/embed`, `/api/embeddings` and blobs (501), because the phone serves the one model loaded in the app. `tools`, `think`, `keep_alive` and other options are ignored. `/api/version` reports 0.40.21, the Ollama release current when these routes were written.

### How requests map onto the phone engine

The same for both APIs:

- **One conversation, reused.** The engine keeps one conversation and reads only the tokens it has not seen. When a request is the previous conversation plus one new user message (what chat clients send), only that new message is read, so follow-ups start about as fast as in the app. Any other request, such as a different conversation, an edited history or a regenerated answer, starts over: the engine forgets, and the request is read as one message.
- **System message.** The engine's own system message is fixed when the model loads. A request's system message goes at the start of its first user message, and earlier turns of a conversation that starts over go in as a transcript.
- **One at a time.** Requests wait their turn. The app's own chat and voice pause while the server is on, and the model cannot be switched or reloaded.
- **App in front only.** iOS does not let a background app use the GPU, so the server pauses when you leave the app and resumes when you return. The screen stays on while it serves.
- **Key on by default.** Send `Authorization: Bearer KEY` (or `x-api-key`). The key can be turned off or replaced in the sheet. iOS asks once for local network access.
- **Headless runs:** `TF_SERVER=1` turns the server on at launch, `TF_SERVER_KEY` sets the key for that run, `TF_SERVER_OPEN=1` needs none and `TF_SERVER_PORT` changes the port.

Code: `Sources/Server/Core` (HTTP parsing, the OpenAI, llama.cpp and Ollama JSON, the conversation mirror, stop sequences; no Apple frameworks, tested by `swift test` on macOS and Linux) and `Sources/Server/APIServer.swift` (the `NWListener`, connections, the engine queue).

---

## Licences

Two different licences apply to what ends up on the phone. GitHub's sidebar only shows the one for this repository.

| Part | Licence | Where it lives |
| --- | --- | --- |
| **The app** (UI, voice, model download, build scripts) | **AGPL-3.0-only** | This repository, [`LICENSE`](LICENSE) |
| **The TensorFold engine** (runs the model) | **Apache License 2.0** | [ThinkOffApp/TensorFold, `phone-preview` branch](https://github.com/ThinkOffApp/TensorFold/tree/phone-preview), a fork of [ashhart/TensorFold](https://github.com/ashhart/TensorFold). Its licence and notices are copied in [`Resources/Acknowledgements/`](Resources/Acknowledgements) and shown in the app |
| **The model** (`Qwen4-35B-A3B-NVFP4`) | Apache License 2.0, by its authors | [Hugging Face](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4), downloaded separately, never stored here |
| **Names and logos** | Not licensed | See below |

The app code in this repository (everything under `Sources/` and `scripts/`, and the project files) is licensed under the
GNU Affero General Public License, version 3 only (AGPL-3.0-only). See `LICENSE`.

Copyright (C) 2026 ThinkOff.

Not covered by that licence:

- **The TensorFold engine.** The app links the engine as prebuilt static libraries (`vendor/ios`, not stored in this
  repository). The engine is licensed under the Apache License 2.0 by its authors, the TensorFold contributors. We do
  not relicense it: its licence and notices are shipped with the app unchanged.
- **The models.** Each model has its own licence, shown in the app before it is downloaded.
- **Names and logos.** The ThinkOff name and heart logo are not licensed under the AGPL. The TensorFold name and logo
  belong to the TensorFold project. The image files are in the repository so that the app builds. A redistributed or
  modified version must use its own name and artwork.

### Contributions

ThinkOff plans to distribute this app through the Apple App Store, which is only possible for code ThinkOff holds the
rights to. Outside contributions can therefore only be merged from people who have signed a contributor agreement.
That agreement is not set up yet, so pull requests cannot be merged for now. Bug reports and suggestions as issues are
welcome.
