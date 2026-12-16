# Fish Talk

**Built with Fish Audio**

Private source snapshot of the Fish Talk web interface and its local voice runtime integration. The original HTML, CSS, JavaScript, animated orb, audio worklet, icons and self-hosted fonts live in `static/`. No frontend build is required. The Python server accepts voice and text, streams replies and audio to the browser and coordinates playback, turn detection and optional web search.

## Preview the design

From the root of a fresh checkout, serve a temporary copy of just the UI on loopback.

```sh
preview=$(mktemp -d)
cp -R static "$preview/static"
cp static/index.html "$preview/index.html"
python3 -m http.server 8000 --bind 127.0.0.1 --directory "$preview"
```

Open [the local preview](http://127.0.0.1:8000/). The disconnected status is expected. For an interactive offline check, install Playwright Core with compatible Chromium and WebKit builds. Set `CHROMIUM_PATH` and `WEBKIT_PATH` if the browsers live outside Playwright’s cache. Run `node tests/audio-progress.cjs`. The test simulates mobile playback and WebSocket events without a real microphone, model or server.

## Restore the voice application

This is a source backup. The original runtime used Linux on ARM64 with CUDA. A live restore needs separately provisioned dependencies, weights, storage and local settings. Check the upstream terms before obtaining any models.

1. Use `~/projects/fish-chat` for the supplied systemd user unit, or adjust all the unit paths together. Run these commands from the checkout with a Python 3.11 or newer installation with compatible wheels.

```sh
mkdir -p lib models
python3 -m venv venv
venv/bin/python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r ops/requirements-cpu.txt -r ops/requirements-voices.txt
venv/bin/python -m unittest discover -s tests -v
```

2. Build [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/d7bd3bfcad3e29c7e49fd26f38c79ee3e9a3fd6b) with shared libraries and CUDA at the linked commit. Stage its shared libraries, `llama-quantize`, `convert_hf_to_gguf.py`, converter support modules and Python `gguf` package under `lib/`. Point `LLAMA_SOURCE` to the matching source checkout and run `bash ops/compile.sh` to build the local C++ bridge. Keep the service’s PyTorch 2.9.0+cu130 and matching NVIDIA dependencies isolated in `cuda-lib/`. The conversion environment uses CPU PyTorch.
3. Provision the licensed assets separately. `venv/bin/python ops/fetch.py` downloads and verifies the pinned Fish checkpoints. `venv/bin/python ops/convert.py` creates the Q8_0 language model. Keep space for the original downloads, about 70 GB of intermediate files and about 38 GB of quantized output. Run `venv/bin/python ops/download_voices.py` for Piper and `venv/bin/python ops/download_kokoro.py` for Kokoro. The live service loads local files.
4. Create a fresh private `.env` (mode 600). Leave `SPARK_IP`, `PHONE_IP`, `RELAY_HOST` and `LOGIN_HASH` unset for loopback only. Review `ops/fish-chat.service` before installing it as a user unit. After startup, inspect [health](http://127.0.0.1:18908/health) and open [Fish Talk](http://127.0.0.1:18908/). Reserve `tests/check_live.py` for an intentionally provisioned live server.
5. For an optional private phone relay, configure trusted Tailscale Serve and SSH, set the matching `RELAY_HOST` including port and the SHA-256 digest of the exact authenticated login as `LOGIN_HASH` in the server environment. Set `FISH_SSH_HOST` to a local SSH alias on the Mac before invoking `ops/phone-relay.sh up`. Keep all identifiers and keys outside Git. Never expose this application directly to the public internet.

Automatic web search can send queries to external providers. Turn it off in Settings before private use. The optional `ops/start-search.sh` starts a pinned SearXNG container. Tavily settings require a trusted authenticated relay and fresh private credentials.

## Sources and scope

- [Fish Thinker](https://huggingface.co/fishaudio/realtime1-mini-thinker/tree/ef956067ef3ec89fc59d9391719b5472854d8a59) and [Fish automatic turn detection](https://huggingface.co/fishaudio/realtime1-mini-atd/tree/86d58f08907d3c9f304eff936109f586516fb2d2) revisions are pinned in `ops/fetch.py`. Fish materials retain their [community license](licenses/Fish-Audio-Community-1.1.txt) and [notice](NOTICE).
- Implementation references include [Fish Realtime](https://github.com/fishaudio/fish-realtime/tree/77c02fe7700a3cb8cfcd1a04fc7c3d2ada083429/realtime) and [vLLM-Omni’s audio encoder](https://github.com/vllm-project/vllm-omni/pull/12270).
- [Piper](https://huggingface.co/rhasspy/piper-voices/tree/58a8b9408e89ae616f72cdef2df05ebce43aa58d) and [Kokoro ONNX](https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.0) have separate terms. Consult the individual voice cards. The included [Geist fonts](static/Geist-LICENSE.txt) are under the SIL Open Font License.
- Deployment identities and example addresses were sanitized. A machine-specific download job helper was omitted. Use the fetch and conversion scripts above. The snapshot excludes upstream source trees, model weights, compiled runtime binaries, recordings, chat history, credentials, generated reports, local configuration and caches. Recreate those dependencies separately. Keep this repository private.
