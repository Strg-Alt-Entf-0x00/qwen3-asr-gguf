# Third-party notices

Original project-specific contributions are licensed under the PolyForm
Noncommercial License 1.0.0 in the root `LICENSE`. That license does not
replace the terms of third-party dependencies or model weights described
below.

## Runtime and build dependencies

- GGML is pinned to commit `1b7fc2e968acd728a254926a97e673ce375e0942`
  (v1.3.0) and is licensed under MIT; its complete license text is included
  below.
- The Python model downloader uses `huggingface_hub` to retrieve official
  source checkpoints; its dependency constraints are in
  `tools-py/qwen3_asr_models_downloader/requirements.txt`.
- The Python model converter uses `gguf`, NumPy, Safetensors, PyTorch, and
  tqdm; its dependency constraints are in
  `tools-py/qwen3_asr_models_converter/requirements.txt`.
- Windows CUDA packages include the CUDA BLAS runtime DLLs resolved from the
  build toolkit; the matching NVIDIA CUDA Toolkit EULA is installed alongside
  them in `share/qwen3-asr/third-party/NVIDIA-CUDA-EULA.txt`.

## Included MIT license texts

### qwen3-asr.cpp

Portions of the native ASR runtime are derived from
[qwen3-asr.cpp](https://github.com/predict-woo/qwen3-asr.cpp), pinned at commit
`6dcc586e5073fd6e85ee5728e75f0903d6c70c6c`, by Andrew Sangwoo Ye.

MIT License

Copyright (c) 2026 Andrew Sangwoo Ye

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

### GGML

MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## Model files

The downloader fetches source checkpoints from these pinned official Qwen
Hugging Face revisions. The model cards identify the weights as Apache-2.0:

| Model | Repository | Revision |
|---|---|---|
| Qwen3-ASR 0.6B | `Qwen/Qwen3-ASR-0.6B` | `5eb144179a02acc5e5ba31e748d22b0cf3e303b0` |
| Qwen3-ASR 1.7B | `Qwen/Qwen3-ASR-1.7B` | `7278e1e70fe206f11671096ffdd38061171dd6e5` |
| Qwen3-ForcedAligner 0.6B | `Qwen/Qwen3-ForcedAligner-0.6B` | `c7cbfc2048c462b0d63a45797104fc9db3ad62b7` |

Model weights are not included in this repository; follow the upstream model
terms when downloading or redistributing them.
