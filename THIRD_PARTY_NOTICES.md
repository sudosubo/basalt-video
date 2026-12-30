# Third-Party Notices

## Upstream Engine: Basalt (`jesdga95/basalt`)

- **Repository:** https://github.com/jesdga95/basalt
- **Base Commit SHA:** `3e8961f41db3afdb58dbabb6a46c82678f37f256`
- **License:** MIT License (see [`LICENSE`](LICENSE))
- **Bundled Third-Party Components:** See [`THIRD_PARTY_LICENSES`](THIRD_PARTY_LICENSES) for all notices inherited from upstream Basalt (including Strata, Project Maya, Infernix, NInfer, llama.cpp/ggml, stb_image, etc.).

## External Mathematical Specification: MAGI-2 (`SandAI-org/MAGI-2`)

- **Reference Specification:** https://github.com/SandAI-org/MAGI-2 (commit `7d76568cc97cae2c9788b4173a9a31cbf7e2f91c`)
- **Clean-Room Isolation:** `basalt-video` contains no source files, model weights, or binary artifacts copied from `SandAI-org/MAGI-2` or `mesmertech/MAGI-2-NVFP4`. The MAGI-2 architecture, tensor schemas, and diffusion math are implemented independently in C++/CUDA from first principles and verified numerically against external reference outputs.
- **Weight Licensing Notice:** Users who separately obtain MAGI-2 weights or derivative checkpoints (`sand-ai/MAGI-2`, `mesmertech/MAGI-2-NVFP4`, or community LoRAs) are bound by the **MAGI Model Community License Agreement v1.0** (Copyright © 2026 SANDAI PTE. LIMITED, non-commercial use restrictions unless separately licensed by Sand AI).
