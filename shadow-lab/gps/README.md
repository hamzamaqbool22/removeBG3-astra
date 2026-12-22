# GPSDiffusion shadow stage

The Flux pipeline prepares the composite, vehicle mask and generated background.
See flux_gps/START-HERE.txt for installation and commands. GPS uses zero geometry
by default because filled conditioning produced orange rectangles in earlier tests.
The learned option remains available in infer.py for diagnostic comparisons.

## What differs from the upstream evaluation script

- Explicit one-image input, no dataset or ground-truth images required.
- Letterbox to 512 without stretching; keep full-size car and background.
- One candidate by default; explicit seed/step controls.
- Native PyTorch attention; no xformers/MMDetection dependency.
- All networks in evaluation mode; text encoders released before ControlNet loading.
- VAE stays float32 to avoid half-precision overflow. Diffusion uses float16.
- Decode bounding-box geometry into the actual mask, avoiding the upstream temporary
  `astype` array fill and tensor-swap aliasing. No random box perturbation.
- Calculate centroid conditioning once; don't accumulate it over diffusion steps.
- Preserve the released adapter's four-token attention setting for compatibility.
- Keep diffusion, geometry and postprocessing networks loaded across images in the GPU batch.
- Transfer only neutral shadow darkening onto the original background. This transfer
  is **our experimental integration**, not an official GPS quality claim. It can
  under-represent coloured shadows and can still produce bad shadow shapes.
- Opaque vehicle pixels are unchanged from the prepared composite. Soft edges retain
  the original car contribution while the background contribution is darkened.

## Sources and model provenance

- [BCMI source](https://github.com/bcmi/GPSDiffusion-Object-Shadow-Generation-SDXL),
  pinned to `1b6879642d8eecc079dd32c94eadf32545788c34` (MIT; see downloaded LICENSE).
- [SDXL checkpoint mirror](https://huggingface.co/GrigoriiU/GPSDiffusion-SDXL),
  pinned to `41cfe67d120021339fef39092dae235e792eb722`.
  This is a **community re-upload**, linked in [upstream issue #31](https://github.com/bcmi/GPSDiffusion-Object-Shadow-Generation-SDXL/issues/31),
  not an author-controlled Hugging Face release. SHA256 verifies the pinned mirror
  archive, not equivalence to the original Baidu archive. The mirror contains legacy
  PyTorch files and a centroid pickle; do not substitute arbitrary untrusted files.
- [SDXL base](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0), pinned
  to `462165984030d82259a11f4367a4eed129e94a7b`, separate Open RAIL++ terms.

No commercial licence clearance is implied by this test setup.

## Local checks (no GPU/models needed)

```bash
.venv-gps/bin/python shadow-lab/gps/test_imaging.py
```

