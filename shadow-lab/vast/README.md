# Vehicle Studio on Vast

## Test the eight tracked images on an existing installation

After pushing the branch, run these commands in the Vast terminal with the old service stopped.

    cd /workspace/removeBG3-astra
    git switch codex/vast-service
    git pull --ff-only origin codex/vast-service
    bash shadow-lab/vast/test-startup.sh --eight-views --premium --ai-shadows

The first BiRefNet run downloads its weights if uncached. The terminal timing
report lists each model separately. Restart a running service after changing its
model settings. To test the previous standalone configuration explicitly, pass
`--original-seg-model u2net`.

The command checks the exact eight names in images/ and ignores extra photos.
All variants share a background and two FLUX calls per fresh photo. The raw
`flux.png` reference may change the vehicle. Each shadow output restores and
checks every nonzero pixel of the original mask against the decoded original.
Inspect masks for missing parts. Use `--keep-stages` for diagnostic files.

| Terminal | Multipart field | File | API key under images | Shadow |
| --- | --- | --- | --- | --- |
| Default | Omit both flags | final.png | final | Own source/contact algorithm |
| --premium | premium=true | premium.png | premium | Method A extraction |
| --ai-shadows | ai_shadows=true | ai-shadow.png | ai_shadows | CarShadowNet v1 |

Both flags add outputs independently. The AI flag loads the CPU model once per
batch or API request, downloading verified files to `.cache/carshadow` on first
use. Method B remains available via `--shadow-method direct` for CLI experiments.

Check `outputs/flux-gps/<timestamp>/comparison.jpg` after a successful eight-view
batch. Each run includes `timings.txt` and `timings.csv`. The CSV reports
`shadow_seconds`, `premium_seconds`, `ai_shadows_seconds` and combined
`save_seconds`. Batch averages include startup costs. Model loading and individual
save times are in `summary.json`.

Delete no caches when updating. For a fresh terminal-only installation run
bash shadow-lab/flux_gps/setup.sh before the first test.

## Try FLUX 3 Image Klein 5.6B from the terminal

`--Flux5` selects [Black Forest Labs' distilled FLUX 3 Image Klein](https://huggingface.co/black-forest-labs/flux-3-image-klein)
for the scene and the empty background. The CLI without the flag and the API
continue to use FLUX.2 Klein 4B. Both models use the existing segmentation,
original-pixel checks and shadow options.

Open the model page, review the FLUX Kommunity License and accept the access
conditions with your Hugging Face account. Use a [read token](https://huggingface.co/settings/tokens)
with permission to download the gated model. On a Vast instance with the
usual 4B setup, run the following once from the repository root.

    bash shadow-lab/flux_gps/setup-flux5.sh

Setup uses your existing Hugging Face login or `HF_TOKEN`. If neither is set,
paste the token at the hidden terminal prompt. The script verifies access
before installing the optional environment. Allow space for about 20 GB of
weights plus a separate PyTorch environment in `.cache/flux5/`. The flag
works without ComfyUI or a hosted inference service.

Compare the same photo with both models, then try all eight views.

    bash shadow-lab/vast/test-startup.sh --limit 1 --seed 42
    bash shadow-lab/vast/test-startup.sh --Flux5 --limit 1 --seed 42
    bash shadow-lab/vast/test-startup.sh --Flux5 --eight-views --premium

Each command prints a new output directory. Compare `final.png` and
`flux.png` in the two first-photo folders. Check `timings.txt` for elapsed
time and `flux-startup.json` for the exact model and revision.

The optional worker loads once per batch, uses automatic CPU offload and
runs 16 steps per edit. It runs separately even when the 4B service is
active. The 4B service can reuse a warm model and takes four steps per
edit, so compare model load time and the two edit times separately.
The optional worker builds full scene captions from the background
description instead of loading the separate 9B prompt expander.
Use `--prompt` to specify a background. Omit `--reuse-run` when switching
models since that option skips both edits.

## Try scene-guided shadows

For a single opt-in batch from the repository root, run

    VEHICLE_SCENE_SHADOWS=1 bash shadow-lab/vast/test-startup.sh --eight-views --premium

This changes the own renderer for `final.png` only. It estimates the cast
outline, intensity and one tint from visible pavement in the existing FLUX
scene and empty background. It reconstructs shadow under the original tires
and darkens only the empty background. It requires no additional model or
FLUX call. `--premium` still adds the separate Method A result.

The renderer looks for tire contact along the original lower outline.
It checks for light under high chassis and lets faint shadows soften farther
from the car. It restores every original pixel with nonzero mask alpha and
checks the saved PNG. This preserves dealer graphics on the vehicle too.
If a tire or mirror is missing from the original mask, inspect the cutout
before adjusting the shadow.

If alignment or ground evidence is insufficient, it falls back to the
guarded source/contact algorithm. Check `own_mode` and `scene_shadow.reason`
in each case in `summary.json`. An accepted estimate still needs visual
review. Check clipped tires, mask edges, reflections and any objects left
in the generated background. The pixel check covers only the mask.

Omit the environment variable to use the existing default. To test only
the guarded source version, use `VEHICLE_GUARDED_SHADOWS=1` instead.
The scene option takes precedence if both are set. These are process
settings. They add no request fields and do not change a running API from
a separate terminal.

## Choose a background

Describe the surroundings, floor and lighting. One prompt applies to the whole batch.
Each view gets its own generated scene. Omit the prompt or leave it blank for the
usual outdoor dealership lot. The older --scene flag is also supported.

    bash shadow-lab/vast/test-startup.sh --limit 1 --premium --prompt "Airy showroom, matte gray concrete floor, tall windows, soft daylight"
    bash shadow-lab/vast/test-startup.sh --eight-views --premium --prompt "Coastal overlook, level asphalt, ocean in the distance, morning light"

Use a fresh run for new prompts. --reuse-run reuses previously generated scenes.
The chosen description is saved in manifest.json under scene. The two full FLUX
instructions are in diagnostics/<photo>/flux-prompts.json for compact runs.

When the local API is running, send the prompt as an optional multipart field
(up to 4096 characters). Use --form-string to pass the description literally.

    curl -fsS -F image=@images/front.png -F premium=true -F ai_shadows=true \
      --form-string "prompt=Airy showroom, matte gray concrete floor, soft daylight" \
      http://127.0.0.1:8000/v1/images

## Optional automatic service startup

Use the custom Bash On-start field in an SSH/Jupyter PyTorch template with GPU
access, Git, Python 3.11 or 3.12 with venv, 64 GB RAM and 120 GB disk.
Keep any template-provided initialization needed for SSH/Jupyter. Replace the
old app launch with the contents of onstart.sh. Do not run the old main:app
or deploy/start-vast.sh alongside this service. Use one GPU per instance.
The template clones the public codex/vast-service branch and fast-forwards
on subsequent starts. It preserves the checkout and .cache on restart.
A failed fetch uses the installed checkout. A conflicting merge stops startup.
Do not store private changes in this managed checkout.

By default the API is local only. Use authenticated SSH forwarding for tests.
For a trusted reverse proxy on another host, set VEHICLE_HOST=0.0.0.0,
VEHICLE_PORT=8000 and VEHICLE_API_KEY to a random secret of at least 32
characters in the instance environment. Configure port mapping before renting.
Use a TLS gateway or private tunnel. Never embed the key in frontend JavaScript.
Send Authorization: Bearer <key> on POST and image GET requests when configured.
The calling server must enforce premium entitlement. No account billing is included.

## First check

    tail -f /workspace/vehicle-startup.log

Wait for VEHICLE API READY. Stop following the log with Ctrl+C.

    cd /workspace/removeBG3-astra
    curl -fsS http://127.0.0.1:8000/health
    curl -fsS -F image=@images/back.png -F premium=true -F ai_shadows=true http://127.0.0.1:8000/v1/images

Upload a real photo first. Add the bearer header if configured. The JSON contains
relative image URLs. Jobs live under outputs/api. Check flux, final, premium, ai_shadows and the
clean background visually. Health confirms service startup, not a GPU quality test.
Only one API job runs at a time. A second request gets HTTP 429. For CLI testing
when idle, use bash shadow-lab/vast/test-startup.sh --limit 1 --premium.
Avoid concurrent CLI/API jobs. Monitor storage, as results are retained locally.

## Updates

Push reviewed changes to codex/vast-service, then restart the instance.
For a manual restart without reboot, when the API is idle, stop the supervisor
with kill -TERM after checking its PID in .cache/vehicle-supervisor.pid.
Wait for it to exit, then run bash shadow-lab/vast/onstart.sh. The script
backgrounds the launcher. Logs append to /workspace/vehicle-startup.log.
If model setup fails, correct the error and rerun the same script. To force a
setup refresh, remove only .cache/vehicle-install while stopped. No ZIP needed.
Defaults use BiRefNet General for the original photo and U2Net for the generated scene, Flux CPU master weights and CPU source/contact shadows. Use `--shadow-method direct` for direct pavement. The API returns `images.final` instead of `images.gps`. The historic .venv-gps folder now hosts segmentation and CPU processing.
Override ORIGINAL_MODEL and GENERATED_MODEL through template environment variables.

## Terminal-only test

From the repository root run `bash shadow-lab/vast/test-startup.sh --limit 1 --premium`.
With dependencies installed and the service stopped, this runs a standalone CUDA
batch using BiRefNet General for the original photo and U2Net for the generated scene. A running supervisor uses the resident models.
No external host or API key is needed. If setup holds the lock, inspect the
reported processes before retrying. Do not delete the lock file.

Vast checks segmentation on CUDA during startup. Run the pipeline unit tests
separately with `.venv-gps/bin/python -m unittest discover -v -s shadow-lab/flux_gps -p 'test_*.py'`.
