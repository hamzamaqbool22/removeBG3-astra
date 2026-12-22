# Vehicle Studio on Vast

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
    curl -fsS -F image=@images/back.png -F premium=true http://127.0.0.1:8000/v1/images

Upload a real photo first. Add the bearer header if configured. The JSON contains
relative image URLs. Jobs live under outputs/api. Check flux, gps, own and the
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
Defaults use U2Net for both masks, Flux CPU master weights and zero-geometry GPS.
Override ORIGINAL_MODEL and GENERATED_MODEL through template environment variables.
