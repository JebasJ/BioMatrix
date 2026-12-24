"""Deploy BioMatrix on Modal.

With the Modal virtualenv active, run these commands from the repository root:

    modal setup
    modal deploy deploy/modal_app.py

Open the HTTPS URL printed by Modal. Check model readiness at /api/health.
"""

from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
image = modal.Image.from_dockerfile(REPO_ROOT / "Dockerfile", context_dir=REPO_ROOT)

app = modal.App("biomatrix")
discovery_media = modal.Volume.from_name("biomatrix-discovery-media")


@app.function(
    image=image,
    volumes={"/mnt/discovery_media": discovery_media.with_mount_options(read_only=True)},
    env={"BIOMATRIX_MEDIA_ROOT": "/mnt/discovery_media"},
    cpu=2.0,
    memory=8192,
    min_containers=0,
    max_containers=1,
    scaledown_window=300,
    timeout=180,
)
@modal.asgi_app()
def web():
    from src.api import app as fastapi_app

    return fastapi_app
