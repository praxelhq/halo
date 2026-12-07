"""Stage the public base checkpoint on CPU so a GPU never waits for the download."""

from pathlib import Path

import modal

MODEL = "meta-models/Muse-Glimmer-30B"
REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"
CACHE = "/mnt/decision/hub"
VOLUME = "halo-glimmer-decision-dec2026"
app = modal.App("halo-glimmer-cache")
cache = modal.Volume.from_name(VOLUME, create_if_missing=True)
image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub==0.36.0")


@app.function(image=image, volumes={"/mnt/decision": cache}, timeout=1800, cpu=2, memory=4096)
def stage():
    from huggingface_hub import snapshot_download  # noqa: PLC0415 -- installed in the Modal image

    directory = snapshot_download(
        MODEL,
        revision=REVISION,
        cache_dir=CACHE,
        allow_patterns=["*.safetensors", "*.json", "*.jinja", "*.model", "*.txt"],
        max_workers=5,
    )
    paths = list(Path(directory).glob("*.safetensors"))
    assert paths, "Missing model shards"
    cache.commit()
    return {"revision": REVISION, "shards": len(paths), "bytes": sum(p.stat().st_size for p in paths)}


@app.local_entrypoint()
def main():
    print(stage.remote())  # noqa: T201
