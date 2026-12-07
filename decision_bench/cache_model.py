"""Stage the public base checkpoint on CPU so a GPU never waits for the download."""

from pathlib import Path

import modal

MODEL = "meta-models/Muse-Glimmer-30B"
REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"
METAENCODER = "facebook/meta-encoder-v1"
METAENCODER_REVISION = "7615b21aee6eee8838a4682a6346613f088257a1"
CACHE = "/mnt/decision/hub"
VOLUME = "halo-glimmer-decision-dec2026"
app = modal.App("halo-glimmer-cache")
cache = modal.Volume.from_name(VOLUME, create_if_missing=True)
image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub==0.36.0")


@app.function(image=image, volumes={"/mnt/decision": cache}, timeout=1800, cpu=2, memory=16384)
def stage(metaencoder: bool = False):
    from huggingface_hub import snapshot_download  # noqa: PLC0415 -- installed in the Modal image

    model, revision = (METAENCODER, METAENCODER_REVISION) if metaencoder else (MODEL, REVISION)
    directory = snapshot_download(
        model,
        revision=revision,
        cache_dir=CACHE,
        allow_patterns=["*.safetensors", "*.json", "*.jinja", "*.model", "*.txt", "modeling_metaencoder.py"],
        max_workers=2,
    )
    paths = list(Path(directory).glob("*.safetensors"))
    assert paths, "Missing model shards"
    cache.commit()
    return {"revision": revision, "shards": len(paths), "bytes": sum(p.stat().st_size for p in paths)}


@app.local_entrypoint()
def main(metaencoder: bool = False):
    print(stage.remote(metaencoder))  # noqa: T201
