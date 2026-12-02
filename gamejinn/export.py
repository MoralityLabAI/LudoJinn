"""Download the frozen GameJinn adapter bundle from Tinker."""

import argparse
import hashlib
import json
import os
import shutil
import urllib.request
from pathlib import Path, PurePosixPath

from . import BASE_MODEL
from .data import TRACKS
from .experiment import digest, store


def file_info(path):
    with path.open("rb") as handle:
        sha = hashlib.file_digest(handle, "sha256").hexdigest()
    return {"bytes": path.stat().st_size, "sha256": sha}


def safe_path(root, name):
    relative = PurePosixPath(name)
    if relative.is_absolute() or not relative.parts or any(
        part in (".", "..") or ":" in part or "\\" in part for part in relative.parts
    ):
        raise ValueError(f"Unsafe adapter path: {name}")
    target = (root / Path(*relative.parts)).resolve()
    if not target.is_relative_to(root.resolve()):
        raise ValueError(f"Adapter path escapes its directory: {name}")
    return target


def download(url, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    part = destination.with_name(destination.name + ".part")
    try:
        with urllib.request.urlopen(url, timeout=300) as source, part.open("wb") as output:
            shutil.copyfileobj(source, output, length=1024 * 1024)
            size = source.headers.get("Content-Length")
            if size is not None and int(size) != output.tell():
                raise ValueError("Incomplete Tinker response")
    except urllib.error.URLError as error:
        raise RuntimeError(f"Tinker checkpoint transfer failed: {type(error).__name__}") from None
    part.replace(destination)


def check_adapter(root):
    from safetensors import safe_open

    config = json.loads((root / "adapter_config.json").read_text(encoding="utf-8"))
    declared_model = config.get("base_model_name_or_path")
    if config["peft_type"].lower() != "lora" or (declared_model and declared_model.split(":")[0] != BASE_MODEL):
        raise ValueError("Export is not a LoRA for Inkling 2 Mini")
    with safe_open(root / "adapter_model.safetensors", framework="numpy") as adapter:
        keys = adapter.keys()
        if not any("lora_A" in key for key in keys) or not any("lora_B" in key for key in keys):
            raise ValueError("Adapter does not contain LoRA factors")
    return {"rank": config["r"], "tensors": len(keys)}


def export_bundle(run, out, *, key_file=None):
    import tinker

    selection = json.loads((run / "selection.json").read_text(encoding="ascii"))
    plan = json.loads((run / "plan.json").read_text(encoding="ascii"))
    if selection["plan_sha256"] != digest(plan):
        raise ValueError("Frozen selection does not match the experiment plan")
    key = Path(key_file).read_text(encoding="utf-8-sig").strip() if key_file else os.getenv("TINKER_API_KEY")
    if not key:
        raise ValueError("Set TINKER_API_KEY or pass --key-file")

    chosen = selection["selected_trained"]
    rest = tinker.RestClient(api_key=key)
    bundle = {"base_model": BASE_MODEL, "selection": selection, "adapters": {}}
    for track in sorted(set(TRACKS.values())):
        receipt = json.loads((run / "checkpoints" / chosen / f"{track}.json").read_text(encoding="ascii"))
        if receipt["sampling"] != selection["sampling"][track]:
            raise ValueError(f"Checkpoint lineage disagrees for {track}")
        run_id = receipt["training"].removeprefix("tinker://").split("/", 1)[0]
        provider_rows = rest.list_checkpoints(run_id).result().checkpoints
        source = next((row for row in provider_rows if row.tinker_path == receipt["training"]), None)
        if not source or not source.base_model or source.base_model.split(":")[0] != BASE_MODEL:
            raise ValueError(f"Tinker did not verify the source base model for {track}")
        folder = out / track
        record = folder / "export.json"
        if record.exists():
            saved = json.loads(record.read_text(encoding="ascii"))
            if saved["training"] != receipt["training"] or any(
                file_info(safe_path(folder, name)) != item for name, item in saved["files"].items()
            ):
                raise ValueError(f"Existing export does not verify for {track}")
            bundle["adapters"][track] = saved
            continue
        service = tinker.ServiceClient(api_key=key)
        status = "errored"
        try:
            trainer = service.create_training_client_from_state(receipt["training"]).result()
            external = trainer.save_weights_external(f"gamejinn-{track}-export", ttl_seconds=3600).result().path
            urls = rest.get_external_weights_urls(external).result().urls
            files = {}
            for name, url in sorted(urls.items()):
                dest = safe_path(folder, name)
                download(url, dest)
                files[name] = file_info(dest)
            adapter = {"training": receipt["training"], "sampling": receipt["sampling"], "base_model": source.base_model,
                       "files": files, **check_adapter(folder)}
            store(record, adapter)
            bundle["adapters"][track] = adapter
            rest.delete_checkpoint_from_tinker_path(external).result()
            print(f"Verified local {track} LoRA", flush=True)
            status = "success"
        finally:
            service.close(status).result()
    store(out / "manifest.json", bundle)
    return bundle


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--key-file")
    args = parser.parse_args()
    export_bundle(args.run, args.out, key_file=args.key_file)


if __name__ == "__main__":
    main()
