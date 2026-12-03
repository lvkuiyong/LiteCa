# SPDX-FileCopyrightText: 2026 Mian-Heng Shan
# SPDX-License-Identifier: Apache-2.0
#
# Original method: LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration
# Repository: https://github.com/samynhn/LiteCa

"""Encode every prompt, diffuse all latents, then decode the batch."""

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import torch

from inference import (
    Settings,
    add_arguments,
    atomic_output,
    cache_patch,
    decode,
    diffuse,
    encode,
    encode_negative,
    load_stage,
    save_image_or_video,
    settings_from_args,
)
from liteca.forecasters.registry import canonical_forecast


@dataclass(frozen=True)
class Job:
    index: int
    prompt: str
    seed: int

    @property
    def stem(self) -> str:
        return f"{self.index:03d}_seed_{self.seed:010d}"


def read_jobs(path: Path, base_seed: int) -> list[Job]:
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
    elif path.suffix.lower() == ".json":
        rows = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(rows, list):
            raise ValueError("prompt JSON must contain an array")
    else:
        rows = [
            line
            for line in path.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()
        ]

    jobs = []
    indices = set()
    for index, row in enumerate(rows):
        if isinstance(row, str):
            row = {"prompt": row}
        if not isinstance(row, dict):
            raise ValueError(f"invalid prompt record at row {index + 1}")
        prompt = row.get("prompt") or row.get("Prompts")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"missing prompt at row {index + 1}")
        raw_index = row.get("index", index)
        if isinstance(raw_index, bool) or not isinstance(raw_index, (str, int)):
            raise ValueError(f"invalid index at row {index + 1}")
        index = int(raw_index) if raw_index != "" else index
        seed = base_seed + index
        if index < 0 or index in indices or seed >= 2**64:
            raise ValueError(f"duplicate or out-of-range prompt index {index}")
        indices.add(index)
        jobs.append(Job(index, prompt.strip(), seed))
    if not jobs:
        raise ValueError("no prompts found")
    return jobs


def save_tensor(path: Path, value) -> None:
    with atomic_output(path, overwrite=False) as temporary:
        torch.save(value, temporary)


def read_tensor(path: Path):
    return torch.load(path, map_location="cpu", weights_only=True)


def encode_all(settings: Settings, jobs: list[Job], output: Path) -> None:
    folder = output / "embeddings"
    pending = [job for job in jobs if not (folder / f"{job.stem}.pt").is_file()]
    negative = folder / "negative.pt"
    need_negative = (
        settings.preset.negative_prompt is not None and not negative.is_file()
    )
    if not pending and not need_negative:
        return
    with load_stage(settings, "encode") as pipe:
        if need_negative:
            save_tensor(negative, encode_negative(pipe, settings))
        for job in pending:
            save_tensor(folder / f"{job.stem}.pt", encode(pipe, settings, job.prompt))
            print(f"  encoded {job.stem}", flush=True)


def diffuse_all(settings: Settings, jobs: list[Job], output: Path) -> None:
    folder = output / "latents"
    embeddings = output / "embeddings"
    pending = [job for job in jobs if not (folder / f"{job.stem}.pt").is_file()]
    if not pending:
        return
    negative = (
        read_tensor(embeddings / "negative.pt")
        if settings.preset.negative_prompt is not None
        else {}
    )
    with load_stage(settings, "diffusion") as pipe, cache_patch(pipe, settings):
        for job in pending:
            features = read_tensor(embeddings / f"{job.stem}.pt") | negative
            latent = diffuse(pipe, settings, features, job.seed)
            save_tensor(folder / f"{job.stem}.pt", latent)
            print(f"  diffused {job.stem}", flush=True)


def decode_all(settings: Settings, jobs: list[Job], output: Path) -> None:
    folder = output / ("images" if settings.frames is None else "videos")
    pending = [
        job
        for job in jobs
        if not (folder / f"{job.stem}{settings.extension}").is_file()
    ]
    if not pending:
        return
    with load_stage(settings, "decode") as pipe:
        for job in pending:
            latent = read_tensor(output / "latents" / f"{job.stem}.pt")
            result = decode(pipe, settings, latent)
            save_image_or_video(
                folder / f"{job.stem}{settings.extension}",
                result,
                settings,
                overwrite=False,
            )
            print(f"  decoded {job.stem}", flush=True)


STAGES = {"encode": encode_all, "diffusion": diffuse_all, "decode": decode_all}


def software_versions() -> dict[str, str]:
    versions = {"torch": str(torch.__version__)}
    for package in ("diffusers", "transformers"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            continue
    return versions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    parser.add_argument("--prompts", required=True, type=Path, help="TXT, CSV, or JSON")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--stage", choices=("all", *STAGES), default="all")
    args = parser.parse_args()
    try:
        settings = settings_from_args(args)
        jobs = read_jobs(args.prompts, settings.seed)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "manifest.json"
    metadata = {
        "settings": asdict(settings),
        "preset": asdict(settings.preset),
        "jobs": [asdict(job) for job in jobs],
        "software": software_versions(),
    }
    # CPU residency affects execution, not which artifacts belong to the run.
    for key in ("cpu_offload", "local_files_only"):
        metadata["settings"].pop(key)
    serialized = json.dumps(metadata, indent=2, ensure_ascii=False) + "\n"
    if not manifest.exists():
        if args.stage not in ("all", "encode") or any(output.iterdir()):
            parser.error("start with encode or all and an empty output directory")
        with atomic_output(manifest, overwrite=False) as temporary:
            temporary.write_text(serialized, encoding="utf-8")
    recorded = json.loads(manifest.read_text(encoding="utf-8"))
    recorded_settings = recorded["settings"]
    # Runs created before checkpoint precision used the formal preset by default.
    recorded_settings.setdefault("formal_precision", recorded_settings["dtype"] is None)
    recorded_liteca = recorded_settings["liteca"]
    if recorded_liteca is not None:
        recorded_liteca.setdefault("cache_precision", "reference")
        recorded_liteca.setdefault("stream_ranks", [])
        recorded_liteca.setdefault("basis_scope", "shared")
        recorded_liteca["forecast"] = canonical_forecast(recorded_liteca["forecast"])
    if recorded != json.loads(serialized):
        parser.error("output directory already contains a different run")

    stages = STAGES if args.stage == "all" else (args.stage,)
    for stage in stages:
        print(f"{stage}: {len(jobs)} prompts", flush=True)
        STAGES[stage](settings, jobs, output)
    print(output)


if __name__ == "__main__":
    main()
