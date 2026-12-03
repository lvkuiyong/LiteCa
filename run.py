# SPDX-FileCopyrightText: 2026 Mian-Heng Shan
# SPDX-License-Identifier: Apache-2.0
#
# Original method: LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration
# Repository: https://github.com/samynhn/LiteCa

"""Run one prompt with a supported LiteCa model.

Examples:
  python run.py --model flux --prompt 'A cute kitten in a cap labeled "LiteCa" with a vintage camera around its neck.'
  python run.py --model qwen_image --prompt 'A cute kitten in a cap labeled "LiteCa" with a vintage camera around its neck.'
  python run.py --model wan --prompt "Ocean waves at sunset."
  python run.py --model hunyuan_video --prompt "Ocean waves at sunset."
"""

import argparse
from pathlib import Path

from inference import (
    add_arguments,
    cache_patch,
    decode,
    diffuse,
    encode,
    encode_negative,
    load_stage,
    save_image_or_video,
    settings_from_args,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_arguments(parser)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        settings = settings_from_args(args)
    except ValueError as error:
        parser.error(str(error))
    output = args.output or Path(f"{settings.model}{settings.extension}")
    if output.suffix.lower() != settings.extension:
        parser.error(f"--output must end in {settings.extension}")
    if not args.prompt.strip():
        parser.error("--prompt cannot be empty")

    with load_stage(settings, "encode") as pipe:
        features = encode(pipe, settings, args.prompt) | encode_negative(pipe, settings)
    del pipe
    with load_stage(settings, "diffusion") as pipe, cache_patch(pipe, settings):
        latent = diffuse(pipe, settings, features, settings.seed)
    del pipe
    with load_stage(settings, "decode") as pipe:
        result = decode(pipe, settings, latent)
        save_image_or_video(output, result, settings)
    print(output)


if __name__ == "__main__":
    main()
