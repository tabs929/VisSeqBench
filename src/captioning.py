"""Optional automated captioning of montage images via vision-LLM APIs.

This closes the loop so the benchmark is reproducible end-to-end: point it at a
folder of montage PNGs and it queries a model to produce descriptions, writing a
predictions CSV in the same schema the evaluator expects
(``image_name,description``).

It is intentionally dependency-light and provider-agnostic. API keys are read
from the environment; nothing here runs unless you call it explicitly (the
evaluation pipeline itself works purely on the cached CSVs).

Supported providers:
    * ``openai``    - needs ``openai`` package and ``OPENAI_API_KEY``
    * ``anthropic`` - needs ``anthropic`` package and ``ANTHROPIC_API_KEY``
"""

from __future__ import annotations

import base64
import csv
from pathlib import Path
from typing import Dict, List

DEFAULT_PROMPT = (
    "These images are sequential frames sampled from a single short video, "
    "arranged in temporal order. Describe what happens across the sequence: the "
    "people/animals/objects present and the actions they perform, in the order "
    "they occur. Write 3-6 sentences of plain prose."
)


def _encode_image(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("utf-8")


def caption_openai(image_path: Path, model: str, prompt: str) -> str:
    from openai import OpenAI

    client = OpenAI()
    b64 = _encode_image(image_path)
    resp = client.chat.completions.create(
        model=model,
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url",
                 "image_url": {"url": f"data:image/png;base64,{b64}"}},
            ],
        }],
        max_tokens=600,
    )
    return resp.choices[0].message.content.strip()


def caption_anthropic(image_path: Path, model: str, prompt: str) -> str:
    import anthropic

    client = anthropic.Anthropic()
    b64 = _encode_image(image_path)
    resp = client.messages.create(
        model=model,
        max_tokens=600,
        messages=[{
            "role": "user",
            "content": [
                {"type": "image", "source": {"type": "base64",
                 "media_type": "image/png", "data": b64}},
                {"type": "text", "text": prompt},
            ],
        }],
    )
    return "".join(block.text for block in resp.content if block.type == "text").strip()


def caption_folder(
    image_dir: Path,
    out_csv: Path,
    provider: str = "openai",
    model: str = "gpt-4.1",
    prompt: str = DEFAULT_PROMPT,
) -> Dict[str, str]:
    """Caption every PNG in ``image_dir`` and write a predictions CSV."""
    images: List[Path] = sorted(Path(image_dir).glob("*.png"))
    fn = {"openai": caption_openai, "anthropic": caption_anthropic}[provider]

    results: Dict[str, str] = {}
    for img in images:
        try:
            results[img.name] = fn(img, model, prompt)
        except Exception as exc:  # keep going; record the failure
            results[img.name] = f"[ERROR: {exc}]"

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["image_name", "description"])
        for name, desc in results.items():
            writer.writerow([name, desc])
    return results
