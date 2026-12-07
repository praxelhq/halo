"""Score a caller-supplied choice menu with Muse Glimmer and an optional Halo LoRA."""

import argparse
import json
import string
import time
from pathlib import Path

import torch
from cases import prompt
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer

DEFAULT_TEMPLATE = (
    Path(__file__).resolve().parents[1] / "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"
)


class GlimmerChoices:
    def __init__(self, checkpoint, adapter=None, template=DEFAULT_TEMPLATE):
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint)
        self.template = Path(template).read_text()
        self.model = AutoModelForImageTextToText.from_pretrained(
            checkpoint, dtype=torch.bfloat16, device_map={"": "cuda"}, attn_implementation="sdpa"
        ).eval()
        if adapter:
            self.model = PeftModel.from_pretrained(self.model, adapter).eval()

    def decide(self, state, question, criteria, temperature=1.0):
        if not isinstance(criteria, dict) or not 2 <= len(criteria) <= 26:
            raise ValueError("Supply a mapping of 2 to 26 options and their definitions")
        if not 0 < temperature < float("inf"):
            raise ValueError("Temperature must be positive and finite")
        if not all(isinstance(s, str) and s.strip() for s in [state, question, *criteria, *criteria.values()]):
            raise ValueError("State, question, option IDs and definitions must be nonempty strings")
        keys = list(criteria)
        text = prompt({"state": state, "question": question, "criteria": criteria}, keys)
        rendered = (
            self.tokenizer.apply_chat_template(
                [{"role": "user", "content": text}],
                chat_template=self.template,
                tokenize=False,
                add_generation_prompt=True,
            )
            + " to=user<|message|>"
        )
        encoded = self.tokenizer(rendered, add_special_tokens=False, return_tensors="pt").to("cuda")
        ids = []
        for letter in string.ascii_uppercase[: len(keys)]:
            single = self.tokenizer.encode(letter, add_special_tokens=False)
            if len(single) != 1 or self.tokenizer.encode(rendered + letter, add_special_tokens=False)[-1] != single[0]:
                raise ValueError(f"Choice {letter} is not a single answer token")
            ids.append(single[0])
        with torch.inference_mode():
            logits = self.model(**encoded, use_cache=False, logits_to_keep=1).logits[0, -1, ids].float()
            probs = dict(zip(keys, (logits / temperature).softmax(dim=-1).cpu().tolist(), strict=True))
        return {"choice": max(probs, key=probs.get), "probs": probs}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--adapter")
    p.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("request", type=Path, help="JSON with state, question, and a criteria object")
    a = p.parse_args()
    request = json.loads(a.request.read_text())
    model = GlimmerChoices(a.checkpoint, a.adapter, a.template)
    start = time.monotonic()
    result = model.decide(request["state"], request["question"], request["criteria"], a.temperature)
    result["seconds"] = time.monotonic() - start
    print(json.dumps(result))  # noqa: T201 -- CLI result
