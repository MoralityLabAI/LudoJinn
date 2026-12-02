"""Inkling 2 Mini sampling and supervised LoRA training through Tinker."""

import json
import os
from pathlib import Path
from threading import Lock

from . import BASE_MODEL
from .inkling_tokenizer import InklingTokenizer


class CheckpointStorageFull(RuntimeError):
    """The provider rejects training because the checkpoint quota is full."""


class TinkerBackend:
    def __init__(self, key_file=None, *, effort=0.2, renderer="tml"):
        import tinker

        key = Path(key_file).read_text(encoding="utf-8-sig").strip() if key_file else os.getenv("TINKER_API_KEY")
        if not key:
            raise ValueError("Set TINKER_API_KEY or pass the path to your Tinker key with --key-file")
        self.sdk = tinker
        self.client = tinker.ServiceClient(api_key=key)
        self.effort = effort
        self.samplers = {}
        self.sampler_lock = Lock()
        self.official_tokenizer = InklingTokenizer(tinker, effort) if renderer == "hf" else None
        if self.official_tokenizer is None:
            from tinker_cookbook.renderers import TrainOnWhat, get_renderer
            from tinker_cookbook.renderers.base import get_text_content
            from tinker_cookbook.supervised.common import datum_from_model_input_weights
            from tinker_cookbook.tokenizer_utils import get_tokenizer

            self.renderer = get_renderer("tml_v0", get_tokenizer(BASE_MODEL), model_name=BASE_MODEL)
            self.datum = datum_from_model_input_weights
            self.assistant_loss = TrainOnWhat.ALL_ASSISTANT_MESSAGES
            self.text = get_text_content

    def sample(self, checkpoint, messages, *, max_tokens=600):
        with self.sampler_lock:
            if checkpoint not in self.samplers:
                kwargs = {"model_path": checkpoint} if checkpoint else {"base_model": BASE_MODEL}
                self.samplers[checkpoint] = self.client.create_sampling_client(**kwargs).result()
        tokenizer = self.official_tokenizer
        prompt = tokenizer.sample_prompt(messages) if tokenizer else self.renderer.build_generation_prompt(
            messages, effort=self.effort,
        )
        params = self.sdk.SamplingParams(
            max_tokens=max_tokens, temperature=0,
            stop=tokenizer.stop() if tokenizer else self.renderer.get_stop_sequences(),
        )
        sequence = self.samplers[checkpoint].sample(prompt, 1, params).result().sequences[0]
        if tokenizer:
            text = tokenizer.decode(sequence.tokens)
        else:
            message, _ = self.renderer.parse_response(sequence.tokens)
            text = self.text(message)
            if text.startswith("<|message_model|>"):
                text = ""
        return {"text": text, "generated_tokens": len(sequence.tokens)}

    def encode(self, messages, target):
        if self.official_tokenizer:
            return self.official_tokenizer.encode(messages, target)
        conversation = messages + [{"role": "assistant", "content": json.dumps(target)}]
        model_input, weights = self.renderer.build_supervised_example(
            conversation, self.assistant_loss, effort=self.effort,
        )
        if model_input.length > 4096:
            raise ValueError("An SFT row exceeds the 4096-token training contract")
        return self.datum(model_input, weights, reduction="mean")

    def train(self, rows, *, rank, learning_rate, batch_size, seed, name, parent=None):
        examples = [self.encode(messages, target) for messages, target in rows]
        try:
            if parent:
                trainer = self.client.create_training_client_from_state_with_optimizer(parent).result()
            else:
                trainer = self.client.create_lora_training_client(base_model=BASE_MODEL, rank=rank, seed=seed).result()
        except self.sdk.BillingError as error:
            if "checkpoint storage limit" in str(error).lower():
                raise CheckpointStorageFull("Tinker checkpoint storage is full. "
                                            "Free checkpoint space or use a key with available storage.") from error
            raise
        losses = []
        for start in range(0, len(examples), batch_size):
            batch = examples[start:start + batch_size]
            forward = trainer.forward_backward(batch, "cross_entropy")
            step = trainer.optim_step(self.sdk.AdamParams(learning_rate=learning_rate))
            losses.append(forward.result().metrics)
            step.result()
        return {
            "training": trainer.save_state(name).result().path,
            "sampling": trainer.save_weights_for_sampler(name).result().path,
            "metrics": losses,
        }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--key-file")
    parser.add_argument("--renderer", choices=("tml", "hf"), default="tml")
    args = parser.parse_args()
    backend = TinkerBackend(args.key_file, renderer=args.renderer)
    probe = backend.encode([{"role": "user", "content": "Reply with the word ready."}], {"status": "ready"})
    print(f"Rendered {probe.model_input.length} supervised tokens")
    result = backend.sample(None, [{"role": "user", "content": "Reply with the word ready."}])
    print(result)
