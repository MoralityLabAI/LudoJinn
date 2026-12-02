"""Render text-only Tinker requests with Inkling 2 Mini's released tokenizer."""

import json

from . import BASE_MODEL


TOKENIZER_REVISION = "ed40e7da625f594fc9c4990f5f66be24873c22d7"
MODEL_TURN = "<|message_model|>"
FINAL_CHANNEL = "<|content_text|>"


def final_text(decoded):
    if FINAL_CHANNEL in decoded:
        decoded = decoded.rsplit(FINAL_CHANNEL, 1)[-1]
    elif not decoded.lstrip().startswith("{"):
        return ""
    return decoded.partition("<|")[0].strip()


class InklingTokenizer:
    def __init__(self, sdk, effort):
        from transformers import AutoTokenizer

        self.sdk = sdk
        self.effort = effort
        self.tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, revision=TOKENIZER_REVISION)

    def tokens(self, messages, *, generation):
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False, reasoning_effort=self.effort,
        )
        if generation:
            text += MODEL_TURN
        return self.tokenizer.encode(text, add_special_tokens=False)

    def sample_prompt(self, messages):
        return self.sdk.ModelInput.from_ints(self.tokens(messages, generation=True))

    def stop(self):
        return [self.tokenizer.eos_token_id]

    def decode(self, tokens):
        return final_text(self.tokenizer.decode(list(tokens), skip_special_tokens=False))

    def encode(self, messages, target):
        prefix = self.tokens(messages, generation=True)
        conversation = messages + [{"role": "assistant", "content": json.dumps(target)}]
        complete = self.tokens(conversation, generation=False)
        size = len(complete)
        if complete[:len(prefix)] != prefix or not 0 < len(prefix) < size <= 4096:
            raise ValueError("Invalid assistant-token boundary in the Inkling training example")
        assistant_tokens = size - len(prefix)
        weights = [0.0] * (len(prefix) - 1) + [1 / assistant_tokens] * assistant_tokens
        return self.sdk.Datum(
            model_input=self.sdk.ModelInput.from_ints(complete[:-1]),
            loss_fn_inputs={
                "target_tokens": self.sdk.TensorData(data=complete[1:], dtype="int64"),
                "weights": self.sdk.TensorData(data=weights, dtype="float32"),
            },
        )
