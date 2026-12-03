"""A shared-weight recursive router and a typed LDT control mesh."""

import hashlib
import json
import re
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from . import GENRE
from .data import TRACKS
from .verify import contract, parse


SKILLS = Path(__file__).parent / "skills"
LABELS = tuple(TRACKS)
FEATURES = 192
HIDDEN = 32
RECURSIONS = 3
MIN_SKILL_CONFIDENCE = 0.55
DEPENDENCIES = {
    "engine_architecture": ("debugging",),
    "performance": ("engine_architecture",),
    "debugging": ("engine_architecture",),
    "art_assets": ("engine_architecture",),
    "character_design": ("art_assets", "game_writing"),
    "game_writing": ("character_design", "game_design_humanities"),
    "game_design_math": ("performance",),
    "game_design_humanities": ("game_writing",),
}


def features(visible):
    text = visible["brief"] + " " + " ".join(visible["output_fields"])
    words = re.findall(r"[a-z0-9]+", text.lower())
    vector = np.zeros(FEATURES)
    for word in words + [f"{a}_{b}" for a, b in zip(words, words[1:])]:
        digest = hashlib.blake2s(word.encode(), digest_size=4).digest()
        vector[int.from_bytes(digest, "big") % FEATURES] += 1 if digest[0] % 2 else -1
    return vector / max(1, np.linalg.norm(vector))


class RecursiveRouter:
    """Refine a latent and route distribution with one shared transition."""

    def __init__(self, weights):
        self.input, self.latent, self.feedback, self.readout = weights

    def passes(self, batch):
        state = np.zeros((len(batch), HIDDEN))
        probs = np.full((len(batch), len(LABELS)), 1 / len(LABELS))
        evidence = batch @ self.input
        for _ in range(RECURSIONS):
            state = np.tanh(evidence + state @ self.latent + probs @ self.feedback)
            logits = state @ self.readout
            numer = np.exp(logits - logits.max(axis=1, keepdims=True))
            probs = numer / numer.sum(axis=1, keepdims=True)
            yield state, probs

    def route(self, visible):
        return [
            {label: float(value) for label, value in zip(LABELS, probs[0])}
            for _, probs in self.passes(features(visible)[None, :])
        ]

    @classmethod
    def fit(cls, cases, seed=42):
        if not cases or any(case.split != "train" for case in cases):
            raise ValueError("Fit the router on the training partition")
        rng = np.random.default_rng(seed)
        weights = [rng.normal(0, 0.1, size) for size in (
            (FEATURES, HIDDEN), (HIDDEN, HIDDEN), (len(LABELS), HIDDEN), (HIDDEN, len(LABELS)),
        )]
        router = cls(weights)
        batch = np.stack([features(c.visible()) for c in cases])
        labels = np.eye(len(LABELS))[[LABELS.index(c.competency) for c in cases]]
        uniform = np.full_like(labels, 1 / len(LABELS))
        zero_state = np.zeros((len(batch), HIDDEN))
        for _ in range(175):
            states = [(zero_state, uniform), *router.passes(batch)]
            grads = [np.zeros_like(w) for w in weights]
            future = np.zeros_like(zero_state)
            feedback_grad = np.zeros_like(labels)
            for time in range(RECURSIONS, 0, -1):
                state, probs = states[time]
                prior, prior_probs = states[time - 1]
                grad = (probs - labels) / (RECURSIONS * len(batch))
                grad += probs * (feedback_grad - (feedback_grad * probs).sum(axis=1, keepdims=True))
                grads[3] += state.T @ grad
                local = (future + grad @ router.readout.T) * (1 - state**2)
                grads[0] += batch.T @ local
                grads[1] += prior.T @ local
                grads[2] += prior_probs.T @ local
                future = local @ router.latent.T
                feedback_grad = local @ router.feedback.T
            for weight, gradient in zip(weights, grads):
                weight -= 0.5 * gradient
        return router

    def save(self, path):
        np.savez_compressed(path, self.input, self.latent, self.feedback, self.readout)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            return cls([data[f"arr_{i}"] for i in range(4)])


@dataclass(frozen=True)
class Unit:
    local_state: str
    dependencies: tuple[str, ...]
    uncertainty: float
    operators: tuple[str, ...]
    cost_estimates: dict
    verification: str
    info_lost: tuple[str, ...]


def prompt(visible, skill=None):
    system = (f"You are GameJinn, working on an {GENRE}. "
              "Produce exactly one JSON object with the requested fields. "
              "Honor supplied inputs and keep text concise.")
    if skill:
        body = (SKILLS / skill / "SKILL.md").read_text(encoding="utf-8").split("---", 2)[2].strip()
        system += "\n\n" + body
    return [{"role": "system", "content": system},
            {"role": "user", "content": json.dumps(visible, ensure_ascii=False)}]


class ControlMesh:
    """Choose a local specialist, reconciliation, or general fallback."""

    def __init__(self, router, calls=2, threshold=MIN_SKILL_CONFIDENCE, allocator=None):
        if calls not in (1, 2) or not 0 < threshold < 1:
            raise ValueError("Invalid call budget or confidence threshold")
        self.router, self.calls, self.threshold = router, calls, threshold
        self.allocator = allocator

    def run(self, visible, backend, checkpoints, token_limit):
        if token_limit < self.calls:
            raise ValueError("Token limit must support at least one token per permitted call")
        fields = visible["output_fields"]
        distribution = self.router.route(visible)
        skill = max(distribution[-1], key=distribution[-1].get)
        confidence = distribution[-1][skill]
        unit = Unit("unverified", DEPENDENCIES[skill], 1 - confidence,
                    ("specialize", "reconcile", "general"), {"specialize": 1, "reconcile": 2, "general": 1},
                    "public JSON object and required fields", ("creative quality needs a review",))
        operation = "specialize" if confidence >= self.threshold else "general"
        track = TRACKS[skill] if operation == "specialize" else None
        allocation = self.allocator.select(distribution[-1], track, checkpoints) if self.allocator else None
        checkpoint = checkpoints.get(track) if allocation is None or allocation["selected"] == track else None
        messages = prompt(visible, skill if track else None)
        allowance = (token_limit * 3 // 4) if self.calls > 1 else token_limit
        first = backend.sample(checkpoint, messages, max_tokens=allowance)
        problem = contract(fields, parse(first["text"]))
        attempts = [first]
        if problem and self.calls > 1:
            dependency = max(unit.dependencies, key=distribution[-1].get)
            revision = prompt(visible, skill)
            revision.append({"role": "user", "content": (
                f"Reconcile the artifact contract before output. {problem} "
                f"Cross-check the {dependency.replace('_', ' ')} constraints already given in the brief."
            )})
            attempts.append(backend.sample(checkpoint, revision,
                                           max_tokens=token_limit - first["generated_tokens"]))
            operation = "reconcile"
        state = "valid" if not contract(fields, parse(attempts[-1]["text"])) else "unverified"
        result = {
            "attempts": attempts,
            "route": skill,
            "track": track,
            "operator": operation,
            "passes": distribution,
            "unit": asdict(replace(unit, local_state=state)),
        }
        if allocation:
            result["allocation"] = allocation
        return result
