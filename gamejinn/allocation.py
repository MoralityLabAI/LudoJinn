"""Learn a recurrent specialist-versus-base decision from paired rollouts."""

import hashlib
from dataclasses import dataclass

import numpy as np

from .control import LABELS
from .data import TRACKS


EXPERTS = tuple(sorted(set(TRACKS.values())))
MIN_GAIN = 0.15
HIDDEN = 8
EPOCHS = 350
RATE = 0.15
WEIGHT_DECAY = 0.01
SEED = 42
DEPTH = 3


def file_sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


@dataclass(frozen=True)
class PairedRollout:
    case_id: str
    split: str
    root: str
    competency: str
    skills: dict[str, float]
    expert: str
    base_pass: bool
    expert_pass: bool | None


class AllocationTRM:
    """Refine a hidden state and three skill-conditioned relative pass scores."""

    def __init__(self, weights, depth=DEPTH):
        self.input, self.recurrent, self.feedback, self.readout = weights
        self.depth = depth

    def passes(self, batch):
        state = np.zeros((len(batch), HIDDEN))
        gain = np.zeros((len(batch), len(EXPERTS)))
        yield state, gain
        evidence = batch @ self.input
        for _ in range(self.depth):
            state = np.tanh(evidence + state @ self.recurrent + gain @ self.feedback)
            gain = np.tanh(state @ self.readout)
            yield state, gain

    @classmethod
    def fit(cls, rows, depth=DEPTH):
        if (not rows or any(row.split != "dev" or row.expert_pass is None for row in rows)
                or depth < 1):
            raise ValueError("Fit the allocator on complete development pairs with positive recursion depth")
        batch = np.array([[row.skills[skill] for skill in LABELS] for row in rows])
        indices = np.array([EXPERTS.index(row.expert) for row in rows])
        mask = np.eye(len(EXPERTS))[indices]
        targets = mask * np.array([int(row.expert_pass) - int(row.base_pass) for row in rows])[:, None]
        rng = np.random.default_rng(SEED)
        weights = [rng.normal(0, 0.1, shape) for shape in (
            (len(LABELS), HIDDEN), (HIDDEN, HIDDEN), (len(EXPERTS), HIDDEN), (HIDDEN, len(EXPERTS)),
        )]
        model = cls(weights, depth)
        for _ in range(EPOCHS):
            states = list(model.passes(batch))
            grads = [WEIGHT_DECAY * weight for weight in weights]
            next_state, next_gain = np.zeros_like(states[0][0]), np.zeros_like(states[0][1])
            for step in range(depth, 0, -1):
                state, gain = states[step]
                prior_state, prior_gain = states[step - 1]
                loss_grad = (gain * mask - targets) / (depth * len(batch))
                gain_grad = (loss_grad + next_gain) * (1 - gain**2)
                grads[3] += state.T @ gain_grad
                state_grad = (gain_grad @ model.readout.T + next_state) * (1 - state**2)
                grads[0] += batch.T @ state_grad
                grads[1] += prior_state.T @ state_grad
                grads[2] += prior_gain.T @ state_grad
                next_state = state_grad @ model.recurrent.T
                next_gain = state_grad @ model.feedback.T
            for weight, grad in zip(weights, grads):
                weight -= RATE * grad
        return model

    def select(self, skills, expert, available):
        batch = np.array([[skills[skill] for skill in LABELS]])
        predictions = [dict(zip(EXPERTS, values[0].tolist())) for _, values in self.passes(batch)][1:]
        if expert in available and expert in EXPERTS and predictions[-1][expert] >= MIN_GAIN:
            active = expert
        else:
            active = "base"
        return {"selected": active, "compatible_expert": expert, "predicted_gain_by_pass": predictions}

    def save(self, path):
        np.savez_compressed(path, input=self.input, recurrent=self.recurrent, feedback=self.feedback,
                            readout=self.readout, depth=self.depth)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            return cls([data[name] for name in ("input", "recurrent", "feedback", "readout")],
                       depth=int(data["depth"]))
