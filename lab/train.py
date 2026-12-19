"""On-policy multi-turn GRPO with clipped ratios and a frozen reference."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from environment import ACTIONS, Episode, MAX_TURNS, tasks


@dataclass
class Turn:
    state: int
    prompt: str
    action: int
    old_logp: float


def probabilities(logits):
    shifted = logits - logits.max()
    exponents = np.exp(shifted)
    return exponents / exponents.sum()


def advantages(rewards):
    rewards = np.array(rewards, dtype=float)
    return (rewards - rewards.mean()) / max(rewards.std(), 1e-8)


def rollout(policy, task, rng, greedy=False):
    episode, turns, history = Episode(task), [], []
    for _ in range(MAX_TURNS):
        state, prompt = episode.state, episode.prompt(history)
        probs = policy.probs(state, prompt)
        action = int(probs.argmax() if greedy else rng.choice(len(ACTIONS), p=probs))
        turns.append(Turn(state, prompt, action, float(np.log(max(probs[action], 1e-20)))))
        history.append(episode.step(action))
        if episode.answer is not None:
            break
    return episode, turns


class TablePolicy:
    def __init__(self):
        self.logits = np.zeros((8, len(ACTIONS)))

    def probs(self, state, prompt):
        return probabilities(self.logits[state])

    def update(self, samples, lr, beta, clip):
        gradient = np.zeros_like(self.logits)
        for turns, advantage in samples:
            weight = 1 / (len(samples) * len(turns))
            for turn in turns:
                p = self.probs(turn.state, turn.prompt)
                ratio = p[turn.action] / np.exp(turn.old_logp)
                active = (advantage > 0 and ratio <= 1 + clip) or (advantage < 0 and ratio >= 1 - clip)
                if active:
                    score = -p
                    score[turn.action] += 1
                    gradient[turn.state] += weight * advantage * ratio * score
                # Exact categorical KL to the initially uniform reference.
                log_ratio = np.log(np.maximum(p * len(ACTIONS), 1e-20))
                gradient[turn.state] -= weight * beta * p * (log_ratio - np.dot(p, log_ratio))
        self.logits += lr * gradient

    def save(self, output):
        np.save(output / "policy.npy", self.logits)


def evaluate(policy, corpus):
    rng = np.random.default_rng(33)
    episodes = [rollout(policy, task, rng, greedy=True)[0] for task in corpus]
    return {
        "tasks": len(episodes),
        "answer_accuracy": float(np.mean([e.correct for e in episodes])),
        "grounded_success": float(np.mean([e.grounded for e in episodes])),
        "mean_tool_calls": float(np.mean([e.calls for e in episodes])),
        "mean_failed_calls": float(np.mean([e.failed_calls for e in episodes])),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--group-size", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--reward", choices=("outcome", "grounded"), default="grounded")
    parser.add_argument("--output", type=Path, default=Path("runs/grounded"))
    args = parser.parse_args()
    if args.steps < 1 or args.group_size < 2 or args.epochs < 1:
        parser.error("Use positive steps/epochs and a group size of at least 2")
    if args.lr is not None and args.lr <= 0:
        parser.error("Learning rate must be positive")
    policy = TablePolicy()
    rate = args.lr if args.lr is not None else 0.8
    rng = np.random.default_rng(args.seed)
    train, held_out = tasks("train", 256), tasks("evaluation", 128)
    before = evaluate(policy, held_out)
    for _ in range(args.steps):
        task = train[int(rng.integers(len(train)))]
        group = [rollout(policy, task, rng) for _ in range(args.group_size)]
        normalized = advantages([episode.reward(args.reward) for episode, _ in group])
        batch = [(turns, score) for (_, turns), score in zip(group, normalized)]
        for _ in range(args.epochs):
            policy.update(batch, rate, beta=0.02, clip=0.2)
    report = {
        "model": "table-policy",
        "reward": args.reward,
        "seed": args.seed,
        "steps": args.steps,
        "group_size": args.group_size,
        "epochs": args.epochs,
        "learning_rate": rate,
        "before": before,
        "after": evaluate(policy, held_out),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    policy.save(args.output)
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
