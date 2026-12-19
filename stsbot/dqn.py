"""Masked PyTorch DQN core, independent of the game/environment implementation.

Call remember() for each transition, learn() at the desired update frequency,
and end_episode() on termination OR truncation. Truncations bootstrap using the
actual final observation/mask, never an auto-reset environment's next episode.
"""

import math
import random
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from numbers import Integral
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def _legal_indices(mask: Sequence[bool]) -> list[int]:
    if any(not isinstance(value, (bool, np.bool_)) for value in mask):
        raise ValueError("Action masks must contain booleans")
    indices = [i for i, legal in enumerate(mask) if legal]
    if not indices:
        raise ValueError("A nonterminal state must have a legal action")
    return indices


def masked_argmax(q_values: Sequence[float], mask: Sequence[bool]) -> int:
    """Choose the highest-valued legal action, breaking ties by index."""
    if len(q_values) != len(mask):
        raise ValueError("Q values and mask must have equal lengths")
    legal = _legal_indices(mask)
    if any(not math.isfinite(q_values[i]) for i in legal):
        raise ValueError("Legal Q values must be finite")
    return max(legal, key=lambda i: q_values[i])


def epsilon_greedy_action(
    q_values: Sequence[float],
    mask: Sequence[bool],
    epsilon: float,
    rng: random.Random,
) -> int:
    """Apply the action mask during both exploration and exploitation."""
    if not 0.0 <= epsilon <= 1.0:
        raise ValueError("epsilon must be between zero and one")
    greedy = masked_argmax(q_values, mask)
    if rng.random() < epsilon:
        return rng.choice(_legal_indices(mask))
    return greedy


def masked_td_target(
    reward: float,
    gamma: float,
    next_q_values: Sequence[float],
    next_mask: Sequence[bool],
    *,
    terminated: bool,
) -> float:
    """Compute r + gamma * max_legal Q, without bootstrapping on termination.

    A time-limit truncation alone is not termination: the caller must use the
    final observation and its mask when bootstrapping after a truncation.
    """
    if not math.isfinite(reward):
        raise ValueError("reward must be finite")
    if not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma must be between zero and one")
    if terminated:
        return reward
    action = masked_argmax(next_q_values, next_mask)
    return reward + gamma * next_q_values[action]


@dataclass(frozen=True)
class Transition:
    obs: np.ndarray
    action: int
    reward: float
    next_obs: np.ndarray
    terminated: bool
    truncated: bool
    mask: np.ndarray
    next_mask: np.ndarray
    combat_id: int = 0  # diagnostic metadata only


@dataclass(frozen=True)
class ReplayBatch:
    obs: torch.Tensor
    actions: torch.Tensor
    rewards: torch.Tensor
    next_obs: torch.Tensor
    terminated: torch.Tensor
    truncated: torch.Tensor
    masks: torch.Tensor
    next_masks: torch.Tensor
    combat_outcomes: torch.Tensor  # -1 unknown, 0 lost, 1 won; never a network input


def _positive_int(name, value):
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _observation(value, obs_dim):
    array = np.array(value, dtype=np.float32, copy=True)
    if array.shape != (obs_dim,) or not np.isfinite(array).all():
        raise ValueError(f"Expected finite observation of shape ({obs_dim},)")
    return array


def _action_mask(value, n_actions, *, require_legal=True):
    array = np.asarray(value)
    if array.dtype != np.bool_ or array.shape != (n_actions,):
        raise ValueError(f"Expected boolean action mask of shape ({n_actions},)")
    if require_legal and not array.any():
        raise ValueError("A nonterminal state must have a legal action")
    return array.copy()


class ReplayBuffer:
    """Bounded ring buffer, allocated on insertion; caller arrays are copied.

    Memory is roughly capacity * (8 * obs_dim + 2 * n_actions) bytes, plus
    Python overhead. Both observations remain float32; no lossy compression.
    """

    def __init__(self, capacity, obs_dim, n_actions, seed=0):
        for name, value in (("capacity", capacity), ("obs_dim", obs_dim), ("n_actions", n_actions)):
            _positive_int(name, value)
        self.capacity, self.obs_dim, self.n_actions = capacity, obs_dim, n_actions
        self._storage = []
        self._position = 0
        self._rng = random.Random(seed)
        self._combat_id = 0
        self._combat_refs = Counter()
        self._combat_outcomes = {}

    def __len__(self):
        return len(self._storage)

    def add(self, obs, action, reward, next_obs, terminated, truncated, mask, next_mask):
        current = _action_mask(mask, self.n_actions)
        if isinstance(action, (bool, np.bool_)) or not isinstance(action, Integral):
            raise ValueError("action must be an integer")
        if not 0 <= action < self.n_actions or not current[action]:
            raise ValueError("Cannot store an illegal action")
        if not isinstance(terminated, (bool, np.bool_)) or not isinstance(truncated, (bool, np.bool_)):
            raise ValueError("terminated/truncated must be booleans")
        if not math.isfinite(reward):
            raise ValueError("reward must be finite")
        transition = Transition(
            _observation(obs, self.obs_dim), int(action), float(reward),
            _observation(next_obs, self.obs_dim), bool(terminated), bool(truncated),
            current, _action_mask(next_mask, self.n_actions, require_legal=not terminated), self._combat_id,
        )
        if len(self._storage) < self.capacity:
            self._storage.append(transition)
        else:
            old_id = self._storage[self._position].combat_id
            self._combat_refs[old_id] -= 1
            if self._combat_refs[old_id] == 0:
                del self._combat_refs[old_id]
                self._combat_outcomes.pop(old_id, None)
            self._storage[self._position] = transition
        self._combat_refs[self._combat_id] += 1
        self._position = (self._position + 1) % self.capacity

    def mark_combat_end(self, won):
        """Label retained transitions AFTER observing combat outcome; no resampling."""
        if not isinstance(won, (bool, np.bool_)):
            raise ValueError("won must be boolean")
        if self._combat_id in self._combat_refs:
            self._combat_outcomes[self._combat_id] = bool(won)
        self._combat_id += 1

    def diagnostics(self):
        size = len(self)
        positive = sum(r.reward > 0 for r in self._storage)
        known = sum(count for cid, count in self._combat_refs.items() if cid in self._combat_outcomes)
        won = sum(count for cid, count in self._combat_refs.items() if self._combat_outcomes.get(cid) is True)
        return dict(buffer_size=size, buffer_positive_count=positive,
                    buffer_positive_fraction=positive / size if size else 0.,
                    buffer_known_combat_count=known, buffer_won_combat_count=won,
                    buffer_won_combat_fraction=won / size if size else 0.,
                    buffer_unknown_combat_count=size - known)

    def sample(self, batch_size, device="cpu"):
        _positive_int("batch_size", batch_size)
        if batch_size > len(self):
            raise ValueError("Not enough transitions to sample without replacement")
        rows = self._rng.sample(self._storage, batch_size)
        return self._batch(rows, device)

    def _batch(self, rows, device, won_ids=()):
        def tensor(values, dtype):
            return torch.as_tensor(np.stack(values), dtype=dtype, device=device)
        return ReplayBatch(
            tensor([r.obs for r in rows], torch.float32),
            tensor([r.action for r in rows], torch.long),
            tensor([r.reward for r in rows], torch.float32),
            tensor([r.next_obs for r in rows], torch.float32),
            tensor([r.terminated for r in rows], torch.bool),
            tensor([r.truncated for r in rows], torch.bool),
            tensor([r.mask for r in rows], torch.bool),
            tensor([r.next_mask for r in rows], torch.bool),
            tensor([1 if r.combat_id in won_ids else
                    int(self._combat_outcomes[r.combat_id]) if r.combat_id in self._combat_outcomes else -1
                    for r in rows], torch.int8),
        )


class SuccessReplayBuffer(ReplayBuffer):
    """Uniform recent memory plus a bounded FIFO archive of won-combat steps.

    Uses observed combat outcomes, never the mock's hidden correct action.
    Sampling is deliberately biased toward success; no importance correction.
    Entries are unique within a batch, including across the two memories.
    """

    def __init__(self, capacity, obs_dim, n_actions, seed=0, *, success_capacity=2000, success_fraction=.25):
        super().__init__(capacity, obs_dim, n_actions, seed)
        _positive_int("success_capacity", success_capacity)
        if not math.isfinite(success_fraction) or not 0 < success_fraction <= 1:
            raise ValueError("success_fraction must be in (0, 1]")
        from collections import deque
        self.success_capacity, self.success_fraction = success_capacity, success_fraction
        self._successful = deque(maxlen=success_capacity)
        self._pending = deque(maxlen=success_capacity)
        self._protected_draws = self._sampled_draws = 0

    def add(self, *args, **kwargs):
        super().add(*args, **kwargs)
        self._pending.append(self._storage[(self._position - 1) % self.capacity])

    def mark_combat_end(self, won):
        super().mark_combat_end(won)
        if won:
            self._successful.extend(self._pending)
        self._pending.clear()

    def sample(self, batch_size, device="cpu"):
        _positive_int("batch_size", batch_size)
        if batch_size > len(self):
            raise ValueError("Not enough recent transitions")
        quota = min(len(self._successful), int(batch_size * self.success_fraction + .5))
        if not quota:
            self._sampled_draws += batch_size
            return super().sample(batch_size, device)
        protected = self._rng.sample(list(self._successful), quota)
        selected = {id(r) for r in protected}
        # At most quota candidates overlap: drawing batch_size leaves enough
        # unique recent rows without scanning the whole replay on every update.
        candidates = self._rng.sample(self._storage, batch_size)
        recent = [r for r in candidates if id(r) not in selected][:batch_size - quota]
        rows = protected + recent
        self._rng.shuffle(rows)
        self._protected_draws += quota
        self._sampled_draws += batch_size
        return self._batch(rows, device, {r.combat_id for r in self._successful})

    def diagnostics(self):
        return dict(super().diagnostics(), protected_size=len(self._successful),
                    protected_capacity=self.success_capacity,
                    protected_positive_count=sum(r.reward > 0 for r in self._successful),
                    protected_combat_count=len({r.combat_id for r in self._successful}),
                    protected_pending_size=len(self._pending),
                    protected_sampled_total=self._protected_draws,
                    protected_sample_fraction=(self._protected_draws / self._sampled_draws
                                               if self._sampled_draws else 0.))


class QNetwork(nn.Module):
    def __init__(self, obs_dim, n_actions, hidden_sizes=(128, 128)):
        super().__init__()
        for value in (obs_dim, n_actions, *hidden_sizes):
            _positive_int("network dimension", value)
        layers = []
        previous = obs_dim
        for width in hidden_sizes:
            layers.extend((nn.Linear(previous, width), nn.ReLU()))
            previous = width
        layers.append(nn.Linear(previous, n_actions))
        self.layers = nn.Sequential(*layers)

    def forward(self, observations):
        return self.layers(observations)


@torch.no_grad()
def masked_batch_td_targets(rewards, gamma, next_q_values, next_masks, terminated):
    """Standard target-network DQN targets; terminal rows never take a max."""
    if not 0 <= gamma <= 1:
        raise ValueError("gamma must be between zero and one")
    if (next_q_values.ndim != 2 or next_masks.shape != next_q_values.shape
            or rewards.shape != (next_q_values.shape[0],) or terminated.shape != rewards.shape
            or terminated.dtype != torch.bool or next_masks.dtype != torch.bool):
        raise ValueError("Invalid target batch shapes or mask types")
    if not torch.isfinite(rewards).all():
        raise ValueError("Rewards must be finite")
    result = rewards.clone()
    active = ~terminated
    legal = next_masks[active]
    if not legal.any(dim=1).all():
        raise ValueError("Nonterminal successor has no legal action")
    values = next_q_values[active]
    if not torch.isfinite(values[legal]).all():
        raise ValueError("Legal next-state Q values must be finite")
    maxima = values.masked_fill(~legal, -torch.inf).max(dim=1).values
    result[active] += gamma * maxima
    return result


@dataclass(frozen=True)
class DQNConfig:
    obs_dim: int
    n_actions: int
    hidden_sizes: tuple[int, ...] = (128, 128)
    learning_rate: float = 0.0003
    gamma: float = 0.99
    buffer_capacity: int = 10_000
    batch_size: int = 64
    learning_starts: int = 1000
    target_update_interval: int = 1000  # optimizer updates, not env steps
    max_grad_norm: float = 10.0
    phase1_episodes: int = 50_000
    epsilon_decay_fraction: float = 0.1  # nondefault values are explicit ablations
    success_replay_capacity: int = 0  # 0 preserves standard uniform replay
    success_replay_fraction: float = .25

    def __post_init__(self):
        for name in ("obs_dim", "n_actions", "buffer_capacity", "batch_size", "learning_starts",
                     "target_update_interval", "phase1_episodes"):
            _positive_int(name, getattr(self, name))
        for width in self.hidden_sizes:
            _positive_int("hidden width", width)
        if max(self.batch_size, self.learning_starts) > self.buffer_capacity:
            raise ValueError("Replay capacity must cover batch_size and learning_starts")
        if not 0 <= self.gamma <= 1:
            raise ValueError("gamma must be between zero and one")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if not math.isfinite(self.max_grad_norm) or self.max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be finite and positive")
        if not math.isfinite(self.epsilon_decay_fraction) or not 0 < self.epsilon_decay_fraction <= 1:
            raise ValueError("epsilon_decay_fraction must be in (0, 1]")
        if isinstance(self.success_replay_capacity, bool) or not isinstance(self.success_replay_capacity, Integral) or self.success_replay_capacity < 0:
            raise ValueError("success_replay_capacity must be a nonnegative integer")
        if not math.isfinite(self.success_replay_fraction) or not 0 < self.success_replay_fraction <= 1:
            raise ValueError("success_replay_fraction must be in (0, 1]")


@torch.no_grad()
def legal_q_totals(values, masks):
    """Passive per-state statistics; illegal actions never enter these totals."""
    counts = masks.sum(dim=1)
    if not (counts > 0).all() or not torch.isfinite(values[masks]).all():
        raise ValueError("Expected finite legal Q values and at least one legal action")
    legal = values.masked_fill(~masks, 0)
    mean = legal.sum(dim=1) / counts
    variance = ((values - mean[:, None]).masked_fill(~masks, 0) ** 2).sum(dim=1) / counts
    maximum = values.masked_fill(~masks, -torch.inf).max(dim=1).values
    minimum = values.masked_fill(~masks, torch.inf).min(dim=1).values
    eligible = counts >= 2
    gaps = values[eligible].masked_fill(~masks[eligible], -torch.inf).topk(2, dim=1).values if values.shape[1] >= 2 else values.new_empty((0, 2))
    differences = gaps[:, 0] - gaps[:, 1]
    return dict(q_states=int(values.shape[0]), q_gap_states=int(eligible.sum()),
                q_gap_sum=float(differences.sum()), q_exact_ties=int((differences == 0).sum()),
                q_std_sum=float(variance.sqrt().sum()), q_range_sum=float((maximum - minimum).sum()))


def summarize_legal_q(totals):
    result = {}
    if totals.get("q_states", 0):
        result.update(legal_q_std_mean=totals["q_std_sum"] / totals["q_states"],
                      legal_q_range_mean=totals["q_range_sum"] / totals["q_states"])
    if totals.get("q_gap_states", 0):
        result.update(legal_q_gap_mean=totals["q_gap_sum"] / totals["q_gap_states"],
                      legal_q_exact_tie_fraction=totals["q_exact_ties"] / totals["q_gap_states"])
    result["legal_q_gap_states"] = totals.get("q_gap_states", 0)
    return result


class DQNAgent:
    """Masked DQN with Huber loss and hard target-network synchronization."""

    def __init__(self, config: DQNConfig, seed=0, device="cpu"):
        self.config, self.seed, self.device = config, seed, torch.device(device)
        # Avoid changing the caller's global CPU random stream.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.online = QNetwork(config.obs_dim, config.n_actions, config.hidden_sizes).to(self.device)
            self.target = QNetwork(config.obs_dim, config.n_actions, config.hidden_sizes).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.requires_grad_(False)
        self.target.eval()
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=config.learning_rate)
        if config.success_replay_capacity:
            self.replay = SuccessReplayBuffer(config.buffer_capacity, config.obs_dim, config.n_actions, seed,
                                              success_capacity=config.success_replay_capacity,
                                              success_fraction=config.success_replay_fraction)
        else:
            self.replay = ReplayBuffer(config.buffer_capacity, config.obs_dim, config.n_actions, seed)
        self.rng = random.Random(seed)
        self.env_steps = self.updates = self.episodes = 0
        self._diagnostic_totals = Counter()

    @property
    def epsilon(self):
        # Default team protocol: epsilon_0=1, epsilon_min=.05; fraction=.1.
        # This episode counter is preserved across curriculum phases.
        return max(0.05, math.exp(math.log(0.05) * self.episodes /
                                  (self.config.epsilon_decay_fraction * self.config.phase1_episodes)))

    @torch.no_grad()
    def choose_action(self, obs, mask, epsilon=None):
        values = _observation(obs, self.config.obs_dim)
        legal = _action_mask(mask, self.config.n_actions)
        epsilon = self.epsilon if epsilon is None else epsilon
        if not 0 <= epsilon <= 1:
            raise ValueError("epsilon must be between zero and one")
        if self.rng.random() < epsilon:
            return int(self.rng.choice(np.flatnonzero(legal).tolist()))
        tensor = torch.as_tensor(values, device=self.device).unsqueeze(0)
        q_values = self.online(tensor).squeeze(0).cpu().numpy()
        return masked_argmax(q_values, legal)

    def act(self, obs, mask):
        """Deterministic Policy.act interface; evaluation never consumes exploration RNG."""
        state = self.rng.getstate()
        try:
            return self.choose_action(obs, mask, epsilon=0.0)
        finally:
            self.rng.setstate(state)

    @torch.no_grad()
    def q_diagnostics(self, obs, mask):
        values = torch.as_tensor(_observation(obs, self.config.obs_dim), device=self.device)[None]
        masks = torch.as_tensor(_action_mask(mask, self.config.n_actions), device=self.device)[None]
        return legal_q_totals(self.online(values), masks)

    def remember(self, obs, action, reward, next_obs, terminated, truncated, mask, next_mask, *, combat_won=None):
        if combat_won is not None and not isinstance(combat_won, (bool, np.bool_)):
            raise ValueError("combat_won must be boolean or None")
        self.replay.add(obs, action, reward, next_obs, terminated, truncated, mask, next_mask)
        if combat_won is not None:
            self.replay.mark_combat_end(combat_won)
        self.env_steps += 1

    def end_episode(self):
        self.episodes += 1

    def learn(self):
        if len(self.replay) < max(self.config.batch_size, self.config.learning_starts):
            return None
        batch = self.replay.sample(self.config.batch_size, self.device)
        targets = masked_batch_td_targets(
            batch.rewards, self.config.gamma, self.target(batch.next_obs), batch.next_masks, batch.terminated,
        )
        all_predictions = self.online(batch.obs)
        predictions = all_predictions.gather(1, batch.actions[:, None]).squeeze(1)
        loss = F.smooth_l1_loss(predictions, targets)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite DQN loss")
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = nn.utils.clip_grad_norm_(self.online.parameters(), self.config.max_grad_norm,
                                            error_if_nonfinite=True)
        self.optimizer.step()
        self.updates += 1
        synced = self.updates % self.config.target_update_interval == 0
        if synced:
            self.target.load_state_dict(self.online.state_dict())
        # Passive, detached diagnostics from the ACTUAL sampled batch. No extra
        # samples, RNG calls, training inputs, rewards or gradient paths.
        with torch.no_grad():
            self._diagnostic_totals.update(legal_q_totals(all_predictions, batch.masks))
            absolute_td = (targets - predictions).abs()
            huber = F.smooth_l1_loss(predictions, targets, reduction="none")
            positive = batch.rewards > 0
            self._diagnostic_totals["sampled_batches"] += 1
            self._diagnostic_totals["batches_with_positive"] += int(positive.any())
            groups = dict(all=torch.ones_like(positive), positive=positive,
                          negative=batch.rewards < 0, zero=batch.rewards == 0,
                          won_combat=batch.combat_outcomes == 1,
                          lost_combat=batch.combat_outcomes == 0,
                          unknown_combat=batch.combat_outcomes == -1)
            for name, selected in groups.items():
                self._diagnostic_totals[name + "_count"] += int(selected.sum())
                for key, values in (("abs_td", absolute_td), ("q", predictions),
                                    ("target", targets), ("huber", huber)):
                    self._diagnostic_totals[name + "_" + key + "_sum"] += float(values[selected].sum())
        return dict(loss=float(loss.detach()), grad_norm=float(grad_norm),
                    mean_q=float(predictions.detach().mean()), mean_target=float(targets.mean()),
                    updates=self.updates, target_synced=synced)

    def pop_diagnostics(self):
        """Window totals since previous call; missing groups have no fake zero mean."""
        totals = self._diagnostic_totals
        result = dict(sampled_batches=totals["sampled_batches"], sampled_transitions=totals["all_count"],
                      batches_with_positive=totals["batches_with_positive"])
        result.update(summarize_legal_q(totals))
        if totals["sampled_batches"]:
            result["batch_positive_presence_fraction"] = totals["batches_with_positive"] / totals["sampled_batches"]
        for name in ("all", "positive", "negative", "zero", "won_combat", "lost_combat", "unknown_combat"):
            count = totals[name + "_count"]
            result["sample_" + name + "_count"] = count
            if totals["all_count"]:
                result["sample_" + name + "_fraction"] = count / totals["all_count"]
            if count:
                for key in ("abs_td", "q", "target", "huber"):
                    result[name + "_mean_" + key] = totals[name + "_" + key + "_sum"] / count
        self._diagnostic_totals = Counter()
        return result

    def save(self, path):
        """Save model, optimizer, counters and exploration RNG, without replay.

        Loading starts with empty recent AND protected replay (warmup applies again). This is a
        portable policy/training checkpoint, not an exact interrupted-run snapshot.
        """
        torch.save(dict(
            version=1, config=asdict(self.config), seed=self.seed,
            online=self.online.state_dict(), target=self.target.state_dict(),
            optimizer=self.optimizer.state_dict(), env_steps=self.env_steps,
            updates=self.updates, episodes=self.episodes, rng_state=self.rng.getstate(),
            replay_included=False,
        ), Path(path))

    @classmethod
    def load(cls, path, device="cpu"):
        state = torch.load(Path(path), map_location=device, weights_only=True)
        if state["version"] != 1:
            raise ValueError("Unsupported DQN checkpoint version")
        agent = cls(DQNConfig(**state["config"]), state["seed"], device)
        agent.online.load_state_dict(state["online"])
        agent.target.load_state_dict(state["target"])
        agent.optimizer.load_state_dict(state["optimizer"])
        agent.env_steps, agent.updates, agent.episodes = state["env_steps"], state["updates"], state["episodes"]
        agent.rng.setstate(state["rng_state"])
        return agent
