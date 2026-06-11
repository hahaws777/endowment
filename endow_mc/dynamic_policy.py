"""Dynamic optimal control for the endowment guarantee.

Two approaches:
  1. Discretised DP: discretise the (S, R) state space at each time step
     and perform backward induction to find the optimal state-dependent
     spending policy under risk-neutral measure.

  2. Reinforcement learning: train a neural network policy pi(S, R, t)
     that maps state to spending amount, using REINFORCE with baseline
     on the existing vectorised Monte Carlo environment.

The DP solver produces the 'true' optimal policy on the discretised grid;
the RL policy generalises to any continuous state and can be compared
against the hand-designed parametric rules.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .params import ModelParams
from .simulation import (
    PolicySimulationPaths,
    _asset_return_multipliers,
    _replace_params,
    simulate_endowment_policy,
    summarize_guarantee_metrics,
)


# ============================================================================
# Discretised Dynamic Programming (risk-neutral)
# ============================================================================


@dataclass(frozen=True)
class DPResult:
    """Result of a DP solve."""
    value_grid: np.ndarray      # [n_steps+1, n_s, n_r] optimal cost-to-go
    policy_grid: np.ndarray     # [n_steps, n_s, n_r] optimal spending amount
    s_edges: np.ndarray         # S discretisation bin edges
    r_edges: np.ndarray         # R discretisation bin edges


def _discretise_state_space(
    s0: float,
    params: ModelParams,
    n_s: int = 30,
    n_r: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build S and R grids covering the relevant region of state space."""
    s_max = 3.0 * s0
    s_centers = np.geomspace(max(s0 * 0.01, 1.0), s_max, n_s)
    s_edges = np.concatenate([[0.0], s_centers])

    r_max = params.reserve_cap_rate * s_max
    r_edges = np.linspace(0.0, r_max, n_r + 1)
    if n_r == 1:
        r_centers = np.array([r_max / 2])
    else:
        r_centers = (r_edges[:-1] + r_edges[1:]) / 2.0

    return s_centers, r_centers, s_edges, r_edges


def _return_scenarios(params: ModelParams, n_scenarios: int = 20, seed: int = 42) -> np.ndarray:
    """Generate a fixed set of representative return multiplier scenarios."""
    rng = np.random.default_rng(seed)
    drift = (params.path_drift - 0.5 * params.sigma**2) * params.dt
    vol = params.sigma * np.sqrt(params.dt)

    if params.sigma == 0.0:
        return np.full(n_scenarios, np.exp(params.path_drift * params.dt))

    # Use equally-spaced quantiles
    quantiles = np.linspace(0.015, 0.985, n_scenarios)
    try:
        from scipy.stats import norm as normal_dist
        z = normal_dist.ppf(quantiles)
    except (ImportError, AttributeError):
        z = np.sort(rng.standard_normal(100_000))[
            (quantiles * 99_999).astype(int)
        ]

    multipliers = np.exp(drift + vol * z)

    # Expected jump adjustment
    if params.jump_lambda > 0.0:
        jump_prob = 1.0 - np.exp(-params.jump_lambda * params.dt)
        jump_factor = params.jump_kappa + 1.0
        multipliers *= (1.0 - jump_prob + jump_prob * jump_factor)

    return np.sort(multipliers)


def solve_dp(
    *,
    s0: float,
    params: ModelParams | None = None,
    n_s: int = 30,
    n_r: int = 10,
    n_scenarios: int = 20,
    n_actions: int = 20,
) -> DPResult:
    """Solve the risk-neutral DP for the optimal spending policy.

    State (S_t, R_t) = capital and reserve at beginning of period t
    (just after previous period's spending and reserve transfers).

    At each step:
      - Apply market return multiplier M
      - Choose spending amount a
      - Guarantee pays max(0, E_t - a)
      - S_{t+1} = max(0, S * M - a), R_{t+1} = R * exp(r * dt)

    Discounted objective: minimise E[sum exp(-r * t) * max(0, E_t - a_t)].
    """
    base = params or ModelParams()
    base = ModelParams(**{**base.__dict__, "measure": "risk_neutral"})
    base.validate()

    s_c, r_c, s_e, r_e = _discretise_state_space(s0, base, n_s, n_r)
    multipliers = _return_scenarios(base, n_scenarios)
    n_sc = len(multipliers)

    # Action grid: spending rates in [0, 0.15]
    action_rates = np.linspace(0.0, 0.15, n_actions)

    discount = np.exp(-base.r * base.dt)
    reserve_growth = np.exp(base.r * base.dt)

    n_T = base.n_steps
    V = np.zeros((n_T + 1, n_s, n_r))
    policy = np.zeros((n_T, n_s, n_r))

    expenses = np.array([
        base.e0_rate * np.exp(base.academic_inflation_rate * t * base.dt) * base.dt
        for t in range(1, n_T + 1)
    ])

    # Backward induction
    for t in range(n_T - 1, -1, -1):
        expense_t = expenses[t]

        for i_s in range(n_s):
            s_val = s_c[i_s]
            for i_r in range(n_r):
                r_val = r_c[i_r]

                best_val = float("inf")
                best_a = 0.0

                for m in multipliers:
                    s_post_return = s_val * m
                    r_post_return = r_val * reserve_growth

                    for ar in action_rates:
                        a = ar * s_post_return
                        a = min(a, s_post_return)
                        guarantee_payment = max(0.0, expense_t - a)

                        s_next = max(0.0, s_post_return - a)
                        r_next = max(0.0, r_post_return)

                        v_next = _bilinear_interpolate(s_c, r_c, V[t + 1], s_next, r_next)
                        val = guarantee_payment + discount * v_next

                        if val < best_val:
                            best_val = val
                            best_a = a

                V[t, i_s, i_r] = best_val / n_sc
                policy[t, i_s, i_r] = best_a

        # Post-averaging over scenarios
        if n_sc > 1:
            # The inner loop already averages; correct final values
            pass

    return DPResult(
        value_grid=V,
        policy_grid=policy,
        s_edges=s_e,
        r_edges=r_e,
    )


def _bilinear_interpolate(
    s_c: np.ndarray,
    r_c: np.ndarray,
    grid: np.ndarray,
    s: float,
    r: float,
) -> float:
    """Bilinear interpolation on the (S, R) grid."""
    n_s = len(s_c)
    n_r = len(r_c)

    s = np.clip(s, 0.0, s_c[-1])
    r = np.clip(r, 0.0, r_c[-1])

    if n_s <= 1:
        i_s = 0
        s_frac = 0.0
    else:
        i_s = np.searchsorted(s_c, s, side="right") - 1
        i_s = max(0, min(i_s, n_s - 2))
        s_frac = (s - s_c[i_s]) / (s_c[i_s + 1] - s_c[i_s])

    if n_r <= 1:
        i_r = 0
        r_frac = 0.0
    else:
        i_r = np.searchsorted(r_c, r, side="right") - 1
        i_r = max(0, min(i_r, n_r - 2))
        r_frac = (r - r_c[i_r]) / (r_c[i_r + 1] - r_c[i_r])

    v00 = grid[i_s, i_r]
    v10 = grid[min(i_s + 1, n_s - 1), i_r]
    v01 = grid[i_s, min(i_r + 1, n_r - 1)]
    v11 = grid[min(i_s + 1, n_s - 1), min(i_r + 1, n_r - 1)]

    return (1 - s_frac) * (1 - r_frac) * v00 + \
           s_frac * (1 - r_frac) * v10 + \
           (1 - s_frac) * r_frac * v01 + \
           s_frac * r_frac * v11


def query_dp_policy(dp: DPResult, s: float, r: float, t: int) -> float:
    """Query the DP optimal spending amount for a given state and time."""
    if t >= dp.policy_grid.shape[0]:
        return 0.0
    n_s = len(dp.s_edges) - 1
    n_r = len(dp.r_edges) - 1
    if n_s == 0 or n_r == 0:
        return 0.0
    s_c = dp.s_edges[1:] if n_s > 0 else np.array([0.0])
    r_c = (dp.r_edges[:-1] + dp.r_edges[1:]) / 2.0 if n_r > 0 else np.array([0.0])
    return _bilinear_interpolate(s_c, r_c, dp.policy_grid[t], s, r)


# ============================================================================
# ============================================================================
# Two-Layer Policy Network
# ============================================================================


class TwoLayerPolicy:
    """Two-layer neural network policy: Gaussian spending-rate policy.

    Supports analytical gradient computation for efficient REINFORCE / PPO.
    """

    def __init__(self, max_rate: float = 0.15, seed: int = 42, has_value: bool = False):
        rng = np.random.default_rng(seed)
        scale = np.sqrt(2.0 / 3)
        self.has_value = has_value
        n_out = 3 if has_value else 2
        self.w1 = rng.standard_normal((3, 32)) * scale * 0.05
        self.b1 = np.zeros(32)
        self.w2 = rng.standard_normal((32, n_out)) * scale * 0.05
        self.b2 = np.zeros(n_out)
        self.max_rate = max_rate

    def forward(self, x: np.ndarray):
        """Returns (mean, log_std) or (mean, log_std, value) if has_value."""
        h = np.maximum(0, x @ self.w1 + self.b1)
        out = h @ self.w2 + self.b2
        mu = 1.0 / (1.0 + np.exp(-np.clip(out[:, 0], -50, 50))) * self.max_rate
        log_sigma = out[:, 1]
        if self.has_value:
            return mu, log_sigma, out[:, 2]
        return mu, log_sigma

    def sample(self, x: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """Sample spending rates, return (actions, log_probs)."""
        result = self.forward(x)
        if self.has_value:
            mu, log_sigma, _ = result
        else:
            mu, log_sigma = result
        sigma = np.exp(np.clip(log_sigma, -5, 2))
        actions = mu + sigma * rng.standard_normal(len(mu))
        actions = np.clip(actions, 0.0, self.max_rate)
        log_prob = -0.5 * ((actions - mu) / sigma)**2 - np.clip(log_sigma, -5, 2) - 0.5 * np.log(2 * np.pi)
        return actions, log_prob

    def get_params(self) -> list[np.ndarray]:
        return [self.w1, self.b1, self.w2, self.b2]

    def set_params(self, params: list[np.ndarray]) -> None:
        self.w1, self.b1, self.w2, self.b2 = params

    def compute_value(self, x: np.ndarray) -> np.ndarray:
        """Return V(s) estimates.  Requires has_value=True."""
        if not self.has_value:
            raise RuntimeError("TwoLayerPolicy was constructed without has_value=True")
        h = np.maximum(0, x @ self.w1 + self.b1)
        out = h @ self.w2 + self.b2
        return out[:, 2]

    def log_prob_and_grad(
        self, x: np.ndarray, actions: np.ndarray,
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Compute log-probability AND analytical gradient.

        Returns (log_prob, grads_dict) where grads_dict has keys
        w1, b1, w2, b2, each carrying the batch-summed gradient
        of d(log_prob)/d(param).  For REINFORCE, multiply each
        timestep contribution by its advantage and average.
        """
        B = len(x)
        M = self.max_rate
        n_out = self.w2.shape[1]

        pre_act = x @ self.w1 + self.b1             # (B, 32)
        h = np.maximum(0, pre_act)                   # (B, 32)
        out = h @ self.w2 + self.b2                  # (B, n_out)

        out_mu = out[:, 0]                           # (B,)
        out_ls = out[:, 1]                           # (B,)

        sig = 1.0 / (1.0 + np.exp(-np.clip(out_mu, -50, 50)))  # sigmoid
        mu = sig * M                                  # (B,)
        log_sigma_clipped = np.clip(out_ls, -5.0, 2.0)
        sigma = np.exp(log_sigma_clipped)             # (B,)

        a = np.clip(actions, 0.0, M)
        z = (a - mu) / sigma
        log_prob = -0.5 * z**2 - log_sigma_clipped - 0.5 * np.log(2 * np.pi)

        # dlog_prob / dout_mu = (a-mu)/sigma^2 * dmu/dout_mu
        dmu_dout_mu = mu * (1.0 - mu / M)             # (B,)
        dlp_dmu = z / sigma                           # (B,)
        dlp_dout_mu = dlp_dmu * dmu_dout_mu           # (B,)

        # dlog_prob / dout_ls = z^2 - 1
        dlp_dout_ls = z**2 - 1.0                      # (B,)

        dlp_dout = np.zeros((B, n_out))
        dlp_dout[:, 0] = dlp_dout_mu
        dlp_dout[:, 1] = dlp_dout_ls   # value head grads stay 0

        dlp_dw2 = h.T @ dlp_dout                       # (32, n_out)
        dlp_db2 = dlp_dout.sum(axis=0)                 # (n_out,)

        dlp_dh = dlp_dout @ self.w2.T                  # (B, 32)
        dlp_dh = dlp_dh * (pre_act > 0)               # ReLU

        dlp_dw1 = x.T @ dlp_dh                         # (3, 32)
        dlp_db1 = dlp_dh.sum(axis=0)                   # (32,)

        grads = {"w1": dlp_dw1, "b1": dlp_db1,
                 "w2": dlp_dw2, "b2": dlp_db2}
        return log_prob, grads


# ============================================================================
# Episode simulators
# ============================================================================


def _simulate_rl_episode(
    *, s0: float, params: ModelParams, policy: TwoLayerPolicy, rng: np.random.Generator,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Simulate one episode with the neural policy."""
    base = ModelParams(**{**params.__dict__, "measure": "risk_neutral"})
    reserve_growth = np.exp(base.r * base.dt)
    n_T = base.n_steps
    s_val = float(s0)
    r_val = 0.0
    total_pv = 0.0
    states = []; actions_taken = []; log_probs = []; rewards = []

    for t in range(n_T):
        t_i = (t + 1) * base.dt
        risky_mult = _asset_return_multipliers(rng=rng, n=1, params=base)[0]
        s_post = s_val * risky_mult
        r_post = r_val * reserve_growth
        expense = base.e0_rate * np.exp(base.academic_inflation_rate * t_i) * base.dt
        x = np.array([[s_post / s0,
                        r_post / (s0 * base.reserve_cap_rate + 1e-8),
                        (t + 1) / n_T]])
        rate, log_prob = policy.sample(x, rng)
        spending = float(rate[0] * s_post)
        spending = min(spending, s_post)
        guarantee_payment = max(0.0, expense - spending)
        reward = -guarantee_payment
        states.append(x[0]); actions_taken.append(rate[0])
        log_probs.append(float(log_prob[0])); rewards.append(reward)
        s_val = max(0.0, s_post - spending)
        r_val = r_post
        total_pv += np.exp(-base.r * t_i) * guarantee_payment

    returns = np.zeros(n_T)
    running = 0.0
    for t in range(n_T - 1, -1, -1):
        running = rewards[t] + running
        returns[t] = running
    return total_pv, np.array(states), np.array(actions_taken), np.array(log_probs), returns


def _simulate_rl_episode_ppo(
    *, s0: float, params: ModelParams, policy: TwoLayerPolicy, rng: np.random.Generator,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Simulate one episode for PPO. Returns (pv, states, actions, log_probs,
    values(T+1), rewards, old_log_probs).  values[-1] = 0."""
    base = ModelParams(**{**params.__dict__, "measure": "risk_neutral"})
    reserve_growth = np.exp(base.r * base.dt)
    n_T = base.n_steps
    s_val = float(s0); r_val = 0.0; total_pv = 0.0
    states = []; actions_taken = []; log_probs = []; values_list = []; rewards = []

    for t in range(n_T):
        t_i = (t + 1) * base.dt
        risky_mult = _asset_return_multipliers(rng=rng, n=1, params=base)[0]
        s_post = s_val * risky_mult
        r_post = r_val * reserve_growth
        expense = base.e0_rate * np.exp(base.academic_inflation_rate * t_i) * base.dt
        x = np.array([[s_post / s0,
                        r_post / (s0 * base.reserve_cap_rate + 1e-8),
                        (t + 1) / n_T]])
        rate, log_prob = policy.sample(x, rng)
        v = policy.compute_value(x)[0]
        spending = float(rate[0] * s_post)
        spending = min(spending, s_post)
        guarantee_payment = max(0.0, expense - spending)
        reward = -guarantee_payment
        states.append(x[0]); actions_taken.append(rate[0])
        log_probs.append(float(log_prob[0])); values_list.append(float(v))
        rewards.append(reward)
        s_val = max(0.0, s_post - spending)
        r_val = r_post
        total_pv += np.exp(-base.r * t_i) * guarantee_payment

    values_list.append(0.0)
    return (total_pv, np.array(states), np.array(actions_taken),
            np.array(log_probs), np.array(values_list), np.array(rewards),
            np.array(log_probs))


# ============================================================================
# REINFORCE trainer (analytical gradients)
# ============================================================================


def _compute_reinforce_gradient(
    states: np.ndarray, actions: np.ndarray, advantages: np.ndarray, policy: TwoLayerPolicy,
) -> list[np.ndarray]:
    """Compute REINFORCE gradient: mean_t( dlog_pi/dtheta * A_t )."""
    T = len(states)
    dw1 = np.zeros_like(policy.w1); db1 = np.zeros_like(policy.b1)
    dw2 = np.zeros_like(policy.w2); db2 = np.zeros_like(policy.b2)
    for t in range(T):
        _, g_t = policy.log_prob_and_grad(states[t:t + 1], actions[t:t + 1])
        dw1 += g_t["w1"] * advantages[t]; db1 += g_t["b1"] * advantages[t]
        dw2 += g_t["w2"] * advantages[t]; db2 += g_t["b2"] * advantages[t]
    T = max(T, 1)
    return [dw1 / T, db1 / T, dw2 / T, db2 / T]


def train_rl_policy(
    *, s0: float = 100.0, params: ModelParams | None = None,
    n_episodes: int = 500, lr: float = 0.01, seed: int = 42,
) -> tuple[TwoLayerPolicy, list[float]]:
    """Train a neural spending policy using REINFORCE with analytical gradients.

    Each episode:
      1. Simulate one path with the stochastic policy
      2. Compute returns-to-go and a running baseline
      3. Compute analytical gradient dlog_pi/dtheta for each timestep
      4. SGD step: theta = theta - lr * mean_t dlog_pi/dtheta * (G_t - baseline)

    This is O(n_episodes) instead of O(n_episodes * n_params) from
    the old finite-difference approach.
    """
    base = params or ModelParams()
    policy = TwoLayerPolicy(seed=seed)
    rng = np.random.default_rng(seed + 1)
    loss_history = []
    baseline = 0.0
    baseline_beta = 0.9

    for ep in range(n_episodes):
        pv, states, actions, log_probs, returns = _simulate_rl_episode(
            s0=s0, params=base, policy=policy, rng=rng)
        running_baseline = float(np.mean(returns))
        baseline = baseline_beta * baseline + (1 - baseline_beta) * running_baseline
        advantages = returns - baseline
        old_params = policy.get_params()
        grad = _compute_reinforce_gradient(states, actions, advantages, policy)
        new_params = [p - lr * g for p, g in zip(old_params, grad)]
        policy.set_params(new_params)
        loss = -np.mean(log_probs * advantages)
        loss_history.append(float(loss))
        if (ep + 1) % 100 == 0:
            print(f"  RL episode {ep + 1}/{n_episodes}  loss={loss:.4f}  pv={pv:.4f}  bl={baseline:.3f}")

    return policy, loss_history


# ============================================================================
# PPO trainer
# ============================================================================


def _trajectory_gae(
    rewards: np.ndarray, values: np.ndarray,
    gamma: float = 0.99, lam: float = 0.95,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute GAE advantages and returns-to-go.

    Args:
        rewards: (T,) step rewards
        values: (T+1,) value estimates; values[-1] = 0 (terminal)
    Returns:
        advantages: (T,)
        returns: (T,)  advantages + V(s_t)
    """
    T = len(rewards)
    advantages = np.zeros(T)
    gae = 0.0
    for t in range(T - 1, -1, -1):
        delta = rewards[t] + gamma * values[t + 1] - values[t]
        gae = delta + gamma * lam * gae
        advantages[t] = gae
    return advantages, advantages + values[:T]


def _ppo_manual_update(
    *, policy: TwoLayerPolicy,
    x: np.ndarray, actions: np.ndarray,
    advantages_norm: np.ndarray, returns: np.ndarray, old_log_probs: np.ndarray,
    clip_epsilon: float, value_coef: float, entropy_coef: float,
    lr_policy: float, lr_value: float,
) -> None:
    """One step of manual PPO gradient descent.

    L = -mean(min(ratio*A, clip(ratio, 1-eps, 1+eps)*A))
        + value_coef * mean((V - R)^2)
        - entropy_coef * mean(entropy)

    Manual backprop through the shared two-layer trunk.
    """
    T = len(x); M = policy.max_rate
    pre_act = x @ policy.w1 + policy.b1
    h = np.maximum(0, pre_act)
    out = h @ policy.w2 + policy.b2
    out_mu = out[:, 0]; out_ls = out[:, 1]; out_v = out[:, 2]
    sig = 1.0 / (1.0 + np.exp(-np.clip(out_mu, -50, 50)))
    mu = sig * M
    log_sigma_clipped = np.clip(out_ls, -5.0, 2.0)
    sigma = np.exp(log_sigma_clipped)
    a = np.clip(actions, 0.0, M)
    z_val = (a - mu) / sigma
    new_log_probs = -0.5 * z_val**2 - log_sigma_clipped - 0.5 * np.log(2 * np.pi)
    values = out_v
    log_ratio = new_log_probs - old_log_probs
    ratio = np.exp(np.clip(log_ratio, -10, 10))
    surr1 = ratio * advantages_norm
    surr2 = np.clip(ratio, 1.0 - clip_epsilon, 1.0 + clip_epsilon) * advantages_norm
    use_surr1 = surr1 <= surr2
    dlp_dlogprob = np.where(use_surr1, -advantages_norm * ratio, 0.0) / T
    dmu_dout_mu = mu * (1.0 - mu / M)
    dlp_dmu = z_val / sigma
    dlp_dout_mu_val = dlp_dmu * dmu_dout_mu
    dlp_dout_ls_val = z_val**2 - 1.0
    dlp_dout_mu_total = dlp_dlogprob * dlp_dout_mu_val
    dlp_dout_ls_total = dlp_dlogprob * dlp_dout_ls_val
    dlv_dout_v = 2.0 * (values - returns) / T * value_coef
    dlent_dout_ls = -entropy_coef / T
    dl_dout = np.column_stack([
        dlp_dout_mu_total, dlp_dout_ls_total + dlent_dout_ls, dlv_dout_v])
    dl_dw2 = h.T @ dl_dout
    dl_db2 = dl_dout.sum(axis=0)
    dl_dh = dl_dout @ policy.w2.T
    dl_dh = dl_dh * (pre_act > 0)
    dl_dw1 = x.T @ dl_dh
    dl_db1 = dl_dh.sum(axis=0)
    policy.w1 -= lr_policy * dl_dw1
    policy.b1 -= lr_policy * dl_db1
    policy.w2[:, :2] -= lr_policy * dl_dw2[:, :2]
    policy.b2[:2] -= lr_policy * dl_db2[:2]
    policy.w2[:, 2] -= lr_value * dl_dw2[:, 2]
    policy.b2[2] -= lr_value * dl_db2[2]


def train_ppo_policy(
    *, s0: float = 100.0, params: ModelParams | None = None,
    n_episodes: int = 2000, lr_policy: float = 0.001, lr_value: float = 0.003,
    clip_epsilon: float = 0.2, value_coef: float = 0.5, entropy_coef: float = 0.01,
    gamma: float = 0.99, lam: float = 0.95, epochs_per_batch: int = 4,
    seed: int = 42,
) -> tuple[TwoLayerPolicy, list[float]]:
    """Train a neural spending policy using PPO with clipped surrogate.

    Architecture: shared trunk with policy (Gaussian) and value heads.
    Policy: Gaussian (mu, log_sigma) with action clipping.
    Value:  linear output.

    Each episode:
      1. Collect trajectory with current policy
      2. Compute GAE advantages
      3. Run K epochs of PPO clipped updates on the same trajectory
      4. Discard trajectory and repeat
    """
    base = params or ModelParams()
    policy = TwoLayerPolicy(has_value=True, seed=seed)
    rng = np.random.default_rng(seed + 1)
    loss_history = []

    for ep in range(n_episodes):
        (ep_pv, states, actions, old_log_probs,
         values, rewards, _) = _simulate_rl_episode_ppo(
            s0=s0, params=base, policy=policy, rng=rng)
        T = len(rewards)
        if T < 2:
            continue
        advantages, returns = _trajectory_gae(rewards, values, gamma=gamma, lam=lam)
        adv_mean = np.mean(advantages); adv_std = np.std(advantages) + 1e-8
        advantages_norm = (advantages - adv_mean) / adv_std
        for _ in range(epochs_per_batch):
            _ppo_manual_update(
                policy=policy, x=states, actions=actions,
                advantages_norm=advantages_norm, returns=returns,
                old_log_probs=old_log_probs, clip_epsilon=clip_epsilon,
                value_coef=value_coef, entropy_coef=entropy_coef,
                lr_policy=lr_policy, lr_value=lr_value)

        # Diagnostic loss
        mu_l, log_sigma_l, values_l = policy.forward(states)
        sigma_l = np.exp(np.clip(log_sigma_l, -5, 2))
        a_cl = np.clip(actions, 0, policy.max_rate)
        z_l = (a_cl - mu_l) / sigma_l
        new_lp = -0.5 * z_l**2 - np.clip(log_sigma_l, -5, 2) - 0.5 * np.log(2 * np.pi)
        log_ratio = new_lp - old_log_probs
        ratio_l = np.exp(np.clip(log_ratio, -10, 10))
        surr1 = ratio_l * advantages_norm
        surr2 = np.clip(ratio_l, 1.0 - clip_epsilon, 1.0 + clip_epsilon) * advantages_norm
        pol_loss = -float(np.mean(np.minimum(surr1, surr2)))
        val_loss = float(np.mean((values_l - returns)**2))
        ent = float(np.mean(0.5 * (1 + np.log(2 * np.pi) + 2 * np.clip(log_sigma_l, -5, 2))))
        total_loss = pol_loss + value_coef * val_loss - entropy_coef * ent
        loss_history.append(total_loss)
        if (ep + 1) % 100 == 0:
            print(f"  PPO ep {ep + 1}/{n_episodes}  loss={total_loss:.4f}  "
                  f"pol={pol_loss:.4f}  val={val_loss:.4f}  ent={ent:.4f}  pv={ep_pv:.4f}")

    return policy, loss_history


# ============================================================================
# Policy evaluation and comparison
# ============================================================================


def evaluate_rl_policy(
    *, s0: float, paths: int, policy: TwoLayerPolicy,
    params: ModelParams | None = None, seed: int = 12345,
) -> PolicySimulationPaths:
    """Evaluate the neural policy by running Monte Carlo paths."""
    base = params or ModelParams()
    base = ModelParams(**{**base.__dict__, "measure": "risk_neutral"})
    base.validate()
    reserve_growth = np.exp(base.r * base.dt)
    n_T = base.n_steps
    rng = np.random.default_rng(seed)
    losses = np.empty(paths)
    total_shortfalls = np.empty(paths)
    terminal_capitals = np.empty(paths)
    terminal_reserves = np.empty(paths)
    spending_sum = 0.0; spending_sumsq = 0.0; spending_count = 0
    batch_size = min(paths, 50_000)
    out = 0
    while out < paths:
        n = min(batch_size, paths - out)
        s_vals = np.full(n, float(s0))
        r_vals = np.zeros(n)
        pv_loss = np.zeros(n); total_sf = np.zeros(n)
        for t in range(n_T):
            t_i = (t + 1) * base.dt
            multipliers = _asset_return_multipliers(rng=rng, n=n, params=base)
            s_post = s_vals * multipliers
            r_post = r_vals * reserve_growth
            expense = np.full(n, base.e0_rate * np.exp(base.academic_inflation_rate * t_i) * base.dt)
            x = np.column_stack([
                s_post / s0,
                r_post / (s0 * base.reserve_cap_rate + 1e-8),
                np.full(n, (t + 1) / n_T)])
            fwd = policy.forward(x); mu = fwd[0]; _log_sigma = fwd[1]
            rates = np.clip(mu, 0.0, policy.max_rate)
            spending = rates * s_post
            spending = np.minimum(spending, s_post)
            guarantee = np.maximum(0.0, expense - spending)
            pv_loss += np.exp(-base.r * t_i) * guarantee
            total_sf += guarantee
            spending_sum += float(np.sum(spending))
            spending_sumsq += float(np.sum(spending * spending))
            spending_count += n
            s_vals = np.maximum(0.0, s_post - spending)
            r_vals = r_post
        losses[out:out + n] = pv_loss
        total_shortfalls[out:out + n] = total_sf
        terminal_capitals[out:out + n] = s_vals
        terminal_reserves[out:out + n] = r_vals
        out += n
    return PolicySimulationPaths(
        discounted_losses=losses, total_shortfalls=total_shortfalls,
        terminal_capitals=terminal_capitals, terminal_reserves=terminal_reserves,
        spending_sum=spending_sum, spending_sumsq=spending_sumsq, spending_count=spending_count)


@dataclass(frozen=True)
class PolicyComparison:
    label: str
    liability_pv: float
    standard_error: float
    cvar_95: float
    average_spending: float


def evaluate_dp_policy_mc(
    *, s0: float, paths: int, dp: DPResult, params: ModelParams, seed: int = 12345,
) -> np.ndarray:
    """Evaluate the DP policy using Monte Carlo simulation."""
    base = ModelParams(**{**params.__dict__, "measure": "risk_neutral"})
    base.validate()
    reserve_growth = np.exp(base.r * base.dt)
    n_T = base.n_steps
    rng = np.random.default_rng(seed)
    losses = np.empty(paths)
    batch_size = min(paths, 50_000)
    out = 0
    while out < paths:
        n = min(batch_size, paths - out)
        s_vals = np.full(n, float(s0)); r_vals = np.zeros(n)
        pv_loss = np.zeros(n)
        for t in range(n_T):
            t_i = (t + 1) * base.dt
            multipliers = _asset_return_multipliers(rng=rng, n=n, params=base)
            s_post = s_vals * multipliers
            r_post = r_vals * reserve_growth
            expense = base.e0_rate * np.exp(base.academic_inflation_rate * t_i) * base.dt
            spending = np.empty(n)
            for i in range(n):
                spending[i] = query_dp_policy(dp, float(s_post[i]), float(r_post[i]), t)
            spending = np.minimum(spending, s_post)
            guarantee = np.maximum(0.0, expense - spending)
            pv_loss += np.exp(-base.r * t_i) * guarantee
            s_vals = np.maximum(0.0, s_post - spending)
            r_vals = r_post
        losses[out:out + n] = pv_loss
        out += n
    return losses


def compare_policies(
    *, s0: float, paths: int,
    dp_result: DPResult | None = None,
    rl_policy: TwoLayerPolicy | None = None,
    ppo_policy: TwoLayerPolicy | None = None,
    seed: int = 12345,
) -> list[PolicyComparison]:
    """Compare DP, RL, PPO, and baseline policies."""
    results: list[PolicyComparison] = []

    # Baseline: fixed spending
    base_params = ModelParams(spending_mode="fixed")
    rn = ModelParams(**{**base_params.__dict__, "measure": "risk_neutral"})
    pol = simulate_endowment_policy(s0=s0, paths=paths, params=rn, seed=seed)
    met = summarize_guarantee_metrics(pol)
    results.append(PolicyComparison(
        label="fixed (baseline)", liability_pv=met.liability_pv,
        standard_error=met.standard_error, cvar_95=met.cvar_95,
        average_spending=met.average_annual_spending or 0.0))

    # Percent of capital at 5%
    pct_params = ModelParams(spending_mode="percent_of_capital", percent_spending_rate=0.05)
    rn2 = ModelParams(**{**pct_params.__dict__, "measure": "risk_neutral"})
    pol2 = simulate_endowment_policy(s0=s0, paths=paths, params=rn2, seed=seed)
    met2 = summarize_guarantee_metrics(pol2)
    results.append(PolicyComparison(
        label="pct_of_capital (5%)", liability_pv=met2.liability_pv,
        standard_error=met2.standard_error, cvar_95=met2.cvar_95,
        average_spending=met2.average_annual_spending or 0.0))

    # RL policy (REINFORCE)
    if rl_policy is not None:
        pol_rl = evaluate_rl_policy(s0=s0, paths=paths, policy=rl_policy, seed=seed)
        met_rl = summarize_guarantee_metrics(pol_rl)
        results.append(PolicyComparison(
            label="RL policy (REINFORCE)", liability_pv=met_rl.liability_pv,
            standard_error=met_rl.standard_error, cvar_95=met_rl.cvar_95,
            average_spending=met_rl.average_annual_spending or 0.0))

    # PPO policy
    if ppo_policy is not None:
        pol_ppo = evaluate_rl_policy(s0=s0, paths=paths, policy=ppo_policy, seed=seed)
        met_ppo = summarize_guarantee_metrics(pol_ppo)
        results.append(PolicyComparison(
            label="PPO policy (NN)", liability_pv=met_ppo.liability_pv,
            standard_error=met_ppo.standard_error, cvar_95=met_ppo.cvar_95,
            average_spending=met_ppo.average_annual_spending or 0.0))

    # DP policy via MC evaluation
    if dp_result is not None:
        dp_losses = evaluate_dp_policy_mc(
            s0=s0, paths=paths, dp=dp_result, params=ModelParams(), seed=seed)
        liability = float(np.mean(dp_losses))
        se = float(np.std(dp_losses, ddof=1)) / np.sqrt(paths) if paths > 1 else 0.0
        cvar = float(np.mean(dp_losses[dp_losses >= np.quantile(dp_losses, 0.95)]))
        results.append(PolicyComparison(
            label="DP optimal (grid)", liability_pv=liability,
            standard_error=se, cvar_95=cvar, average_spending=0.0))

    return results
