import sys, os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import time
from typing import Callable, NamedTuple, Optional, List
from dataclasses import dataclass
import gymnasium as gym
import itertools
import wandb
from functools import partial
import jax
import jax.numpy as jnp
import optax
import numpy as np
from collections import namedtuple, deque
import random
import os
import pickle
from flax.training.train_state import TrainState
from flax import struct
import csv
import flax
import flax.linen as nn

from utils import normalization, tree
from networks.MLP import sparse_init
from networks.value_networks import (
    DenseQNetwork,
    AtariQNetwork,
    MinAtarQNetwork,
    OctaxQNetwork,
)
from utils.atari_wrappers import (
    ClipRewardEnv,
    EpisodicLifeEnv,
    FireResetEnv,
    MaxAndSkipEnv,
    NoopResetEnv,
)
from utils.store_episode_returns_and_lengths import (
    StoreEpisodeReturnsAndLengths,
)
from gymnasium.wrappers.record_episode_statistics import RecordEpisodeStatistics
import ale_py

gym.register_envs(ale_py)


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """the name of this experiment"""
    seed: int = 1
    """seed of the experiment"""
    track: bool = False
    """if toggled, this experiment will be tracked with Weights and Biases"""
    wandb_project_name: str = "None"
    """the wandb's project name"""
    wandb_entity: str = "None"
    """the entity (team) of wandb's project"""
    exp_class: str = "tmp"
    """the class of the experiment"""
    capture_video: bool = False
    """whether to capture videos of the agent performances (check out `videos` folder)"""
    save_model: bool = True
    """whether to save model into the `runs/{run_name}` folder"""
    num_checkpoints: int = 100
    """number of checkpoints to save during training"""
    upload_model: bool = False
    """whether to upload the saved model to huggingface"""
    hf_entity: str = ""
    """the user or org name of the model repository from the Hugging Face Hub"""
    log_dir: str = "logs"
    """the logging directory"""
    env_type: str = "octax"
    """the type of environment"""

    # Algorithm specific arguments
    env_id: str = "filter"
    """the id of the environment"""
    total_timesteps: int = 10000000
    """total timesteps of the experiments"""
    q_lr: float = 1e-4
    """the learning rate of the Q-network optimizer"""
    gamma: float = 0.99
    """the discount factor gamma"""
    start_epsilon: float = 1.0
    """the starting epsilon for exploration"""
    end_epsilon: float = 0.01
    """the ending epsilon for exploration"""
    explore_frac: float = 0.10
    """the fraction of total-timesteps for epsilon annealing"""
    h_lr_scale: float = 0.1
    """scale for auxiliary network learning rate"""
    lamda: float = 0.8
    """TD(lambda) parameter"""
    reg_coeff: float = 1.0
    """TDRC regularization parameter for auxiliary network"""
    sparse_init: float = 0.9
    """the sparsity of the neural network weights"""
    layer_norm: bool = True
    """whether to use layer normalization in the networks"""
    activation: str = "leaky_relu"
    """the activation function to use in the networks"""
    gradient_correction: bool = True
    """whether to use gradient correction (TDC vs GTD2)"""
    opt: str = "sgd"
    """optimizer to use"""
    net_arch: str = "minatar"
    mlp_hidden: int = 128
    """MinAtar --net_arch mlp: width of the single hidden layer."""
    init_from: str = ""
    """Path to a trained agent's .cleanrl_model: copy all layers except the Q head (Q and h networks)."""
    q_channels: int = 0
    """Linear network: Q and h use only the first N observation channels (0 = all)."""
    et_theta_input: str = "features"
    """QRC-ET: theta input -- "features" (Q-head features) or "extra_channels" (channels after q_channels)."""
    q_lambda: bool = False
    """Online Watkins Q(lambda): drop the gradient-correction terms (Q update = delta * trace)."""
    corr_scale: float = 1.0
    """R45: scale of QRC's gradient-correction terms (1 = QRC, 0 = delta * trace only, as --q_lambda)."""
    freeze_body: bool = False
    """Keep all layers except the head fixed (Q and h networks)."""
    """network architecture"""
    mlp_layers: Optional[List[int]] = None
    """MLP hidden layers"""
    periodic_checkpointing: bool = False
    """whether to save periodic checkpoints during training"""
    resume: bool = False
    grid_hidden: int = 0
    """env_type='gridworld' only (scripts/gridworld_et.py). 0 = linear Q-function on one-hot states (tabular);
    >0 = one ReLU hidden layer of this width."""
    sticky_action_prob: Optional[float] = None
    """MinAtar only. Override the environment's sticky-action probability (MinAtar's default is 0.1).
    None = leave the default, so behaviour is unchanged."""
    reward_noise_std: float = 0.0
    """MinAtar only. Std of zero-mean Gaussian noise added to the reward the AGENT sees (applied after episode
    statistics are recorded, so logged returns stay the true returns). 0.0 = no noise (default, unchanged)."""
    """whether to resume from the last checkpoint if available"""
    obs_norm: bool = True
    """MinAtar/multi-chain: normalise observations with a running mean/std (False = raw one-hot input)."""
    eval_values: bool = False
    """Multi-chain prediction env only: log value RMSE over ALL states vs the exact values every log step."""
    snapshot_every: int = 0
    """Multi-chain prediction env only (with eval_values): save per-state values and credit maps every N steps (0 = off)."""
    snapshot_episodes: str = ""
    """Multi-chain prediction env only (with eval_values): comma-separated episode numbers to snapshot, e.g. 1,3,10,100."""
    use_spr: bool = False
    """whether to use SPR (Self-Predictive Representations)"""
    et_lr: float = 0.1
    """learning rate for the expected-trace projection Theta (z_theta(s) = Theta x(s))"""
    et_head_name: Optional[str] = None
    """name of the Q-network's final (linear) Dense submodule, i.e. the split point
    between the shared representation x(s) and the head weights w in Algorithm 3
    of the ET paper. Auto-detected from env_type if left as None; override only if
    you know your net_arch names its last layer differently."""
    et_eta: float = 0.3
    """ET(lambda, eta) mixing coefficient (Eq. 3 in the ET paper). eta=0 uses the
    pure learned expected trace z_theta(s) (this is what "ET(lambda)" means
    throughout most of the paper's experiments). eta=1 recovers plain TD(lambda)
    (no ET effect on the head at all). Values in between recursively mix the
    learned trace with the instantaneous one: y_t = (1-eta)*z_theta(s_t) +
    eta*(gamma*lambda*y_{t-1} + grad_q(s,a)) -- note y_{t-1} here is the PREVIOUS
    MIXED trace, not the plain instantaneous trace, per Eq. 3 of the paper."""
    et_algo3: bool = True
    """If True, follow Algorithm 3 of the ET paper (per Mathieu's review):
    (1) Theta regresses toward the WHOLE head trace e_w_t (all action columns),
    since the whole mixed trace y_t is propagated as y_{t-1} at the next step;
    (2) the head weight update uses e_w_t directly, never this step's z_theta;
    Theta only reaches the weights one step later via y_t -> y_{t-1}.
    If False, recovers the original qrc-et.py behaviour exactly."""
    et_algo3_target: str = "e_w"
    """DIAGNOSTIC (R16). Which trace Theta regresses toward when et_algo3 is on.
    'e_w' (default, Mathieu's Algorithm-3 target): the mixed recursion e_w_t = rho*gamma*lambda*y_{t-1} + grad,
    which contains Theta's OWN earlier predictions (self-referential, no Theta-independent anchor).
    'raw': the separately accumulated plain TD(lambda) head trace (all columns), independent of Theta
    (the anchored target the original qrc-et.py used for the taken column)."""
    et_split: bool = False
    """R35. Theta predicts only the past part of the trace; the head update adds the exact current gradient."""
    et_count_step: float = 0.0
    """R42. If > 0: theta's step for every input feature is 1 / (visits of that feature) ** et_count_step, as in the
    tabular experiments of the expected-traces paper (1.0 = running mean of the traces). 0 = constant step et_lr."""
    et_algo3_lag: bool = True
    """DIAGNOSTIC (R16). True (default) = Algorithm 3: the head weight update uses e_w_t, so this step's Theta
    only reaches the weights one step later. False = the head update uses the mixed y_t (this step's Theta
    included, all action columns). Isolates the effect of the one-step lag."""
    et_paired_rng: bool = False
    """PAIRED-SEED OPTION (R17). False (default, used by R12-R16): Theta's initialisation consumes one split of the
    shared RNG, so after init the exploration random stream differs from plain qrc.py for the same --seed.
    True: Theta is initialised from jax.random.fold_in(rng, 7919) WITHOUT advancing the shared RNG, so with
    et_eta=1.0 this agent should follow exactly the same trajectory as qrc.py for the same seed
    (same env stochasticity, same exploration stream, same initial Q/h weights)."""
    et_zero_theta: bool = False
    """ABLATION (root-cause test). If True, Theta's prediction is replaced by ZERO in the
    Eq. 3 mixture, so y_t = eta * e_w_t. This keeps the exact same shortened decay of the
    real-gradient part of the head trace (eta*gamma*lambda per step instead of
    gamma*lambda) but gives Theta no say at all. Compare with the same eta without the flag
    to separate 'effect of Theta' from 'effect of the Eq. 3 mixing shortening the trace'."""


class RewardNoise(gym.Wrapper):
    """Adds N(0, std^2) noise to the reward the agent sees. Seeded for reproducibility."""

    def __init__(self, env, std, seed=0):
        super().__init__(env)
        self.std = std
        self._rs = np.random.RandomState(seed + 12345)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return obs, float(reward) + float(self._rs.randn() * self.std), terminated, truncated, info


class OctaxToGymAdapter(gym.Env):
    """Adapter to make Octax/Gymnax environment look like a standard Gym environment."""

    def __init__(self, env_id: str, seed: int = 0):
        try:
            from octax.environments import create_environment
            from octax.wrappers import OctaxGymnaxWrapper
        except ImportError:
            raise ImportError("Please install octax to use octax environments.")

        self.env_raw, self.metadata = create_environment(env_id)
        self.env = OctaxGymnaxWrapper(self.env_raw)
        self.env_params = self.env.default_params
        # Create a unique RNG key based on seed.
        # Note: If environment is destroyed and recreated with same seed, sequence repeats.
        self.rng = jax.random.PRNGKey(seed)
        self.env_state = None

        self.action_space = gym.spaces.Discrete(self.env.num_actions)

        # Get observation shape by running a reset
        rng_dummy = jax.random.PRNGKey(0)
        obs_dummy, _ = self.env.reset(rng_dummy, self.env_params)
        # Octax usually returns (C, H, W), we transpose to (H, W, C)
        self.obs_shape = (obs_dummy.shape[1], obs_dummy.shape[2], obs_dummy.shape[0])
        self.observation_space = gym.spaces.Box(
            low=0, high=255, shape=self.obs_shape, dtype=np.uint8
        )

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = jax.random.PRNGKey(seed)

        self.rng, rng_reset = jax.random.split(self.rng)
        obs, self.env_state = self.env.reset(rng_reset, self.env_params)
        obs = jnp.transpose(obs, (1, 2, 0))
        return np.array(obs), {}

    def step(self, action):
        self.rng, rng_step = jax.random.split(self.rng)
        obs, self.env_state, reward, done, info = self.env.step(
            rng_step, self.env_state, action, self.env_params
        )
        obs = jnp.transpose(obs, (1, 2, 0))
        return np.array(obs), float(reward), bool(done), False, {}


def value_error_metrics(env, agent_state):
    """Value error over all states of a MultiChainPred env, in true (unscaled) reward units."""
    base = env.unwrapped
    obs = _normalise_obs(env, base.all_observations())
    ts = agent_state.train_state
    q = np.asarray(ts.apply_fn(ts.params, jnp.asarray(obs, dtype=jnp.float32)))[:, 0]
    reward_scale = float(np.sqrt(np.ravel(env.get_wrapper_attr("reward_stats").var)[0] + 1e-8))
    err = q * reward_scale - base.true_values()
    return {
        "value_rmse": float(np.sqrt(np.mean(err ** 2))),
        "value_rmse_chains": float(np.sqrt(np.mean(err[1:-1] ** 2))),
        "value_start_err": float(err[0]),
    }


_SNAPSHOTS = {}


def save_value_snapshot(env, agent_state, t, args, episode=0):
    """Per-state values and one-update credit maps for MultiChainPred (Fig-3-style plots). Read-only."""
    base = env.unwrapped
    obs = jnp.asarray(_normalise_obs(env, base.all_observations()), dtype=jnp.float32)
    ts = agent_state.train_state
    scale = float(np.sqrt(np.ravel(env.get_wrapper_attr("reward_stats").var)[0] + 1e-8))
    values = np.asarray(ts.apply_fn(ts.params, obs))[:, 0] * scale
    inner = ts.params["params"]
    head = sorted([k for k in inner if k.startswith("Dense")], key=lambda k: int(k.split("_")[-1]))[-1]

    def q0(kernel, o):
        p = dict(ts.params)
        p["params"] = {**inner, head: {**inner[head], "kernel": kernel}}
        return ts.apply_fn(p, o)[0]

    X = np.asarray(jax.vmap(jax.grad(q0), in_axes=(None, 0))(inner[head]["kernel"], obs))[:, :, 0]   # (S, feat)
    S, n = base.n_states, base.n
    path = [0] + [1 + i for i in range(n)] + [S - 1]          # start -> chain 0 -> bottleneck
    gl = args.gamma * args.lamda
    e = np.zeros(X.shape[1])
    for s in path:
        e = gl * e + X[s]
    credit_trace = X @ e
    credit_agent, credit_zb = credit_trace, np.full(S, np.nan)
    et = getattr(agent_state, "et_state", None)
    if et is not None and getattr(args, "et_algo3", False):
        z = lambda s: np.asarray(et.apply_fn(et.params, jnp.asarray(X[s])))[0] + (X[s] if getattr(args, "et_split", False) else 0)
        theta_off = getattr(args, "et_zero_theta", False)
        y = np.zeros(X.shape[1])
        for s in path:                                        # Algorithm 3: e_w = gl*y + x;  y = (1-eta) z + eta e_w
            e_w = gl * y + X[s]
            zs = np.zeros_like(e_w) if theta_off else z(s)
            y = (1 - args.et_eta) * zs + args.et_eta * e_w
        u = e_w if getattr(args, "et_algo3_lag", True) else y
        credit_agent, credit_zb = X @ u, X @ z(S - 1)
    # ---- diagnostics: why can (or can't) an expected trace differ from the sampled trace here?
    m_ = base.m
    def path_trace(c, upto):                                     # ordinary trace along chain c, ending at state `upto`
        pth = [0] + [1 + c * n + i for i in range(n)] + [S - 1]
        e_ = np.zeros(X.shape[1])
        for s_ in pth[:pth.index(upto) + 1]:
            e_ = gl * e_ + X[s_]
        return e_
    traces = np.array([path_trace(c, S - 1) for c in range(m_)])   # trace at the shared state, one per chain
    oracle = traces.mean(0)                                        # true expected trace E[e | shared state]
    diag = {"trace_diversity": float(np.mean(np.sum((traces - oracle) ** 2, 1)) / (np.sum(oracle ** 2) + 1e-12))}
    Xc = X[1:S - 1] / (np.linalg.norm(X[1:S - 1], axis=1, keepdims=True) + 1e-12)
    cos = Xc @ Xc.T
    diag["feature_cosine"] = float(cos[~np.eye(len(cos), dtype=bool)].mean())
    sv = np.linalg.svd(X, compute_uv=False); pr = sv / sv.sum()
    diag["feature_eff_rank"] = float(np.exp(-np.sum(pr * np.log(pr + 1e-12))))
    g_b = jax.grad(lambda p: ts.apply_fn(p, obs[S - 1])[0])(ts.params)          # full gradient at the shared state
    _, k_row = jax.jvp(lambda p: ts.apply_fn(p, obs)[:, 0], (ts.params,), (g_b,))
    k_row = np.asarray(k_row)                                                     # NTK row K(s, shared)
    diag["kernel_spread"] = float(np.mean(k_row[1:S - 1]) / (k_row[S - 1] + 1e-12))
    diag["head_share"] = float((X[S - 1] @ X[S - 1]) / (k_row[S - 1] + 1e-12))
    if et is not None and getattr(args, "et_algo3", False):
        zb = z(S - 1)
        diag["z_cosine"] = float(zb @ oracle / (np.linalg.norm(zb) * np.linalg.norm(oracle) + 1e-12))
        diag["z_norm_ratio"] = float(np.linalg.norm(zb) / (np.linalg.norm(oracle) + 1e-12))
    fname = "value_snapshots_episodes.npz" if episode else "value_snapshots.npz"
    snap = _SNAPSHOTS.setdefault((args.log_dir, fname), {"step": [], "episode": [], "values": [], "credit_trace": [],
                                                         "credit_agent": [], "credit_zb": [], "kernel_row": []})
    for k, v in [("step", t), ("episode", episode), ("values", values), ("credit_trace", credit_trace),
                 ("credit_agent", credit_agent), ("credit_zb", credit_zb), ("kernel_row", k_row)]:
        snap[k].append(v)
    snap.setdefault("reward_scale", []).append(scale)                          # reward normaliser at this moment
    snap.setdefault("raw_mean_q", []).append(float(np.mean(values)) / scale)   # network output before rescaling
    for k in ["trace_diversity", "feature_cosine", "feature_eff_rank", "kernel_spread", "head_share", "z_cosine", "z_norm_ratio"]:
        snap.setdefault("diag_" + k, []).append(diag.get(k, np.nan))
    np.savez_compressed(os.path.join(args.log_dir, fname), true=base.true_values(), chains=base.m, chain_len=n,
                        **{k: np.array(v) for k, v in snap.items()})


import flax.linen as nn  # needed for the class below (qrc.py does not import it)


class OneHotLinearQNetwork(nn.Module):
    """No convolution, no hidden layer, no bias: Q(s) = W x(s) on the flattened observation (tabular for one-hot x)."""
    action_dim: int
    q_channels: int = 0

    @nn.compact
    def __call__(self, x):
        no_batch = x.ndim == 3
        if no_batch:
            x = x[None]
        if self.q_channels:
            x = x[..., :self.q_channels]
        x = x.reshape((x.shape[0], -1))
        x = nn.Dense(self.action_dim, use_bias=False, kernel_init=nn.initializers.zeros, name="Dense_0")(x)
        return x[0] if no_batch else x


def _normalise_obs(env, x):
    """Apply the agent's observation normalisation if it is on (read-only)."""
    try:
        st = env.get_wrapper_attr("obs_stats")
    except AttributeError:
        return x
    return (x - st.mean) / np.sqrt(st.var + 1e-8)


from networks.layer_norm import layer_norm as _layer_norm  # used by MinAtarMLPQNetwork
from networks.ActorCritic import act_funcs as _act_funcs


class MinAtarMLPQNetwork(nn.Module):
    """MinAtar Q network without convolution: flatten -> Dense(hidden) -> activation -> Dense(action_dim)."""
    action_dim: int
    hidden: int
    layer_norm: bool
    activation: str
    kernel_init: Callable

    @nn.compact
    def __call__(self, x):
        no_batch = x.ndim == 3
        if no_batch:
            x = x[None]
        x = x.reshape((x.shape[0], -1))
        x = nn.Dense(self.hidden, kernel_init=self.kernel_init)(x)
        if self.layer_norm:
            x = _layer_norm(x)
        x = _act_funcs[self.activation](x)
        x = nn.Dense(self.action_dim, kernel_init=self.kernel_init, bias_init=nn.initializers.zeros)(x)
        return x[0] if no_batch else x


def _head_name(params):
    keys = [k for k in params["params"] if k.startswith("Dense")]
    return max(keys, key=lambda k: int(k.split("_")[-1]))


def mask_body(update):
    """Zero the update of every layer except the head (used by --freeze_body)."""
    head = _head_name(update)
    return jax.tree_util.tree_map_with_path(
        lambda path, x: x if any(getattr(p, "key", None) == head for p in path) else jnp.zeros_like(x), update)


def load_body(agent_state, path):
    """--init_from: copy all layers except the head from a saved [q params, h params] model file."""
    with open(path, "rb") as f:
        data = f.read()
    tq, th = agent_state.train_state, agent_state.h_state
    src_q, src_h = flax.serialization.from_bytes([tq.params, th.params], data)

    def merge(new, src):
        head = _head_name(new)
        out, s = flax.core.unfreeze(new), flax.core.unfreeze(src)
        copied = []
        for k in out["params"]:
            if k != head:
                out["params"][k] = s["params"][k]
                copied.append(k)
        print(f"  init_from: copied {copied}, kept fresh head {head}")
        return flax.core.freeze(out) if isinstance(new, flax.core.FrozenDict) else out

    q, h = merge(tq.params, src_q), merge(th.params, src_h)
    tq = tq.replace(params=q, opt_state=tq.tx.init(q))
    th = th.replace(params=h, opt_state=th.tx.init(h))
    print(f"Loaded representation from {path}")
    return agent_state._replace(train_state=tq, h_state=th)


def make_env(args, idx, run_name):
    if args.env_type == "atari":
        if args.capture_video and idx == 0:
            env = gym.make(args.env_id, render_mode="rgb_array")
            env = gym.wrappers.RecordVideo(env, f"videos/{run_name}")
        else:
            env = gym.make(args.env_id)
        env = gym.wrappers.RecordEpisodeStatistics(env)

        env = NoopResetEnv(env, noop_max=30)
        env = MaxAndSkipEnv(env, skip=4)
        env = EpisodicLifeEnv(env)
        if "FIRE" in env.unwrapped.get_action_meanings():
            env = FireResetEnv(env)
        env = ClipRewardEnv(env)
        env = gym.wrappers.ResizeObservation(env, (84, 84))
        env = gym.wrappers.GrayScaleObservation(env)
        env = gym.wrappers.FrameStack(env, 4)

        env = RecordEpisodeStatisticsJAX(env)
        # env = StoreEpisodeReturnsAndLengthsJAX(env)

        # Normalization must come after stats for correct results
        # if env_config.normalize_reward:
        env = ScaleRewardJAX(env, gamma=args.gamma)
        # if env_config.normalize_obs:
        env = NormalizeObservationJAX(env)

        env.action_space.seed(args.seed)
        return env
    elif args.env_type == "octax":
        print(f"Creating Octax environment: {args.env_id}")
        env = OctaxToGymAdapter(args.env_id, seed=args.seed)

        env = RecordEpisodeStatisticsJAX(env)
        env = ScaleRewardJAX(env, gamma=args.gamma)
        env = NormalizeObservationJAX(env)

        return env
    elif args.env_type == "minatar":
        print(f"Creating standard Gym Minatar environment: {args.env_id}")
        make_kwargs = {} if args.sticky_action_prob is None else {"sticky_action_prob": args.sticky_action_prob}
        env = gym.make(args.env_id, **make_kwargs)

        # Episode statistics wrapper
        env = RecordEpisodeStatistics(env)
        env = StoreEpisodeReturnsAndLengths(env)
        if args.reward_noise_std > 0:
            env = RewardNoise(env, args.reward_noise_std, seed=args.seed)

        # Normalization must come after stats for correct results
        env = normalization.ScaleReward(env, gamma=args.gamma)
        if args.obs_norm:
            env = normalization.NormalizeObservation(env)

        return env


# TODO make this faster / compatible with jax.jit
class RecordEpisodeStatisticsJAX(gym.Wrapper, gym.utils.RecordConstructorArgs):

    def __init__(self, env: gym.Env, deque_size: int = 100):
        """This wrapper will keep track of cumulative rewards and episode lengths.

        Args:
            env (Env): The environment to apply the wrapper
            deque_size: The size of the buffers :attr:`return_queue` and :attr:`length_queue`
        """
        gym.utils.RecordConstructorArgs.__init__(self, deque_size=deque_size)
        gym.Wrapper.__init__(self, env)

        try:
            self.num_envs = self.get_wrapper_attr("num_envs")
            self.is_vector_env = self.get_wrapper_attr("is_vector_env")
        except AttributeError:
            self.num_envs = 1
            self.is_vector_env = False

        self.episode_count = 0
        self.episode_start_times: jnp.ndarray = None
        self.episode_returns: Optional[jnp.ndarray] = None
        self.episode_lengths: Optional[jnp.ndarray] = None
        self.return_queue = deque(maxlen=deque_size)
        self.length_queue = deque(maxlen=deque_size)

    def reset(self, **kwargs):
        """Resets the environment using kwargs and resets the episode returns and lengths."""
        obs, info = super().reset(**kwargs)
        self.episode_start_times = jnp.full(
            self.num_envs, time.perf_counter(), dtype=jnp.float32
        )
        self.episode_returns = jnp.zeros(self.num_envs, dtype=jnp.float32)
        self.episode_lengths = jnp.zeros(self.num_envs, dtype=jnp.int32)
        return obs, info

    def step(self, action):
        """Steps through the environment, recording the episode statistics."""
        (
            observations,
            rewards,
            terminations,
            truncations,
            infos,
        ) = self.env.step(action)
        assert isinstance(
            infos, dict
        ), f"`info` dtype is {type(infos)} while supported dtype is `dict`. This may be due to usage of other wrappers in the wrong order."
        self.episode_returns += rewards
        self.episode_lengths += 1
        dones = jnp.logical_or(terminations, truncations)
        num_dones = jnp.sum(dones)
        if num_dones:
            # if "episode" in infos or "_episode" in infos:
            #     raise ValueError(
            #         "Attempted to add episode stats when they already exist"
            #     )
            # else:
            #     infos["episode"] = {
            #         "r": jnp.where(dones, self.episode_returns, 0.0),
            #         "l": jnp.where(dones, self.episode_lengths, 0),
            #         "t": jnp.where(
            #             dones,
            #             jnp.round(time.perf_counter() - self.episode_start_times, 6),
            #             0.0,
            #         ),
            #     }
            #     if self.is_vector_env:
            #         infos["_episode"] = jnp.where(dones, True, False)
            self.return_queue.extend(self.episode_returns[dones])
            self.length_queue.extend(self.episode_lengths[dones])
            self.episode_count += num_dones

            self.episode_lengths = self.episode_lengths.at[dones].set(0)
            self.episode_returns = self.episode_returns.at[dones].set(0)
            self.episode_start_times = self.episode_start_times.at[dones].set(
                time.perf_counter()
            )
        return (
            observations,
            rewards,
            terminations,
            truncations,
            infos,
        )


# TODO make this faster / compatible with jax.jit
class SampleMeanStdJAX:
    def __init__(self, shape=()):
        self.mean = jnp.zeros(shape, "float32")
        self.var = jnp.ones(shape, "float32")
        self.p = jnp.ones(shape, "float32")
        self.count = 0

    def update(self, x):
        if self.count == 0:
            self.mean = x
            self.p = jnp.zeros_like(x)
        self.mean, self.var, self.p, self.count = (
            self.update_mean_var_count_from_moments(
                self.mean, self.p, self.count, x * 1.0
            )
        )

    def update_mean_var_count_from_moments(self, mean, p, count, sample):
        new_count = count + 1
        new_mean = mean + (sample - mean) / new_count
        p = p + (sample - mean) * (sample - new_mean)
        new_var = 1 if new_count < 2 else p / (new_count - 1)
        return new_mean, new_var, p, new_count


# TODO make this faster / compatible with jax.jit
class NormalizeObservationJAX(gym.Wrapper, gym.utils.RecordConstructorArgs):
    def __init__(self, env: gym.Env, epsilon: float = 1e-8):
        gym.utils.RecordConstructorArgs.__init__(self, epsilon=epsilon)
        gym.Wrapper.__init__(self, env)
        try:
            self.num_envs = self.get_wrapper_attr("num_envs")
            self.is_vector_env = self.get_wrapper_attr("is_vector_env")
        except AttributeError:
            self.num_envs = 1
            self.is_vector_env = False

        if self.is_vector_env:
            self.obs_stats = SampleMeanStdJAX(shape=self.single_observation_space.shape)
        else:
            self.obs_stats = SampleMeanStdJAX(shape=self.observation_space.shape)
        self.epsilon = epsilon

    def step(self, action):
        obs, rews, terminateds, truncateds, infos = self.env.step(action)
        if self.is_vector_env:
            obs = self.normalize(obs)
        else:
            obs = self.normalize(jnp.array([obs]))[0]
        return obs, rews, terminateds, truncateds, infos

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        if self.is_vector_env:
            return self.normalize(obs), info
        else:
            return self.normalize(jnp.array([obs]))[0], info

    def normalize(self, obs):
        self.obs_stats.update(obs)
        return (obs - self.obs_stats.mean) / jnp.sqrt(self.obs_stats.var + self.epsilon)


# TODO make this faster / compatible with jax.jit
class ScaleRewardJAX(gym.core.Wrapper, gym.utils.RecordConstructorArgs):
    __doc__ = gym.core.Wrapper.__doc__

    def __init__(self, env: gym.Env, gamma: float = 0.99, epsilon: float = 1e-8):
        gym.utils.RecordConstructorArgs.__init__(self, gamma=gamma, epsilon=epsilon)
        gym.Wrapper.__init__(self, env)
        try:
            self.num_envs = self.get_wrapper_attr("num_envs")
            self.is_vector_env = self.get_wrapper_attr("is_vector_env")
        except AttributeError:
            self.num_envs = 1
            self.is_vector_env = False
        self.reward_stats = SampleMeanStdJAX(shape=())
        self.reward_trace = jnp.zeros(self.num_envs)
        self.gamma = gamma
        self.epsilon = epsilon

    def step(self, action):
        obs, rews, terminateds, truncateds, infos = self.env.step(action)
        if not self.is_vector_env:
            rews = jnp.array([rews])
        term = terminateds or truncateds
        self.reward_trace = self.reward_trace * self.gamma * (1 - term) + rews
        rews = self.normalize(rews)
        if not self.is_vector_env:
            rews = rews[0]
        return obs, rews, terminateds, truncateds, infos

    def normalize(self, rews):
        self.reward_stats.update(self.reward_trace)
        return rews / jnp.sqrt(self.reward_stats.var + self.epsilon)


@struct.dataclass
class Config:
    d: dict = struct.field(pytree_node=False)

    def __getattribute__(self, name):
        d = object.__getattribute__(self, "d")
        try:
            return d[name]
        except KeyError:
            return object.__getattribute__(self, name)

    @classmethod
    def from_dict(cls: "Config", d: dict):
        return cls(d)

    @classmethod
    def from_args(cls: "Config", args: Args):
        return cls(vars(args))

    def to_dict(self, expand: bool = True):
        state_dict = flax_struct_to_dict(self)
        return transform_dict(state_dict, expand)


Agent = namedtuple("Agent", ["init_state", "step", "update"])


# ============================================================
# EXPECTED ELIGIBILITY TRACE (ET) PROJECTION  —  z_theta(s) = Theta x(s)
# ============================================================
# NOTE on the fix (see review discussion): the previous version of this file
# built z(s) from a brand-new, independently-encoded, non-linear network fed
# with raw pixels. That violates Algorithm 3 of the ET paper in two ways:
#   (1) z_theta must be a *linear* map of the *same* representation x(s) the
#       Q-network's head already uses (the "predecessor feature trick"), not
#       a fresh non-linear encoder.
#   (2) z(s) must actually replace/augment the eligibility trace used to
#       update the Q-network's weights w — it can't just train its own,
#       disconnected Q-head.
#
# Here, x(s) is obtained "for free" and exactly, with no changes to
# networks/value_networks.py: since the Q-network's head is a linear layer
# q(s, a) = kernel[:, a] . x(s) + bias[a], the gradient d q(s,a)/d kernel[:, a]
# IS x(s). We already compute this gradient (`q_grads`) for the TD update, so
# we just read x(s) out of it instead of recomputing it with a second
# encoder. This class only implements Theta itself: a single linear layer
# mapping x(s) -> one predicted trace-column per action.
class GridQNetwork(nn.Module):
    """Tiny Q-network for the gridworld sanity check. hidden=0 -> q(s,.) = W^T onehot(s) (tabular)."""

    action_dim: int
    hidden: int = 0

    @nn.compact
    def __call__(self, x):
        if self.hidden > 0:
            x = nn.relu(nn.Dense(self.hidden, name="Hid")(x))
        return nn.Dense(self.action_dim, name="Qhead", kernel_init=nn.initializers.zeros, use_bias=False)(x)


class ETProjection(nn.Module):
    """Theta: x(s) in R^{feat_dim}  -->  z_theta(s) in R^{action_dim x feat_dim}

    z_theta(s)[a] approximates E[ eligibility-trace column for action a | S_t = s ],
    i.e. what the accumulated, discounted trace of the head's weight-column for
    action a would look like, whether or not a was actually taken at t. This is
    exactly what buys the "counterfactual" credit assignment ET is for: on any
    single step we only observe (and can only bootstrap towards) the column
    for the action that was actually taken, but the learned z_theta(s) is
    queried for *all* actions when it is used in the Q-update.
    """

    feat_dim: int
    action_dim: int
    count_step: bool = False

    @nn.compact
    def __call__(self, x_s):
        no_batch = x_s.ndim == 1
        if no_batch:
            x_s = x_s[None]
        if self.count_step:  # R42: visits of every input feature (updated by the agent, not by the loss)
            self.param("count", nn.initializers.zeros, (x_s.shape[-1],))
        z = nn.Dense(self.action_dim * self.feat_dim, use_bias=False, name="Theta")(x_s)
        z = z.reshape(z.shape[0], self.action_dim, self.feat_dim)
        if no_batch:
            z = z.squeeze(0)
        return z  # shape (action_dim, feat_dim)


# Map from env_type -> name of the Q-network's final linear Dense submodule.
# This is the split point between the shared representation x(s) (everything
# before it) and the head weights w (this layer) used in Algorithm 3.
_HEAD_NAME_BY_ENV_TYPE = {
    "octax": "Qhead",     # OctaxQNetwork: self.Qhead = nn.Dense(...)
    "atari": "Dense_1",   # AtariQNetwork: nn.Dense(..., name="Dense_1")
    "minatar": "Dense_1", # MinAtarQNetwork: second (unnamed -> auto "Dense_1") Dense
    "gridworld": "Qhead", # GridQNetwork
}


def get_head_name(agent_config) -> str:
    if agent_config.d.get("et_head_name"):
        return agent_config.et_head_name
    try:
        return _HEAD_NAME_BY_ENV_TYPE[agent_config.env_type]
    except KeyError:
        raise ValueError(
            f"Don't know the head submodule name for env_type="
            f"{agent_config.env_type!r}. Print jax.tree_util.tree_structure(q_params) "
            f"to find it and pass --et-head-name explicitly."
        )


###################################################################################
class AgentState(NamedTuple):
    agent_config: Config
    train_state: TrainState
    h_state: TrainState
    h_trace: jnp.ndarray       # scalar trace for h
    grad_h_trace: jnp.ndarray  # gradient trace for h network
    grad_q_trace: jnp.ndarray  # gradient trace for Q network
    # ── ET addition ──
    et_state: TrainState       # ETProjection: Theta, s.t. z_theta(s) = Theta x(s)
    et_y_trace: jnp.ndarray    # persistent mixture trace y_t (Eq. 3), head-kernel shaped


@partial(jax.jit, static_argnames=["action_dim"])
def agent_step(
    agent_state: AgentState,
    obs: jnp.ndarray,
    action_dim: int,
    epsilon: float,
    rng: jax.random.PRNGKey,
):
    params = agent_state.train_state.params
    q = agent_state.train_state.apply_fn(params, obs)
    argmax = jnp.argmax(q)

    rng, rng_e = jax.random.split(rng)

    def random_action_fn(rng_in):
        rng_out, rng_a = jax.random.split(rng_in)
        action = jax.random.randint(rng_a, shape=(), minval=0, maxval=action_dim)
        return action, rng_out

    def greedy_action_fn(rng_in):
        return argmax, rng_in

    action, rng_out = jax.lax.cond(
        jax.random.uniform(rng_e, minval=0.0, maxval=1.0) < epsilon,
        random_action_fn,
        greedy_action_fn,
        rng,
    )
    is_nongreedy = action != argmax
    return action, is_nongreedy, rng_out


def init_agent_state_qrc_agent(
    agent_config: Config, action_dim: int, obs_shape: tuple, rng: jax.random.PRNGKey
):
    net_kwargs = {
        "action_dim": action_dim,
        "layer_norm": agent_config.layer_norm,
        "activation": agent_config.activation,
        "kernel_init": sparse_init(sparsity=agent_config.sparse_init),
    }
    net_arch = agent_config.net_arch
    if net_arch == "mlp":
        net_kwargs["hiddens"] = agent_config.mlp_layers

    train_states = []
    lrs = [agent_config.q_lr, agent_config.h_lr_scale * agent_config.q_lr]
    # one network for q and one for h
    for net in range(2):
        if agent_config.env_type == "atari":
            network = AtariQNetwork(**net_kwargs)
            init_x = jnp.zeros(obs_shape)
        elif agent_config.env_type == "minatar" and agent_config.net_arch == "mlp":
            network = MinAtarMLPQNetwork(action_dim=action_dim, hidden=agent_config.mlp_hidden,
                                         layer_norm=agent_config.layer_norm, activation=agent_config.activation,
                                         kernel_init=net_kwargs["kernel_init"])
            init_x = jnp.zeros(obs_shape)
        elif agent_config.env_type == "minatar" and agent_config.net_arch == "linear":
            network = OneHotLinearQNetwork(action_dim=action_dim, q_channels=agent_config.q_channels)
            init_x = jnp.zeros(obs_shape)
        elif agent_config.env_type == "minatar":
            network = MinAtarQNetwork(**net_kwargs)
            init_x = jnp.zeros(obs_shape)
        elif agent_config.env_type == "octax":
            network = OctaxQNetwork(**net_kwargs)
            init_x = jnp.zeros(obs_shape)
        elif agent_config.env_type == "gridworld":
            network = GridQNetwork(action_dim=action_dim, hidden=agent_config.grid_hidden)
            init_x = jnp.zeros(obs_shape)
        else:
            network = DenseQNetwork(**net_kwargs)
            init_x = jnp.zeros((obs_shape[0], np.prod(obs_shape[1:])))

        rng, _rng = jax.random.split(rng)
        params = network.init(_rng, init_x)

        tx = getattr(optax, agent_config.opt)(lrs[net])

        train_states.append(
            TrainState.create(
                apply_fn=network.apply,
                params=params,
                tx=tx,
            )
        )

    def params_sum(params):
        return sum(
            jax.tree_util.tree_leaves(jax.tree.map(lambda x: np.prod(x.shape), params))
        )

    print(
        f"Total number of params: {params_sum(train_states[0].params) + params_sum(train_states[1].params)}"
    )
    grad_h_trace = jax.tree.map(jnp.zeros_like, train_states[0].params)
    grad_v_trace = jax.tree.map(jnp.zeros_like, train_states[1].params)
    h_trace = 0.0

    # ── Initialise Theta (the ET projection) ──
    # feat_dim must match the *actual* width of x(s), i.e. the input dimension
    # of the Q-network's head layer -- not a separately-chosen hyperparameter,
    # since Theta has to operate on the real x(s) extracted from q_grads.
    q_params = train_states[0].params
    head_name = get_head_name(agent_config)
    head_kernel_shape = q_params["params"][head_name]["kernel"].shape  # (feat_dim, action_dim)
    feat_dim = head_kernel_shape[0]
    assert head_kernel_shape[1] == action_dim, (
        f"Head submodule {head_name!r} kernel shape {head_kernel_shape} does not "
        f"end in action_dim={action_dim}; get_head_name() picked the wrong layer."
    )

    et_module = ETProjection(feat_dim=feat_dim, action_dim=action_dim, count_step=agent_config.et_count_step > 0)
    if agent_config.et_paired_rng:
        _rng = jax.random.fold_in(rng, 7919)   # does not advance the shared RNG stream
    else:
        rng, _rng = jax.random.split(rng)
    theta_in = feat_dim
    if agent_config.et_theta_input == "extra_channels":  # R40c: theta reads the extra channels
        theta_in = int(np.prod(obs_shape[:-1]) * (obs_shape[-1] - agent_config.q_channels))
        print(f"theta input: observation channels {agent_config.q_channels}+ ({theta_in} values)")
    et_params = et_module.init(_rng, jnp.zeros(theta_in))
    et_state = TrainState.create(
        apply_fn=et_module.apply,
        params=et_params,
        tx=getattr(optax, agent_config.opt)(agent_config.et_lr),
    )
    print(f"ET Theta params: {params_sum(et_params)} (feat_dim={feat_dim}, head={head_name!r})")

    et_y_trace = jnp.zeros(head_kernel_shape)  # (feat_dim, action_dim)

    return (
        AgentState(
            agent_config, *train_states,
            h_trace, grad_h_trace, grad_v_trace,
            et_state, et_y_trace,
        ),
        rng,
    )


def update_q_trace(e_tmins1, rho_t, gamma, lamda, grad):
    # e_{t} = rho_t*gamma*lamda*e_{t-1} + grad)
    e_t = jax.tree.map(lambda x, y: (rho_t * gamma * lamda * x) + y, e_tmins1, grad)
    return e_t


def reset_trace(trace):
    return tree.zeros(trace)


def replace_head_kernel(params_like_tree, head_name, new_kernel):
    """Return a copy of `params_like_tree` (anything with the same pytree
    structure as q_params, e.g. an eligibility-trace pytree) with the kernel
    leaf of `head_name` swapped out for `new_kernel`. This is how z_theta(s)
    gets spliced into the trace used for the Q-update: every other leaf
    (conv trunk, Qproj, head bias) keeps using the ordinary instantaneous
    trace untouched -- only the head's weight-column trace is replaced.

    NOTE: this uses jax.tree_util.tree_map_with_path instead of manually
    unfreezing/rebuilding with flax.core.freeze() or type(x)(...). Manual
    rebuilding depends on flax-version-specific behavior for how deeply
    FrozenDict/dict get reconstructed, which is NOT consistent across flax
    versions (this caused a real "Custom node type mismatch" error). Using
    tree_map_with_path walks the tree via its own registered structure and
    only swaps the one target leaf, so the result is guaranteed to have
    exactly the same pytree type/structure as the input, on any flax
    version, with no manual reconstruction at all."""

    def _maybe_replace(path, leaf):
        keys = tuple(getattr(p, "key", getattr(p, "name", None)) for p in path)
        if keys == ("params", head_name, "kernel"):
            return new_kernel
        return leaf

    return jax.tree_util.tree_map_with_path(_maybe_replace, params_like_tree)


## Updates for QRC(λ) agent. Equations (26)-(28) in the paper
@partial(jax.jit, static_argnames=["terminated", "truncated", "is_nongreedy"])
def update_step_qrc_agent(agent_state, transition, terminated, truncated, is_nongreedy):
    obs, action, next_obs, reward = transition

    config = agent_state.agent_config
    train_state = agent_state.train_state
    q_params = train_state.params
    h_params = agent_state.h_state.params
    h_tm1 = agent_state.h_trace
    grad_h_trace_tm1 = agent_state.grad_h_trace
    grad_q_trace_tm1 = agent_state.grad_q_trace

    def get_q(params):
        q = train_state.apply_fn(params, obs)
        return q[action]

    q_grads = jax.grad(get_q)(q_params)

    def get_td_error(params):
        q = train_state.apply_fn(params, obs)
        q_taken = q[action]
        next_q_vect = train_state.apply_fn(params, next_obs)
        td_error = (
            (config.gamma * jnp.max(next_q_vect, axis=-1)) * (1 - terminated)
            + reward
            - q_taken
        )
        return td_error.squeeze(), q_taken  # Ensure scalar output

    (td_error, q_val), td_error_grad = jax.value_and_grad(get_td_error, has_aux=True)(
        q_params
    )

    def get_h(params):
        h = agent_state.h_state.apply_fn(params, obs)
        return h[action]

    h_t, h_grads = jax.value_and_grad(get_h)(h_params)
    rho_t = 1.0  # rho here can either be 1 when a greedy action is taken or zero for non greedy action, and we simply just cut the traces if a non-greedy action is taken. i.e, when rho = 0.
    h_trace_t = (rho_t * config.gamma * config.lamda * h_tm1) + h_t
    grad_h_trace_t = update_q_trace(
        grad_h_trace_tm1, rho_t, config.gamma, config.lamda, h_grads
    )
    grad_q_trace_t = update_q_trace(
        grad_q_trace_tm1, rho_t, config.gamma, config.lamda, q_grads
    )

    # ================================================================
    # EXPECTED ELIGIBILITY TRACE (ET): z_theta(s) = Theta x(s)
    #
    # x(s) is read directly out of q_grads: since the head is a linear layer
    # q(s,a) = kernel[:, a] . x(s) + bias[a], d q(s,a)/d kernel[:, a] IS x(s).
    # No second encoder, no extra forward pass -- this is exactly the
    # "predecessor feature trick" from the ET paper's Atari section, applied
    # to QRC's TDC/GTD2 trace instead of plain Q(lambda).
    #
    # Theta is regressed toward the REAL trace: grad_q_trace_t's own head
    # -kernel column for the action just taken (Proposition 2's empirical-
    # mean argument -- we fit z to samples of the true instantaneous trace).
    #
    # z_theta(s) is then spliced into the trace that is actually used for
    # this step's Q-update (the delta * trace(grad q) term of TDC), for ALL
    # actions -- not just the one taken. That's what buys ET's headline
    # property: states/actions that weren't part of this transition still
    # get updated, because Theta was already trained on earlier visits.
    # ================================================================
    et_state = agent_state.et_state
    head_name = get_head_name(config)
    x_s = q_grads["params"][head_name]["kernel"][:, action]  # = x(s)
    if config.et_theta_input == "extra_channels":  # R40c: theta reads the extra (e.g. state-id) channels
        x_s = jax.lax.stop_gradient(obs[..., config.q_channels:]).reshape(-1)

    et_trace_target = jax.lax.stop_gradient(
        grad_q_trace_t["params"][head_name]["kernel"][:, action]
    )

    # Algorithm 3: e^w_t = rho*gamma*lambda*y_{t-1} + grad  (full matrix)
    y_tm1 = agent_state.et_y_trace
    head_grad_t = q_grads["params"][head_name]["kernel"]  # (feat_dim, action_dim)
    e_w_t = rho_t * config.gamma * config.lamda * y_tm1 + head_grad_t

    raw_head_trace_full = jax.lax.stop_gradient(grad_q_trace_t["params"][head_name]["kernel"])

    def et_loss_fn(et_params):
        z = et_state.apply_fn(et_params, x_s)  # (action_dim, feat_dim)
        if config.et_algo3:
            # whole past trace, all columns (sum over columns of per-column MSE)
            tgt = raw_head_trace_full if config.et_algo3_target == "raw" else jax.lax.stop_gradient(e_w_t)
            if config.et_split:  # past part only: remove this step's gradient from the target
                tgt = tgt - jax.lax.stop_gradient(head_grad_t)
            trace_loss = jnp.sum(jnp.mean((z - tgt.T) ** 2, axis=-1))
        else:
            trace_loss = jnp.mean((z[action] - et_trace_target) ** 2)
        return trace_loss, z

    (et_trace_loss, z_for_update), et_grads = jax.value_and_grad(
        et_loss_fn, has_aux=True
    )(et_state.params)
    if config.et_count_step > 0:  # R42: theta step = 1 / (visits of each input feature) ** et_count_step
        seen = jnp.abs(jax.lax.stop_gradient(x_s))
        visits = et_state.params["params"]["count"] + seen
        row = (head_grad_t.shape[0] / (2.0 * jnp.maximum(jnp.sum(seen ** 2), 1e-8))
               * jnp.maximum(visits, 1.0) ** (-config.et_count_step) / config.et_lr)
        et_grads = {"params": {"Theta": {"kernel": et_grads["params"]["Theta"]["kernel"] * row[:, None]},
                               "count": -seen / config.et_lr}}
    new_et_state = et_state.apply_gradients(grads=et_grads)

    # ── ET(lambda, eta) mixing (Eq. 3): the REAL recursive mixture trace ──
    # y_t = (1-eta) * z_theta(s_t)  +  eta * (gamma*lambda*y_{t-1} + grad_q(s,a))
    # Note y_{t-1} is the PREVIOUS MIXED trace (agent_state.et_y_trace), not
    # the plain instantaneous trace -- this is what makes it a genuine second
    # recursive trace rather than a per-step snapshot blend. eta=0 recovers
    # the pure z_theta(s) substitution (what "ET(lambda)" means in the
    # paper's main experiments); eta=1 recovers plain TD(lambda) (no ET
    # effect on the head at all).
    z_full = jnp.transpose(jax.lax.stop_gradient(z_for_update))  # (feat_dim, action_dim)
    if config.et_zero_theta:
        z_full = jnp.zeros_like(z_full)
    if config.et_split:  # z(S_t) = exact current gradient + predicted past part
        z_full = z_full + head_grad_t
    eta = config.et_eta
    y_t = (1 - eta) * z_full + eta * e_w_t  # stored as y_{t-1} for next step

    if config.et_algo3:
        # Algorithm 3: weight update uses e^w_t directly, never this step's y_t
        # (et_algo3_lag=False is a diagnostic that uses y_t instead)
        z_head_kernel = e_w_t if config.et_algo3_lag else y_t
    else:
        head_trace_full = grad_q_trace_t["params"][head_name]["kernel"]
        y_col = y_t[:, action]
        z_head_kernel = head_trace_full.at[:, action].set(y_col)
    grad_q_trace_for_update = replace_head_kernel(
        grad_q_trace_t, head_name, z_head_kernel
    )

    # update q -- uses the ET-substituted trace instead of the raw
    # instantaneous trace for the delta * trace(grad q) (TDC) term.
    q_update = tree.scale(-h_trace_t, td_error_grad)  # GTD2 update: -trace(h) * ∇δ
    if config.gradient_correction:
        # TDC update: GTD2 + gradient correction
        q_update = tree.add(
            tree.scale(td_error, grad_q_trace_for_update),  # δ * z_theta(s) (head) / trace (rest)
            tree.scale(-h_t, q_grads),  # -h * ∇q
            q_update,
        )
    if config.corr_scale != 1.0 and config.gradient_correction:  # R45: scale only the gradient-correction terms
        _base = tree.scale(td_error, grad_q_trace_for_update)
        q_update = tree.add(_base, tree.scale(config.corr_scale, tree.add(q_update, tree.neg(_base))))
    if config.q_lambda:  # online Watkins Q(lambda): no gradient correction
        q_update = tree.scale(td_error, grad_q_trace_for_update)
    if config.freeze_body:
        q_update = mask_body(q_update)
    q_train_state = train_state.apply_gradients(
        grads=tree.neg(q_update)
    )  # Flip sign because Flax multiplies by -1

    # update h  (TODO/extension: ET is currently only applied to the Q-head's
    # trace, per the paper's "predecessor feature trick" for the linear head.
    # Applying it to h's trace as well is a reasonable next step but is a
    # separate design decision the paper doesn't make for us -- QRC has two
    # traces where Q(lambda) only has one.)
    delta_z_h = tree.scale(td_error, grad_h_trace_t)
    h_h_grad = tree.scale(-h_t, h_grads)
    beta_params = tree.scale(-config.reg_coeff, h_params)

    h_update = jax.tree.map(
        lambda x, y, z: -(x + y + z), delta_z_h, h_h_grad, beta_params
    )

    if config.freeze_body:
        h_update = mask_body(h_update)
    h_train_state = agent_state.h_state.apply_gradients(grads=h_update)

    if terminated or truncated or is_nongreedy:
        h_trace_t = reset_trace(h_trace_t)
        grad_h_trace_t = reset_trace(grad_h_trace_t)
        grad_q_trace_t = reset_trace(grad_q_trace_t)
        y_t = reset_trace(y_t)

    # Calculate L2 norms for logging
    q_update_l2 = optax.global_norm(q_update)
    h_update_l2 = optax.global_norm(h_update)

    metrics = {
        "td_error": td_error,
        "q_val": q_val,
        "h_val": h_t,
        "q_update_l2": q_update_l2,
        "h_update_l2": h_update_l2,
        "et_trace_loss": et_trace_loss,
        "et_z_norm": jnp.linalg.norm(z_for_update[action]),
    }

    return (
        AgentState(
            config,
            q_train_state,
            h_train_state,
            h_trace_t,
            grad_h_trace_t,
            grad_q_trace_t,
            new_et_state,
            y_t,
        ),
        metrics,
    )


QRCAgent = Agent(init_agent_state_qrc_agent, agent_step, update_step_qrc_agent)


###################################################################################


def get_linear_epsilon_schedule(args: Args) -> Callable[[int], float]:
    start_epsilon = args.start_epsilon
    end_epsilon = args.end_epsilon
    assert 0.0 <= end_epsilon <= start_epsilon <= 1.0
    anneal_time = args.explore_frac * args.total_timesteps
    assert anneal_time > 0.0

    def epsilon_schedule(t: int) -> float:
        frac_annealed = min(t / anneal_time, 1.0)
        return (1.0 - frac_annealed) * start_epsilon + frac_annealed * end_epsilon

    return epsilon_schedule


def experiment(args: Args, agent: Agent, run_name: str):
    agent_config = Config.from_args(args)
    rng = jax.random.PRNGKey(args.seed)

    # Create and initialize the environment (single environment, not vectorized)
    env = make_env(args, 0, run_name)
    obs, _ = env.reset(seed=args.seed)
    obs = np.array(obs)  # Convert LazyFrames to numpy array
    episodes = 0
    episode_return = 0.0
    episode_length = 0

    # Initialize the agent
    action_dim = int(env.action_space.n)
    agent_state, rng = agent.init_state(agent_config, action_dim, obs.shape, rng)
    if args.init_from:
        agent_state = load_body(agent_state, args.init_from)
    epsilon_schedule = get_linear_epsilon_schedule(args)

    # Tracking for logging
    start_time = time.time()
    last_log_step = 0

    # List to accumulate all log dictionaries
    all_logs = []
    checkpointing_frequency = args.total_timesteps // args.num_checkpoints

    start_step = 0
    if args.resume:
        checkpoint_path = os.path.join(args.log_dir, "checkpoint.pkl")
        if os.path.exists(checkpoint_path):
            print(f"Loading checkpoint from {checkpoint_path}")
            with open(checkpoint_path, "rb") as f:
                checkpoint_data = pickle.load(f)

            def restore_train_state(current, state_bytes):
                if current is None or state_bytes is None:
                    return current
                params = flax.serialization.from_bytes(
                    current.params, state_bytes["params"]
                )
                opt_state = flax.serialization.from_bytes(
                    current.opt_state, state_bytes["opt_state"]
                )
                return current.replace(
                    params=params, opt_state=opt_state, step=checkpoint_data["step"]
                )

            new_train_state = restore_train_state(
                agent_state.train_state, checkpoint_data["train_state"]
            )
            new_h_state = restore_train_state(
                agent_state.h_state, checkpoint_data["h_state"]
            )

            h_trace = flax.serialization.from_bytes(
                agent_state.h_trace, checkpoint_data["h_trace"]
            )
            grad_h_trace = flax.serialization.from_bytes(
                agent_state.grad_h_trace, checkpoint_data["grad_h_trace"]
            )
            grad_q_trace = flax.serialization.from_bytes(
                agent_state.grad_q_trace, checkpoint_data["grad_q_trace"]
            )

            # Restore ET state if present in checkpoint (backwards compat)
            new_et_state = agent_state.et_state
            if "et_state" in checkpoint_data and checkpoint_data["et_state"] is not None:
                new_et_state = restore_train_state(agent_state.et_state, checkpoint_data["et_state"])
            new_et_y_trace = agent_state.et_y_trace
            if "et_y_trace" in checkpoint_data and checkpoint_data["et_y_trace"] is not None:
                new_et_y_trace = flax.serialization.from_bytes(
                    agent_state.et_y_trace, checkpoint_data["et_y_trace"]
                )

            agent_state = AgentState(
                agent_config=agent_state.agent_config,
                train_state=new_train_state,
                h_state=new_h_state,
                h_trace=h_trace,
                grad_h_trace=grad_h_trace,
                grad_q_trace=grad_q_trace,
                et_state=new_et_state,
                et_y_trace=new_et_y_trace,
            )

            start_step = checkpoint_data["step"] + 1
            rng = checkpoint_data["rng"]
            episodes = checkpoint_data["episodes"]
            episode_return = checkpoint_data["episode_return"]
            episode_length = checkpoint_data["episode_length"]
            print(f"Resumed at step {start_step}")

    for t in range(start_step, args.total_timesteps):
        epsilon = epsilon_schedule(t)
        action, is_nongreedy, rng = agent.step(
            agent_state, obs, action_dim, epsilon, rng
        )
        action = action.item()
        is_nongreedy = is_nongreedy.item()

        next_obs, reward, terminated, truncated, info = env.step(action)
        next_obs = np.array(next_obs)  # Convert LazyFrames to numpy array
        done = terminated or truncated

        episode_return += reward
        episode_length += 1

        # Handle final observation for truncated episodes
        real_next_obs = next_obs.copy()
        # if truncated:
        #     real_next_obs = np.array(
        #         info["final_observation"]
        #     )  # Convert to numpy array

        transition = (obs, action, real_next_obs, reward)

        agent_state, metrics = agent.update(
            agent_state, transition, terminated, truncated, is_nongreedy
        )

        if done:
            episodes += 1
            if args.eval_values and args.snapshot_episodes and str(episodes) in args.snapshot_episodes.split(","):
                save_value_snapshot(env, agent_state, t, args, episode=episodes)

            episode_return = 0.0
            episode_length = 0

            next_obs, info = env.reset()
            next_obs = np.array(next_obs)  # Convert LazyFrames to numpy array

        # Periodic logging every 1000 steps
        if t % 1000 == 0 and t > 0:
            steps_elapsed = t - last_log_step
            sps = int(steps_elapsed / (time.time() - start_time))

            if len(env.get_wrapper_attr("return_queue")) > 0:
                avg_return = np.mean(env.get_wrapper_attr("return_queue"))
                avg_length = np.mean(env.get_wrapper_attr("length_queue"))
            else:
                avg_return = 0.0
                avg_length = 0.0

            # print(
            #     f"Step: {t}, Avg Return: {avg_return:.2f}, Avg Length: {avg_length:.2f}, SPS: {sps}, Epsilon: {epsilon:.3f}"
            # )

            # Create log dictionary
            log_dict = {
                "global_step": t,
                "avg_return": avg_return,
                "avg_length": avg_length,
                "td_loss": float(metrics["td_error"]),
                "q_values": float(metrics["q_val"]),
                "h_values": float(metrics["h_val"]),
                "q_update_l2": float(metrics["q_update_l2"]),
                "h_update_l2": float(metrics["h_update_l2"]),
                "et_trace_loss": float(metrics["et_trace_loss"]),
                "et_z_norm": float(metrics["et_z_norm"]),
                "SPS": sps,
                "epsilon": epsilon,
                "episodes": episodes,
            }
            if args.eval_values:
                log_dict.update(value_error_metrics(env, agent_state))
            if args.eval_values and args.snapshot_every and t % args.snapshot_every == 0:
                save_value_snapshot(env, agent_state, t, args)

            wandb.log(
                {
                    # "global_step": t,
                    "charts/episodic_return": avg_return,
                    "charts/episodic_length": avg_length,
                    "charts/SPS": sps,
                    "charts/epsilon": epsilon,
                    "losses/td_loss": log_dict["td_loss"],
                    "losses/q_values": log_dict["q_values"],
                    "losses/h_values": log_dict["h_values"],
                    "updates/q_update_l2": log_dict["q_update_l2"],
                    "updates/h_update_l2": log_dict["h_update_l2"],
                    "et/trace_loss": log_dict["et_trace_loss"],
                    "et/z_norm": log_dict["et_z_norm"],
                    "episodes": episodes,
                },
                step=t,
            )

            # Accumulate log_dict for CSV export
            all_logs.append(log_dict.copy())

            last_log_step = t
            start_time = time.time()

        # Periodic model checkpointing AND RESUME CHECKPOINT
        if (t % checkpointing_frequency == 0 or t % 10000 == 0) and t > 0:

            def save_train_state(ts):
                if ts is None:
                    return None
                return {
                    "params": flax.serialization.to_bytes(ts.params),
                    "opt_state": flax.serialization.to_bytes(ts.opt_state),
                }

            checkpoint_data = {
                "step": t,
                "train_state": save_train_state(agent_state.train_state),
                "h_state": save_train_state(agent_state.h_state),
                "h_trace": flax.serialization.to_bytes(agent_state.h_trace),
                "grad_h_trace": flax.serialization.to_bytes(agent_state.grad_h_trace),
                "grad_q_trace": flax.serialization.to_bytes(agent_state.grad_q_trace),
                "et_y_trace": flax.serialization.to_bytes(agent_state.et_y_trace),
                "et_state": save_train_state(agent_state.et_state),
                "rng": rng,
                "episodes": episodes,
                "episode_return": episode_return,
                "episode_length": episode_length,
                "wandb_run_id": wandb.run.id if wandb.run else None,
            }

            checkpoint_path = os.path.join(args.log_dir, "checkpoint.pkl")
            tmp_path = checkpoint_path + ".tmp"
            with open(tmp_path, "wb") as f:
                pickle.dump(checkpoint_data, f)
            os.replace(tmp_path, checkpoint_path)
            # print(f"Resume checkpoint saved to {checkpoint_path}")

        # Periodic model checkpointing
        if (
            args.periodic_checkpointing
            and t % checkpointing_frequency == 0
            and t > 0
            and args.save_model
        ):
            model_path = f"{args.log_dir}/checkpoint_{t}.cleanrl_model"
            with open(model_path, "wb") as f:
                f.write(
                    flax.serialization.to_bytes(
                        [agent_state.train_state.params, agent_state.h_state.params]
                    )
                )
            print(f"Checkpoint saved to {model_path}")

        obs = next_obs

    # Final model saving
    if args.save_model:
        model_path = f"{args.log_dir}/{args.exp_name}.cleanrl_model"
        with open(model_path, "wb") as f:
            f.write(
                flax.serialization.to_bytes(
                    [agent_state.train_state.params, agent_state.h_state.params]
                )
            )
        print(f"Final model saved to {model_path}")

    # Save logs to CSV
    if all_logs:
        csv_path = os.path.join(args.log_dir, "training_data.csv")
        with open(csv_path, "w", newline="") as csvfile:
            fieldnames = all_logs[0].keys()
            writer_csv = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer_csv.writeheader()
            writer_csv.writerows(all_logs)
        print(f"Logs saved to: {csv_path}")

    return env


def define_metrics():
    wandb.define_metric("global_step")
    wandb.define_metric("episodes")
    wandb.define_metric("charts/*", step_metric="global_step")


def main(
    experiment: Callable,
    agent: Agent,
    define_metrics: Callable[[None], None],
):
    import tyro

    args = tyro.cli(Args)
    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}"

    args.log_dir = os.path.join(args.log_dir, run_name)
    # Check if SCRATCH environment variable exists
    if "SCRATCH" in os.environ:
        args.log_dir = os.path.join(os.environ["SCRATCH"], "streamRepL", args.log_dir)
        print(f"Using SCRATCH directory for logs: {args.log_dir}")
    os.makedirs(args.log_dir, exist_ok=True)

    wandb_id = wandb.util.generate_id()
    if args.resume:
        checkpoint_path = os.path.join(args.log_dir, "checkpoint.pkl")
        if os.path.exists(checkpoint_path):
            print(f"Found checkpoint to resume: {checkpoint_path}")
            with open(checkpoint_path, "rb") as f:
                checkpoint_data = pickle.load(f)
            wandb_id = checkpoint_data.get("wandb_run_id")

    # Save config to JSON
    import json

    config_path = os.path.join(args.log_dir, "config.json")
    with open(config_path, "w") as f:
        json.dump(vars(args), f, indent=4)
    print(f"Configuration saved to: {config_path}")

    print(f"Run name: {run_name}")

    # TRY NOT TO MODIFY: seeding
    random.seed(args.seed)
    np.random.seed(args.seed)

    if args.track:
        wandb.init(
            project=args.wandb_project_name,
            entity=args.wandb_entity,
            sync_tensorboard=False,
            config=vars(args),
            name=run_name,
            monitor_gym=False,
            save_code=False,
            id=wandb_id,
            resume="allow",
        )
    else:
        wandb.init(mode="disabled")

    define_metrics()

    start_time = time.time()
    env = jax.block_until_ready(experiment(args, agent, run_name))
    end_time = time.time()
    elapsed_time = end_time - start_time
    print(f"Time elapsed: {elapsed_time / 60:.2f} minutes")
    total_steps = args.total_timesteps
    wandb.run.summary["SPS"] = int(total_steps / elapsed_time)
    wandb.finish()


if __name__ == "__main__":
    main(
        experiment,
        QRCAgent,
        define_metrics,
    )