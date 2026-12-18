"""Cell Arena 학생 에이전트 — 이 파일 하나가 학습 코드이자 제출물이다.

    학습   python agents/skeleton/agent.py                     (같은 폴더의 config.yaml)
           python agents/skeleton/agent.py --config dqn.yaml
    점검   python scripts/check_agent.py agents/skeleton/agent.py
    제출   이 파일(<이름>.py) + 가중치 파일(weights)

DQN 구현 구성
    ① 입출력 형태     obs_spec / action_spec
    ② 모델           setup()       인코더 + 알고리즘별 머리 (DQN / Dueling DQN / PPO)
    ③ 전처리·피처     preprocess()
    ④ 행동 선택       policy()
    ⑤ 보상           reward()
    ⑥ 학습 루프       train()       데이터 흐름(버퍼·업데이트 주기)과 로그(wandb)
고칠 수 없는 것: __init__, act, save, load — StudentAgent 가 정한다 (재정의하면 불러올 때 오류)
API 설명: agents/skeleton/README.md
"""

from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

import numpy as np
import torch
import wandb

from cell_arena import ActionSpec, Config, Events, Observation, ObsSpec, StudentAgent, load_config, make_env


class MyAgent(StudentAgent):
    # ⓪ 대결에 나갈 이름·색·가중치 파일 (가중치는 이 파일과 같은 폴더에 저장되고 대결 때 여기서 불러온다)
    name = "my_agent"
    color = (90, 160, 250)  # (R, G, B) 또는 "#5aa0fa"
    weights = "my_agent.pt"

    # ① 입출력 형태
    #   관측  "state": self_state (B, 5) + objects (B, M, 7) + mask (B, M)
    #         "image": self_state (B, 5) + image (B, 5, R, R) uint8 0/1 — [food, black_hole, white_hole, other_cell, self]
    #   액션  "discrete": (B,) ∈ [0, 18)  /  "multibinary": (B, 5)  /  "continuous": (B, 3) [θ, move, dash]
    obs_spec = ObsSpec(mode="state", max_objects=32)
    action_spec = ActionSpec(mode="discrete")

    # ② 모델 — self.cfg (config.yaml), self.device (cuda > mps > cpu) 가 준비된 뒤 호출된다.
    #    속성으로 둔 torch.nn.Module 은 모두 save() 에 저장되고, load() 는 여기서 모델을 다시 만든 뒤 가중치를 채운다.
    def setup(self) -> None:
        hidden = int(self.cfg.get("hidden_dim", 256))
        # 객체별 7개 피처와 유효 마스크를 함께 펼친다.
        self.input_dim = 5 + self.obs_spec.max_objects * 8
        self.net = torch.nn.Sequential(
            torch.nn.Linear(self.input_dim, hidden),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden, hidden),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden, 18),
        ).to(self.device)
        self.epsilon = float(self.cfg.get("epsilon_start", 1.0))
        self.rng = np.random.default_rng(self.cfg.get("seed", 0))

    # ③ 전처리·피처 엔지니어링 — 관측 (NumPy, 배치 우선) → 신경망 입력 (torch.Tensor, self.device)
    #    - 원시 값이라 스케일이 제각각이다 (크기 100~4000, 좌표 0~100, 속도 약 ±2, 객체 dx·dy 는 시야 ±25)
    #    - 다른 세포의 속도는 관측에 없다 → 여러 프레임을 쌓거나 RNN (기억은 reset 에서 지운다)
    #    - objects 는 거리순이라 가까운 순위가 바뀌면 같은 객체가 다른 자리로 옮겨 간다
    def preprocess(self, obs: Observation) -> torch.Tensor:
        return torch.as_tensor(self.features(obs), dtype=torch.float32, device=self.device)

    @staticmethod
    def features(obs: Observation) -> np.ndarray:
        """CPU 버퍼에 넣을 피처는 GPU를 경유하지 않고 만든다."""
        self_state = np.asarray(obs.self_state, dtype=np.float32) / np.array(
            [4000.0, 100.0, 100.0, 2.0, 2.0], dtype=np.float32
        )
        objects = np.asarray(obs.objects, dtype=np.float32) / np.array(
            [25.0, 25.0, 13.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32
        )
        mask = np.asarray(obs.mask, dtype=bool)
        objects = np.where(mask[..., None], objects, 0.0)
        features = np.concatenate(
            [self_state, objects.reshape(len(self_state), -1), mask.astype(np.float32)], axis=1
        )
        return features

    # ④ 행동 선택 — explore=True: 학습 중 탐색 (ε-greedy, 확률적 샘플링 ...), False: 대결에서 쓰는 행동
    def policy(self, x: torch.Tensor, explore: bool) -> np.ndarray:
        with torch.no_grad():
            actions = self.net(x).argmax(dim=1).cpu().numpy()
        if explore:
            random_mask = self.rng.random(len(actions)) < self.epsilon
            actions[random_mask] = self.rng.integers(18, size=int(random_mask.sum()))
        return actions

    # (선택) 기억 초기화 — 에피소드 시작·리스폰·대결 시작 때 done=True 인 배치 원소
    def reset(self, done: np.ndarray) -> None:
        pass

    # ⑤ 보상 — 내 세포의 사건(events)과 관측(obs)만 쓸 수 있다. 각 (B,)
    #    size_before, size_after, food_mass, white_hole, black_hole, dash_cost, kills, kill_mass, died, won, t
    def reward(self, events: Events, obs: Observation) -> np.ndarray:
        # 먹이·사냥·홀·돌진의 질량 변화를 반영하고 사망과 승리에 별도 보상을 준다.
        return (events.size_after - events.size_before) / 100.0 - 1.0 * events.died + 5.0 * events.won


class ReplayBuffer:
    """전처리한 전이를 CPU 메모리에 보관하는 고정 크기 순환 버퍼."""

    def __init__(self, capacity: int, input_dim: int, seed: int) -> None:
        self.capacity = capacity
        self.states = np.empty((capacity, input_dim), dtype=np.float32)
        self.next_states = np.empty_like(self.states)
        self.actions = np.empty(capacity, dtype=np.int64)
        self.rewards = np.empty(capacity, dtype=np.float32)
        self.terminated = np.empty(capacity, dtype=bool)
        self.position = 0
        self.size = 0
        self.rng = np.random.default_rng(seed)

    def add(self, states, actions, rewards, next_states, terminated) -> None:
        # 한 번에 capacity보다 많은 전이가 들어오면 최신 전이만 보존한다.
        count = min(len(actions), self.capacity)
        indices = (self.position + np.arange(count)) % self.capacity
        for destination, source in (
            (self.states, states), (self.actions, actions), (self.rewards, rewards),
            (self.next_states, next_states), (self.terminated, terminated),
        ):
            destination[indices] = source[-count:]
        self.position = (self.position + count) % self.capacity
        self.size = min(self.size + count, self.capacity)

    def sample(self, batch_size: int, device):
        indices = self.rng.integers(self.size, size=batch_size)
        return tuple(torch.as_tensor(array[indices], device=device) for array in (
            self.states, self.actions, self.rewards, self.next_states, self.terminated
        ))


# ⑥ 학습 루프 — 주기는 아래 주석에 명시한 단위를 사용한다.
def train(cfg: Config) -> None:
    seed = int(cfg.get("seed", 0))
    torch.manual_seed(seed)
    agent = MyAgent(cfg)
    print(f"[DQN] 학습 장치: {agent.device}", flush=True)
    batch_size = int(cfg.get("batch_size", 256))
    capacity = int(cfg.get("buffer_size", 100_000))
    learning_starts = int(cfg.get("learning_starts", 10_000))  # 전이 수
    train_frequency = int(cfg.get("train_frequency", 1))  # 배치 환경 스텝 수
    target_interval = int(cfg.get("target_update_interval", 1000))  # 옵티마이저 업데이트 수
    log_interval = int(cfg.get("log_interval", 10_000))  # 전이 수
    decay_samples = int(cfg.get("epsilon_decay_samples", 1_000_000))
    if min(batch_size, capacity, train_frequency, target_interval, log_interval, decay_samples) <= 0:
        raise ValueError("DQN 버퍼·배치 크기와 각 주기는 양수여야 한다")
    if capacity < batch_size:
        raise ValueError("buffer_size는 batch_size 이상이어야 한다")
    gamma = float(cfg.get("gamma", 0.99))
    epsilon_start = float(cfg.get("epsilon_start", 1.0))
    epsilon_end = float(cfg.get("epsilon_end", 0.05))
    optimizer = torch.optim.Adam(agent.net.parameters(), lr=float(cfg.get("lr", 3e-4)))
    # 타깃은 학습에만 필요하므로 제출 모델의 속성으로 저장하지 않는다.
    target = copy.deepcopy(agent.net).eval()
    target.requires_grad_(False)
    buffer = ReplayBuffer(capacity, agent.input_dim, seed)
    env = make_env(cfg, agent)
    run = wandb.init(project="cell-arena", name=agent.name, config=cfg.to_dict())
    samples = steps = updates = 0
    next_log = log_interval
    started = time.perf_counter()
    window_started = started
    episode_returns = np.zeros(cfg.num_envs, dtype=np.float64)
    episode_lengths = np.zeros(cfg.num_envs, dtype=np.int64)
    completed_returns, completed_lengths = [], []
    reward_sum = deaths = wins = window_samples = 0
    metrics = {}
    try:
        obs = env.reset()
        agent.reset(np.ones(cfg.num_envs, dtype=bool))
        while samples < cfg.total_samples:
            fraction = min(samples / decay_samples, 1.0)
            agent.epsilon = epsilon_start + fraction * (epsilon_end - epsilon_start)
            features = agent.features(obs)
            state = torch.as_tensor(features, device=agent.device)
            action = agent.policy(state, explore=True)
            out = env.step(action)
            reward = agent.reward(out.events, out.final_obs)
            buffer.add(features, action, reward,
                       agent.features(out.final_obs), out.terminated)
            samples += cfg.num_envs
            steps += 1
            # 시간 제한은 final_obs로 부트스트랩한다. 사망도 리스폰 후 계속된다.
            if buffer.size >= batch_size and samples >= learning_starts and steps % train_frequency == 0:
                states, actions, rewards, next_states, terminated = buffer.sample(batch_size, agent.device)
                with torch.no_grad():
                    expected = rewards + gamma * (~terminated).float() * target(next_states).max(dim=1).values
                predicted = agent.net(states).gather(1, actions[:, None]).squeeze(1)
                loss = torch.nn.functional.smooth_l1_loss(predicted, expected)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(agent.net.parameters(), float(cfg.get("max_grad_norm", 10.0)))
                optimizer.step()
                updates += 1
                if updates % target_interval == 0:
                    target.load_state_dict(agent.net.state_dict())
                metrics = {"train/loss": loss.detach(), "train/q_mean": predicted.detach().mean()}

            done = out.terminated | out.truncated
            episode_returns += reward
            episode_lengths += 1
            completed_returns.extend(episode_returns[done].tolist())
            completed_lengths.extend(episode_lengths[done].tolist())
            episode_returns[done] = 0
            episode_lengths[done] = 0
            reward_sum += float(reward.sum())
            deaths += int(out.events.died.sum())
            wins += int(out.events.won.sum())
            window_samples += cfg.num_envs
            if samples >= next_log or samples >= cfg.total_samples:
                now = time.perf_counter()
                recent_speed = window_samples / max(now - window_started, 1e-6)
                log = {
                    **{key: value.item() for key, value in metrics.items()}, "train/epsilon": agent.epsilon, "train/updates": updates,
                    "train/buffer_size": buffer.size, "reward/mean": reward_sum / window_samples,
                    "events/deaths": deaths, "events/wins": wins,
                    "state/mean_size": float(out.final_obs.self_state[:, 0].mean()),
                    "perf/samples_per_second": samples / max(now - started, 1e-6),
                    "perf/recent_samples_per_second": recent_speed,
                }
                if completed_returns:
                    log.update({"episode/return": float(np.mean(completed_returns)),
                                "episode/length": float(np.mean(completed_lengths))})
                run.log(log, step=samples)
                print(f"[DQN] {samples:,}/{cfg.total_samples:,} samples | "
                      f"{recent_speed:,.0f} samples/s (최근 구간) | "
                      f"epsilon={agent.epsilon:.3f} | updates={updates:,}", flush=True)
                window_started = now
                completed_returns.clear()
                completed_lengths.clear()
                reward_sum = deaths = wins = window_samples = 0
                next_log = samples + log_interval
            agent.reset(done | out.events.died)
            obs = out.obs
        agent.save()
    finally:
        run.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cell Arena 학생 에이전트 학습")
    parser.add_argument("--config", default=Path(__file__).with_name("config.yaml"), help="YAML 설정 파일")
    train(load_config(parser.parse_args().config))
