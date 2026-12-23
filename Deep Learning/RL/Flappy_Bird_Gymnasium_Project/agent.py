import argparse
import itertools
import os
import random

import flappy_bird_gymnasium  # noqa: F401 (registers FlappyBird-v0 env)
import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
import yaml

from dqn import DQN
from experience_reply import ReplayMemory

# Auto-select best available hardware
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

RUNS_DIR = "runs"
os.makedirs(RUNS_DIR, exist_ok=True)


class Agent:
    def __init__(self, param_set: str):
        self.param_set = param_set

        with open("parameters.yaml", "r", encoding="utf-8") as f:
            all_params = yaml.safe_load(f)
            if param_set not in all_params:
                raise KeyError(f"Parameter set '{param_set}' not found in parameters.yaml")
            self.params = all_params[param_set]

        self.env_id = self.params["env_id"]
        self.alpha = self.params["alpha"]
        self.gamma = self.params["gamma"]

        self.epsilon_init = self.params["epsilon_init"]
        self.epsilon_min = self.params["epsilon_min"]
        self.epsilon_decay = self.params["epsilon_decay"]

        self.replay_memory_size = self.params["replay_memory_size"]
        self.mini_batch_size = self.params["mini_batch_size"]
        self.learning_starts = self.params.get("learning_starts", 1000)

        self.network_sync_rate = self.params["network_sync_rate"]
        self.hidden_dim = self.params.get("hidden_dim", 256)
        self.enable_double_dqn = self.params.get("enable_double_dqn", True)
        self.reward_threshold = self.params["reward_threshold"]

        # Huber Loss is more stable than MSELoss for RL Q-values
        self.loss_fn = nn.SmoothL1Loss()
        self.optimizer = None

        self.LOG_FILE = os.path.join(RUNS_DIR, f"{self.param_set}.log")
        self.MODEL_FILE = os.path.join(RUNS_DIR, f"{self.param_set}.pt")

    def run(self, is_training: bool = True, render: bool = False) -> None:
        env = gym.make(
            self.env_id,
            render_mode="human" if render else None,
        )

        num_states = env.observation_space.shape[0]
        num_actions = env.action_space.n

        policy_dqn = DQN(num_states, num_actions, self.hidden_dim).to(device)

        if is_training:
            memory = ReplayMemory(self.replay_memory_size)
            epsilon = self.epsilon_init

            target_dqn = DQN(num_states, num_actions, self.hidden_dim).to(device)
            target_dqn.load_state_dict(policy_dqn.state_dict())
            target_dqn.eval()

            self.optimizer = optim.Adam(policy_dqn.parameters(), lr=self.alpha)
            step_count = 0
            best_reward = float("-inf")
        else:
            if not os.path.exists(self.MODEL_FILE):
                raise FileNotFoundError(
                    f"Trained model not found at {self.MODEL_FILE}. Run with --train first."
                )
            policy_dqn.load_state_dict(torch.load(self.MODEL_FILE, map_location=device))
            policy_dqn.eval()
            epsilon = 0.0

        print(f"Running on device: {device} | Mode: {'TRAIN' if is_training else 'EVAL'}")

        try:
            for episode in itertools.count(start=1):
                state, _ = env.reset()
                state = torch.tensor(state, dtype=torch.float32, device=device)

                episode_reward = 0.0
                terminated = False
                truncated = False

                while not (terminated or truncated) and episode_reward < self.reward_threshold:
                    # Epsilon-greedy action selection
                    if is_training and random.random() < epsilon:
                        action = torch.tensor(env.action_space.sample(), dtype=torch.long, device=device)
                    else:
                        with torch.no_grad():
                            q_values = policy_dqn(state.unsqueeze(0))
                            action = q_values.argmax(dim=1).squeeze()

                    next_state, reward, terminated, truncated, _ = env.step(action.item())
                    done = terminated or truncated
                    episode_reward += reward

                    # Keep states & rewards as float32!
                    next_state_tensor = torch.tensor(next_state, dtype=torch.float32, device=device)
                    reward_tensor = torch.tensor(reward, dtype=torch.float32, device=device)

                    if is_training:
                        memory.append((state, action, next_state_tensor, reward_tensor, done))
                        step_count += 1

                        # Train at every step once buffer is warmed up
                        if len(memory) >= max(self.mini_batch_size, self.learning_starts):
                            mini_batch = memory.sample(self.mini_batch_size)
                            self.optimize(mini_batch, policy_dqn, target_dqn)

                            # Periodically sync target network
                            if step_count % self.network_sync_rate == 0:
                                target_dqn.load_state_dict(policy_dqn.state_dict())

                    state = next_state_tensor

                if is_training:
                    epsilon = max(epsilon * self.epsilon_decay, self.epsilon_min)

                    if episode_reward > best_reward:
                        best_reward = episode_reward
                        log_msg = (
                            f"episode={episode} | new_best_reward={best_reward:.2f} | "
                            f"epsilon={epsilon:.4f} | steps={step_count}"
                        )
                        print(f"[SAVED] {log_msg}")
                        with open(self.LOG_FILE, "a", encoding="utf-8") as f:
                            f.write(log_msg + "\n")
                        torch.save(policy_dqn.state_dict(), self.MODEL_FILE)
                    elif episode % 10 == 0:
                        print(
                            f"episode={episode} | reward={episode_reward:.2f} | "
                            f"best={best_reward:.2f} | epsilon={epsilon:.4f}"
                        )
                else:
                    print(f"eval episode={episode} | total_reward={episode_reward:.2f}")

        except KeyboardInterrupt:
            print("\nStopped by user.")
        finally:
            env.close()

    def optimize(
        self,
        mini_batch: list,
        policy_dqn: DQN,
        target_dqn: DQN,
    ) -> None:
        states, actions, next_states, rewards, dones = zip(*mini_batch)

        states = torch.stack(states)
        actions = torch.stack(actions)
        next_states = torch.stack(next_states)
        rewards = torch.stack(rewards)
        dones = torch.tensor(dones, dtype=torch.float32, device=device)

        with torch.no_grad():
            if self.enable_double_dqn:
                # Double DQN: policy network picks action, target network evaluates it
                best_next_actions = policy_dqn(next_states).argmax(dim=1)
                next_q_values = target_dqn(next_states).gather(
                    dim=1, index=best_next_actions.unsqueeze(1)
                ).squeeze(1)
            else:
                next_q_values = target_dqn(next_states).max(dim=1)[0]

            target_q = rewards + (1.0 - dones) * self.gamma * next_q_values

        current_q = policy_dqn(states).gather(dim=1, index=actions.unsqueeze(1)).squeeze(1)

        loss = self.loss_fn(current_q, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        # Prevent exploding gradients
        torch.nn.utils.clip_grad_norm_(policy_dqn.parameters(), max_norm=10.0)
        self.optimizer.step()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train or evaluate Flappy Bird DQN agent.")
    parser.add_argument("hyperparameters", help="Parameter set name from parameters.yaml")
    parser.add_argument("--train", action="store_true", help="Run in training mode")
    parser.add_argument("--render", action="store_true", help="Render game window")
    args = parser.parse_args()

    agent = Agent(param_set=args.hyperparameters)

    if args.train:
        agent.run(is_training=True, render=args.render)
    else:
        agent.run(is_training=False, render=True)
