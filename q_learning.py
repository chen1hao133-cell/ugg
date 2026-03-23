import numpy as np
import pickle
import os
from typing import Tuple, Dict, Any, Optional
import matplotlib.pyplot as plt


class QLearning:
    def __init__(
        self,
        state_space_shape: Tuple[int, ...] = (8, 2, 2, 2, 4, 3, 3, 2),
        action_space: int = 3,
        learning_rate: float = 0.1,
        discount_factor: float = 0.95,
        exploration_rate: float = 1.0,
        exploration_decay: float = 0.995,
        min_exploration_rate: float = 0.01,
    ):
        """
        Q-Learning implementation for Snake game.

        Args:
            state_space_shape: Tuple defining dimensions of each state feature
            action_space: Number of possible actions (0=straight, 1=left, 2=right)
            learning_rate: Alpha, how much we update Q-values
            discount_factor: Gamma, importance of future rewards
            exploration_rate: Epsilon, probability of random action
            exploration_decay: Rate at which epsilon decays
            min_exploration_rate: Minimum exploration rate
        """
        self.state_space_shape = state_space_shape
        self.action_space = action_space
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.exploration_rate = exploration_rate
        self.initial_exploration_rate = exploration_rate
        self.exploration_decay = exploration_decay
        self.min_exploration_rate = min_exploration_rate

        # Initialize Q-table with zeros
        self.q_table = np.zeros(state_space_shape + (action_space,), dtype=np.float32)

        # Statistics
        self.episode_rewards = []
        self.episode_lengths = []
        self.episode_scores = []
        self.exploration_rates = []

        # Performance tracking
        self.total_steps = 0
        self.total_episodes = 0

    def get_action(self, state: Tuple[int, ...]) -> int:
        """
        Get action for given state using epsilon-greedy policy.

        Args:
            state: Tuple representing current state

        Returns:
            action: 0, 1, or 2
        """
        # Convert state tuple to indices
        indices = state

        # Exploration: random action
        if np.random.random() < self.exploration_rate:
            return np.random.randint(self.action_space)

        # Exploitation: best action from Q-table
        q_values = self.q_table[indices]
        # If multiple actions have same Q-value, choose randomly among them
        max_q = np.max(q_values)
        best_actions = np.where(q_values == max_q)[0]
        return np.random.choice(best_actions)

    def update(
        self,
        state: Tuple[int, ...],
        action: int,
        reward: float,
        next_state: Tuple[int, ...],
        done: bool,
    ):
        """
        Update Q-table using Q-learning formula.

        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
            done: Whether episode terminated
        """
        # Convert states to indices
        state_idx = state
        next_state_idx = next_state

        # Current Q-value
        current_q = self.q_table[state_idx + (action,)]

        # Maximum Q-value for next state
        if done:
            next_max_q = 0.0
        else:
            next_max_q = np.max(self.q_table[next_state_idx])

        # Q-learning update
        new_q = current_q + self.learning_rate * (
            reward + self.discount_factor * next_max_q - current_q
        )
        self.q_table[state_idx + (action,)] = new_q

        # Update statistics
        self.total_steps += 1

    def decay_exploration(self):
        """Decay exploration rate."""
        self.exploration_rate = max(
            self.min_exploration_rate, self.exploration_rate * self.exploration_decay
        )

    def record_episode(self, total_reward: float, episode_length: int, score: int):
        """Record episode statistics."""
        self.episode_rewards.append(total_reward)
        self.episode_lengths.append(episode_length)
        self.episode_scores.append(score)
        self.exploration_rates.append(self.exploration_rate)
        self.total_episodes += 1

        # Decay exploration after each episode
        self.decay_exploration()

    def get_stats(self) -> Dict[str, Any]:
        """Get current statistics."""
        if len(self.episode_scores) == 0:
            return {
                "avg_score": 0,
                "avg_reward": 0,
                "avg_length": 0,
                "exploration_rate": self.exploration_rate,
                "total_episodes": self.total_episodes,
                "total_steps": self.total_steps,
            }

        recent_window = min(100, len(self.episode_scores))

        return {
            "avg_score": np.mean(self.episode_scores[-recent_window:]),
            "avg_reward": np.mean(self.episode_rewards[-recent_window:]),
            "avg_length": np.mean(self.episode_lengths[-recent_window:]),
            "exploration_rate": self.exploration_rate,
            "total_episodes": self.total_episodes,
            "total_steps": self.total_steps,
            "max_score": np.max(self.episode_scores) if self.episode_scores else 0,
            "recent_max_score": np.max(self.episode_scores[-recent_window:])
            if self.episode_scores
            else 0,
        }

    def save(self, filepath: str):
        """Save Q-table and statistics to file."""
        save_dict = {
            "q_table": self.q_table,
            "episode_rewards": self.episode_rewards,
            "episode_lengths": self.episode_lengths,
            "episode_scores": self.episode_scores,
            "exploration_rates": self.exploration_rates,
            "total_steps": self.total_steps,
            "total_episodes": self.total_episodes,
            "exploration_rate": self.exploration_rate,
            "params": {
                "state_space_shape": self.state_space_shape,
                "action_space": self.action_space,
                "learning_rate": self.learning_rate,
                "discount_factor": self.discount_factor,
                "initial_exploration_rate": self.initial_exploration_rate,
                "exploration_decay": self.exploration_decay,
                "min_exploration_rate": self.min_exploration_rate,
            },
        }

        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, "wb") as f:
            pickle.dump(save_dict, f)

        print(f"Saved model to {filepath}")

    def load(self, filepath: str):
        """Load Q-table and statistics from file."""
        if not os.path.exists(filepath):
            print(f"File {filepath} not found. Starting fresh.")
            return

        with open(filepath, "rb") as f:
            save_dict = pickle.load(f)

        self.q_table = save_dict["q_table"]
        self.episode_rewards = save_dict["episode_rewards"]
        self.episode_lengths = save_dict["episode_lengths"]
        self.episode_scores = save_dict["episode_scores"]
        self.exploration_rates = save_dict["exploration_rates"]
        self.total_steps = save_dict["total_steps"]
        self.total_episodes = save_dict["total_episodes"]
        self.exploration_rate = save_dict["exploration_rate"]

        # Verify parameters match
        params = save_dict["params"]
        if (
            self.state_space_shape != params["state_space_shape"]
            or self.action_space != params["action_space"]
        ):
            print("Warning: State/action space mismatch. Creating new Q-table.")
            self.q_table = np.zeros(
                self.state_space_shape + (self.action_space,), dtype=np.float32
            )

        print(f"Loaded model from {filepath}")
        print(f"  Episodes: {self.total_episodes}, Steps: {self.total_steps}")
        print(
            f"  Best score: {np.max(self.episode_scores) if self.episode_scores else 0}"
        )

    def plot_training_progress(self, save_path: Optional[str] = None):
        """Plot training progress metrics."""
        if len(self.episode_scores) < 10:
            print("Not enough episodes to plot.")
            return

        fig, axes = plt.subplots(2, 2, figsize=(12, 10))

        # Episode scores
        axes[0, 0].plot(self.episode_scores, alpha=0.6, label="Episode Score")

        # Moving average of scores
        window_size = min(100, len(self.episode_scores) // 10)
        if window_size > 1:
            moving_avg = np.convolve(
                self.episode_scores, np.ones(window_size) / window_size, mode="valid"
            )
            axes[0, 0].plot(
                range(window_size - 1, len(self.episode_scores)),
                moving_avg,
                "r-",
                label=f"Moving Avg ({window_size} eps)",
            )

        axes[0, 0].set_xlabel("Episode")
        axes[0, 0].set_ylabel("Score")
        axes[0, 0].set_title("Training Scores")
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)

        # Episode rewards
        axes[0, 1].plot(self.episode_rewards, alpha=0.6, label="Total Reward")

        if window_size > 1:
            moving_avg_reward = np.convolve(
                self.episode_rewards, np.ones(window_size) / window_size, mode="valid"
            )
            axes[0, 1].plot(
                range(window_size - 1, len(self.episode_rewards)),
                moving_avg_reward,
                "r-",
                label=f"Moving Avg ({window_size} eps)",
            )

        axes[0, 1].set_xlabel("Episode")
        axes[0, 1].set_ylabel("Total Reward")
        axes[0, 1].set_title("Episode Rewards")
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)

        # Episode lengths
        axes[1, 0].plot(self.episode_lengths, alpha=0.6, label="Episode Length")

        if window_size > 1:
            moving_avg_length = np.convolve(
                self.episode_lengths, np.ones(window_size) / window_size, mode="valid"
            )
            axes[1, 0].plot(
                range(window_size - 1, len(self.episode_lengths)),
                moving_avg_length,
                "r-",
                label=f"Moving Avg ({window_size} eps)",
            )

        axes[1, 0].set_xlabel("Episode")
        axes[1, 0].set_ylabel("Steps")
        axes[1, 0].set_title("Episode Lengths")
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)

        # Exploration rate
        axes[1, 1].plot(self.exploration_rates, "g-", alpha=0.8)
        axes[1, 1].set_xlabel("Episode")
        axes[1, 1].set_ylabel("Exploration Rate (ε)")
        axes[1, 1].set_title("Exploration Rate Decay")
        axes[1, 1].grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"Saved plot to {save_path}")

        return fig

    def analyze_q_table(self):
        """Analyze and print Q-table statistics."""
        print("\n=== Q-Table Analysis ===")
        print(f"Shape: {self.q_table.shape}")
        print(f"Total entries: {np.prod(self.q_table.shape):,}")

        # Count non-zero entries
        non_zero = np.count_nonzero(self.q_table)
        zero_entries = np.prod(self.q_table.shape) - non_zero
        print(
            f"Non-zero entries: {non_zero:,} ({non_zero / np.prod(self.q_table.shape) * 100:.1f}%)"
        )
        print(
            f"Zero entries: {zero_entries:,} ({zero_entries / np.prod(self.q_table.shape) * 100:.1f}%)"
        )

        # Q-value statistics
        if non_zero > 0:
            q_values = self.q_table[self.q_table != 0]
            print(f"Q-value range: [{np.min(q_values):.3f}, {np.max(q_values):.3f}]")
            print(f"Q-value mean: {np.mean(q_values):.3f}")
            print(f"Q-value std: {np.std(q_values):.3f}")

        # State visitation (approximate)
        visited_states = np.any(self.q_table != 0, axis=-1)
        visited_count = np.sum(visited_states)
        total_states = np.prod(self.state_space_shape)
        print(
            f"Visited states: {visited_count:,} / {total_states:,} ({visited_count / total_states * 100:.1f}%)"
        )


def create_state_space_shape():
    """Helper function to create state space shape tuple."""
    return (8, 2, 2, 2, 4, 3, 3, 2)


if __name__ == "__main__":
    # Test Q-learning agent
    agent = QLearning(
        state_space_shape=create_state_space_shape(),
        action_space=3,
        learning_rate=0.1,
        discount_factor=0.95,
        exploration_rate=1.0,
        exploration_decay=0.995,
        min_exploration_rate=0.01,
    )

    print("Q-Learning Agent initialized.")
    print(f"Q-table shape: {agent.q_table.shape}")
    print(f"Total Q-values: {np.prod(agent.q_table.shape):,}")

    # Test action selection
    test_state = (0, 0, 0, 0, 0, 0, 0, 0)
    action = agent.get_action(test_state)
    print(f"Test action for state {test_state}: {action}")

    # Test Q-table analysis
    agent.analyze_q_table()
