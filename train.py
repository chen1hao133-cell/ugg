import argparse
import time
import os
import sys
import pygame
from pathlib import Path

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from snake_game import SnakeGame
from q_learning import QLearning, create_state_space_shape


def train(args):
    """Train Q-learning agent on Snake game."""

    # Create directories
    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(args.plot_dir, exist_ok=True)

    # Initialize game and agent
    print("Initializing Snake Game...")
    game = SnakeGame(grid_size=args.grid_size)

    print("Initializing Q-Learning Agent...")
    agent = QLearning(
        state_space_shape=create_state_space_shape(),
        action_space=3,
        learning_rate=args.learning_rate,
        discount_factor=args.discount_factor,
        exploration_rate=args.exploration_rate,
        exploration_decay=args.exploration_decay,
        min_exploration_rate=args.min_exploration_rate,
    )

    # Load existing model if specified
    if args.load_model and os.path.exists(args.model_path):
        print(f"Loading model from {args.model_path}...")
        agent.load(args.model_path)

    # Training statistics
    best_score = 0
    start_time = time.time()

    print(f"\nStarting training for {args.episodes} episodes...")
    print("=" * 60)

    for episode in range(1, args.episodes + 1):
        # Reset environment
        state = game.reset()
        total_reward = 0
        episode_length = 0
        done = False

        # Episode loop
        while not done:
            # Get action from agent
            action = agent.get_action(state)

            # Take step in environment
            next_state, reward, done, info = game.step(action)

            # Update agent
            agent.update(state, action, reward, next_state, done)

            # Update statistics
            total_reward += reward
            episode_length += 1
            state = next_state

            # Render if enabled (slows down training significantly)
            if args.render and episode % args.render_every == 0:
                game.render(fps=args.fps, show_danger=args.show_danger)

                # Check for quit event
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        print("\nTraining interrupted by user.")
                        agent.save(args.model_path)
                        game.close()
                        return

        # Record episode statistics
        agent.record_episode(total_reward, episode_length, game.score)

        # Update best score
        if game.score > best_score:
            best_score = game.score

        # Print progress
        if episode % args.print_every == 0:
            stats = agent.get_stats()
            elapsed = time.time() - start_time
            eps = episode / elapsed if elapsed > 0 else 0

            print(
                f"Episode {episode:5d}/{args.episodes} | "
                f"Score: {game.score:3d} | "
                f"Length: {episode_length:4d} | "
                f"Reward: {total_reward:7.2f} | "
                f"ε: {agent.exploration_rate:.4f} | "
                f"Avg Score: {stats['avg_score']:5.1f} | "
                f"EPS: {eps:.1f}"
            )

        # Save model periodically
        if episode % args.save_every == 0:
            agent.save(args.model_path)

            # Plot progress
            plot_path = os.path.join(args.plot_dir, f"progress_ep{episode:05d}.png")
            agent.plot_training_progress(plot_path)

            # Save a backup
            backup_path = os.path.join(args.save_dir, f"backup_ep{episode:05d}.pkl")
            agent.save(backup_path)

    # Training completed
    print("\n" + "=" * 60)
    print("Training completed!")

    # Final save
    agent.save(args.model_path)

    # Final plot
    final_plot_path = os.path.join(args.plot_dir, "training_progress_final.png")
    agent.plot_training_progress(final_plot_path)

    # Print final statistics
    print("\n=== Final Statistics ===")
    stats = agent.get_stats()
    print(f"Total episodes: {stats['total_episodes']}")
    print(f"Total steps: {stats['total_steps']}")
    print(f"Best score: {best_score}")
    print(f"Recent avg score: {stats['avg_score']:.1f}")
    print(f"Final exploration rate: {stats['exploration_rate']:.4f}")

    elapsed = time.time() - start_time
    print(f"\nTotal time: {elapsed:.1f}s ({elapsed / 60:.1f}min)")
    print(f"Average time per episode: {elapsed / args.episodes:.2f}s")

    # Q-table analysis
    agent.analyze_q_table()

    # Demo final policy
    if args.demo_final:
        demo_agent(agent, game, episodes=5, fps=10)

    game.close()
    return agent


def demo_agent(agent, game, episodes=5, fps=10):
    """Demonstrate agent's learned policy."""
    import numpy as np

    print(f"\n=== Demonstrating learned policy for {episodes} episodes ===")

    demo_scores = []

    for episode in range(1, episodes + 1):
        state = game.reset()
        done = False
        total_reward = 0

        while not done:
            # Use greedy policy (no exploration)
            exploration_rate_backup = agent.exploration_rate
            agent.exploration_rate = 0.0

            action = agent.get_action(state)

            agent.exploration_rate = exploration_rate_backup

            # Take step
            next_state, reward, done, info = game.step(action)

            # Render
            game.render(fps=fps, show_danger=False)

            # Update
            total_reward += reward
            state = next_state

        demo_scores.append(game.score)
        print(f"Demo episode {episode}: Score = {game.score}, Steps = {game.steps}")

    print(f"\nDemo summary:")
    print(f"  Average score: {np.mean(demo_scores):.1f}")
    print(f"  Max score: {np.max(demo_scores)}")
    print(f"  Min score: {np.min(demo_scores)}")


def evaluate_random_baseline(game, episodes=100):
    """Evaluate random policy as baseline."""
    import numpy as np

    print("\n=== Evaluating Random Policy Baseline ===")

    scores = []
    steps_list = []

    for episode in range(episodes):
        game.reset()
        done = False

        while not done:
            # Random action
            action = np.random.randint(3)
            _, _, done, _ = game.step(action)

        scores.append(game.score)
        steps_list.append(game.steps)

        if (episode + 1) % 20 == 0:
            print(f"  Episode {episode + 1}: Avg score = {np.mean(scores):.1f}")

    print(f"\nRandom policy results ({episodes} episodes):")
    print(f"  Average score: {np.mean(scores):.2f} ± {np.std(scores):.2f}")
    print(f"  Max score: {np.max(scores)}")
    print(f"  Min score: {np.min(scores)}")
    print(f"  Average steps: {np.mean(steps_list):.1f}")

    return np.mean(scores)


def main():
    parser = argparse.ArgumentParser(description="Train Q-learning agent on Snake game")

    # Training parameters
    parser.add_argument(
        "--episodes", type=int, default=5000, help="Number of training episodes"
    )
    parser.add_argument(
        "--learning-rate", type=float, default=0.1, help="Learning rate (alpha)"
    )
    parser.add_argument(
        "--discount-factor", type=float, default=0.95, help="Discount factor (gamma)"
    )
    parser.add_argument(
        "--exploration-rate",
        type=float,
        default=1.0,
        help="Initial exploration rate (epsilon)",
    )
    parser.add_argument(
        "--exploration-decay",
        type=float,
        default=0.995,
        help="Exploration rate decay per episode",
    )
    parser.add_argument(
        "--min-exploration-rate",
        type=float,
        default=0.01,
        help="Minimum exploration rate",
    )

    # Game parameters
    parser.add_argument("--grid-size", type=int, default=15, help="Size of game grid")

    # Display and saving
    parser.add_argument(
        "--render", action="store_true", help="Render game during training"
    )
    parser.add_argument(
        "--render-every", type=int, default=100, help="Render every N episodes"
    )
    parser.add_argument(
        "--fps", type=int, default=60, help="Frames per second for rendering"
    )
    parser.add_argument(
        "--show-danger", action="store_true", help="Show danger zones in rendering"
    )
    parser.add_argument(
        "--print-every", type=int, default=100, help="Print progress every N episodes"
    )
    parser.add_argument(
        "--save-every", type=int, default=500, help="Save model every N episodes"
    )

    # Paths
    parser.add_argument(
        "--save-dir", type=str, default="models", help="Directory to save models"
    )
    parser.add_argument(
        "--plot-dir", type=str, default="plots", help="Directory to save plots"
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="models/snake_qlearning.pkl",
        help="Path to save/load model",
    )

    # Other options
    parser.add_argument(
        "--load-model", action="store_true", help="Load existing model before training"
    )
    parser.add_argument(
        "--demo-final", action="store_true", help="Demo final policy after training"
    )
    parser.add_argument(
        "--eval-baseline", action="store_true", help="Evaluate random policy baseline"
    )

    args = parser.parse_args()

    # Import numpy here to avoid early import
    global np
    import numpy as np

    # Create game instance for baseline evaluation
    if args.eval_baseline:
        game = SnakeGame(grid_size=args.grid_size)
        evaluate_random_baseline(game, episodes=200)
        game.close()
        return

    # Train agent
    agent = train(args)

    print("\nTraining completed successfully!")
    print(f"Model saved to: {args.model_path}")
    print(f"Plots saved to: {args.plot_dir}/")


if __name__ == "__main__":
    main()
