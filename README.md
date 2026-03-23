# Snake Q-Learning Reinforcement Learning

A Snake game implementation with Q-learning reinforcement learning algorithm, featuring complex reward design and state representation.

## Features

- **15×15 grid Snake game** with PyGame visualization
- **Q-learning algorithm** with custom state representation
- **Complex reward system** including:
  - Food consumption reward (+30)
  - Death penalty (-100)
  - Step penalty (-0.05)
  - Distance improvement reward (+0.3 when getting closer to food)
  - Danger zone penalty (-1.5 when near walls or self)
  - Exploration reward (+0.3 for visiting new cells)
  - Survival bonus (+0.02 per step)
- **8-dimensional state representation**:
  - Food direction (8 discrete directions)
  - Danger detection in front, left, and right
  - Distance to nearest wall (4 categories)
  - Distance to nearest self body part (3 categories)
  - Snake length category (3 categories)
  - New cell exploration flag

## Project Structure

```
snake-qlearning-rl/
├── snake_game.py      # Game engine + PyGame rendering + environment interface
├── q_learning.py      # Q-learning implementation with Q-table management
├── train.py          # Training script with command-line arguments
├── requirements.txt   # Python dependencies
└── README.md         # This file
```

## Installation

1. Clone the repository:
```bash
git clone https://github.com/chen1hao133-cell/ugg.git
cd ugg
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Basic Training
Train a Q-learning agent for 5000 episodes:
```bash
python train.py --episodes 5000
```

### Training with Visualization
Train with periodic rendering (every 100 episodes):
```bash
python train.py --render --render-every 100 --fps 10
```

### Evaluate Random Baseline
Evaluate random policy performance:
```bash
python train.py --eval-baseline
```

### Continue Training from Saved Model
```bash
python train.py --load-model --episodes 2000
```

### Command-line Options
```
--episodes EPISODES       Number of training episodes (default: 5000)
--learning-rate RATE      Learning rate alpha (default: 0.1)
--discount-factor FACTOR  Discount factor gamma (default: 0.95)
--exploration-rate RATE   Initial exploration rate epsilon (default: 1.0)
--exploration-decay DECAY Exploration rate decay per episode (default: 0.995)
--min-exploration-rate RATE Minimum exploration rate (default: 0.01)
--grid-size SIZE          Size of game grid (default: 15)
--render                  Render game during training
--render-every N          Render every N episodes (default: 100)
--fps FPS                 Frames per second for rendering (default: 60)
--show-danger             Show danger zones in rendering
--print-every N           Print progress every N episodes (default: 100)
--save-every N            Save model every N episodes (default: 500)
--save-dir DIR            Directory to save models (default: models)
--plot-dir DIR            Directory to save plots (default: plots)
--model-path PATH         Path to save/load model (default: models/snake_qlearning.pkl)
--load-model              Load existing model before training
--demo-final              Demo final policy after training
--eval-baseline           Evaluate random policy baseline
```

## State Representation

The state is represented as an 8-dimensional tuple:

1. **Food direction** (0-7): Which of 8 directions the food is in relative to snake head
2. **Danger front** (0/1): Obstacle immediately in front
3. **Danger left** (0/1): Obstacle immediately to the left
4. **Danger right** (0/1): Obstacle immediately to the right
5. **Distance to wall** (0-3): How close to nearest wall (0=≤2 cells, 1=3-5, 2=6-8, 3=≥9)
6. **Distance to self** (0-2): How close to nearest self body part (0=≤2, 1=3-5, 2=≥6)
7. **Snake length** (0-2): Length category (0=short<5, 1=medium5-10, 2=long>10)
8. **New cell** (0/1): Whether current cell was previously unvisited

This results in a state space of 8×2×2×2×4×3×3×2 = 4,608 possible states.

## Reward System

The reward function incorporates multiple factors:

- **Primary rewards**: +30 for eating food, -100 for death
- **Efficiency penalty**: -0.05 per step to encourage quick food consumption
- **Guidance rewards**: +0.3 when moving closer to food (Manhattan distance)
- **Safety penalties**: -1.5 when in danger zones (within 2 cells of walls or self)
- **Exploration rewards**: +0.3 for visiting previously unvisited cells
- **Survival bonus**: +0.02 per step to encourage staying alive

## Q-Learning Parameters

- **State space**: 4,608 states
- **Action space**: 3 actions (straight, left turn, right turn)
- **Q-table size**: 4,608 × 3 = 13,824 entries
- **Default hyperparameters**:
  - Learning rate (α): 0.1
  - Discount factor (γ): 0.95
  - Initial exploration (ε): 1.0
  - Exploration decay: 0.995 per episode
  - Minimum exploration: 0.01

## Expected Performance

With default parameters, the agent typically:
- Reaches average scores of 5-10 within 1,000 episodes
- Achieves maximum scores of 15-20 within 5,000 episodes
- Maintains exploration rate around 1-5% at the end of training

## Results Visualization

During training, the script saves:
- **Model checkpoints**: Every 500 episodes in `models/` directory
- **Training plots**: Progress plots in `plots/` directory showing:
  - Episode scores over time
  - Total rewards per episode
  - Episode lengths (steps)
  - Exploration rate decay

## Testing the Game Manually

Run the game with manual control to test the environment:
```bash
python snake_game.py
```
- Use arrow keys to control the snake
- Press SPACE to toggle between AI and manual mode

## License

MIT License