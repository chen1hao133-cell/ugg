#!/usr/bin/env python3
"""Test imports of the Snake Q-learning project."""

import sys

sys.path.append(".")

print("Testing imports...")

# Test basic imports
try:
    import numpy as np

    print("✓ numpy")
except ImportError as e:
    print(f"✗ numpy: {e}")

try:
    import pygame

    print("✓ pygame")
except ImportError as e:
    print(f"✗ pygame: {e}")

try:
    import matplotlib

    print("✓ matplotlib")
except ImportError as e:
    print(f"✗ matplotlib: {e}")

# Test project modules
try:
    from snake_game import SnakeGame, Direction

    print("✓ snake_game")
except Exception as e:
    print(f"✗ snake_game: {e}")

try:
    from q_learning import QLearning, create_state_space_shape

    print("✓ q_learning")
except Exception as e:
    print(f"✗ q_learning: {e}")

print("\nAll imports tested.")
