import pygame
import numpy as np
from enum import Enum
from typing import Tuple, List, Dict, Any
import random


class Direction(Enum):
    UP = 0
    RIGHT = 1
    DOWN = 2
    LEFT = 3


class SnakeGame:
    def __init__(self, grid_size=15, cell_size=30):
        self.grid_size = grid_size
        self.cell_size = cell_size
        self.width = self.grid_size * self.cell_size
        self.height = self.grid_size * self.cell_size

        # Snake
        self.snake = [(grid_size // 2, grid_size // 2)]
        self.direction = Direction.RIGHT
        self.next_direction = self.direction

        # Food
        self.food = self._generate_food()

        # Game state
        self.score = 0
        self.steps = 0
        self.game_over = False
        self.visited_cells = set(
            self.snake
        )  # Track visited cells for exploration reward

        # PyGame
        pygame.init()
        self.screen = pygame.display.set_mode((self.width, self.height))
        pygame.display.set_caption("Snake Q-Learning")
        self.clock = pygame.time.Clock()

        # Colors
        self.colors = {
            "background": (15, 15, 25),
            "grid": (30, 30, 45),
            "snake_head": (50, 205, 50),
            "snake_body": (34, 139, 34),
            "food": (220, 60, 60),
            "text": (240, 240, 240),
            "danger": (255, 165, 0, 128),  # Semi-transparent orange for danger zones
        }

        # Danger zones tracking
        self.danger_cells = set()

    def _generate_food(self):
        """Generate food at a random empty cell."""
        while True:
            food = (
                random.randint(0, self.grid_size - 1),
                random.randint(0, self.grid_size - 1),
            )
            if food not in self.snake:
                return food

    def _update_danger_zones(self):
        """Update cells that are within 2 steps of walls or snake body."""
        self.danger_cells.clear()
        head_x, head_y = self.snake[0]

        # Check walls (within 2 cells of border)
        if (
            head_x <= 1
            or head_x >= self.grid_size - 2
            or head_y <= 1
            or head_y >= self.grid_size - 2
        ):
            for dx in range(-2, 3):
                for dy in range(-2, 3):
                    if abs(dx) + abs(dy) <= 2:  # Manhattan distance ≤ 2
                        nx, ny = head_x + dx, head_y + dy
                        if 0 <= nx < self.grid_size and 0 <= ny < self.grid_size:
                            self.danger_cells.add((nx, ny))

        # Check snake body (within 2 cells)
        for i, (bx, by) in enumerate(self.snake[1:]):  # Skip head
            if abs(head_x - bx) + abs(head_y - by) <= 2:
                for dx in range(-2, 3):
                    for dy in range(-2, 3):
                        if abs(dx) + abs(dy) <= 2:
                            nx, ny = bx + dx, head_y + dy
                            if 0 <= nx < self.grid_size and 0 <= ny < self.grid_size:
                                self.danger_cells.add((nx, ny))

    def reset(self):
        """Reset game to initial state."""
        self.snake = [(self.grid_size // 2, self.grid_size // 2)]
        self.direction = Direction.RIGHT
        self.next_direction = self.direction
        self.food = self._generate_food()
        self.score = 0
        self.steps = 0
        self.game_over = False
        self.visited_cells = set(self.snake)
        self.danger_cells.clear()
        return self._get_state()

    def _get_state_features(self) -> Dict[str, Any]:
        """Extract features for state representation."""
        head_x, head_y = self.snake[0]
        food_x, food_y = self.food

        # Food direction (8 discrete directions)
        dx = food_x - head_x
        dy = food_y - head_y

        # 8-way direction
        if dx == 0 and dy < 0:
            food_dir = 0  # Up
        elif dx > 0 and dy < 0:
            food_dir = 1  # Up-Right
        elif dx > 0 and dy == 0:
            food_dir = 2  # Right
        elif dx > 0 and dy > 0:
            food_dir = 3  # Down-Right
        elif dx == 0 and dy > 0:
            food_dir = 4  # Down
        elif dx < 0 and dy > 0:
            food_dir = 5  # Down-Left
        elif dx < 0 and dy == 0:
            food_dir = 6  # Left
        elif dx < 0 and dy < 0:
            food_dir = 7  # Up-Left
        else:
            food_dir = 0  # Should not happen

        # Danger detection in 3 directions relative to current direction
        directions = [Direction.UP, Direction.RIGHT, Direction.DOWN, Direction.LEFT]
        current_idx = self.direction.value
        relative_dirs = [
            directions[current_idx],  # Front
            directions[(current_idx - 1) % 4],  # Left
            directions[(current_idx + 1) % 4],  # Right
        ]

        danger = [0, 0, 0]
        for i, rel_dir in enumerate(relative_dirs):
            if self._check_collision_in_direction(rel_dir, steps=1):
                danger[i] = 1

        # Distance to nearest wall
        dist_to_wall = min(
            head_x, head_y, self.grid_size - 1 - head_x, self.grid_size - 1 - head_y
        )
        if dist_to_wall <= 2:
            wall_dist_cat = 0
        elif dist_to_wall <= 5:
            wall_dist_cat = 1
        elif dist_to_wall <= 8:
            wall_dist_cat = 2
        else:
            wall_dist_cat = 3

        # Distance to nearest self body part
        min_self_dist = self.grid_size * 2
        for i, (bx, by) in enumerate(self.snake[1:], 1):
            dist = abs(head_x - bx) + abs(head_y - by)
            if dist < min_self_dist:
                min_self_dist = dist

        if min_self_dist <= 2:
            self_dist_cat = 0
        elif min_self_dist <= 5:
            self_dist_cat = 1
        else:
            self_dist_cat = 2

        # Snake length category
        snake_len = len(self.snake)
        if snake_len < 5:
            len_cat = 0
        elif snake_len < 10:
            len_cat = 1
        else:
            len_cat = 2

        # New cell exploration
        new_cell = 0
        if (head_x, head_y) not in self.visited_cells:
            new_cell = 1

        return {
            "food_dir": food_dir,
            "danger_front": danger[0],
            "danger_left": danger[1],
            "danger_right": danger[2],
            "dist_to_wall": wall_dist_cat,
            "dist_to_self": self_dist_cat,
            "snake_len": len_cat,
            "new_cell": new_cell,
        }

    def _check_collision_in_direction(
        self, direction: Direction, steps: int = 1
    ) -> bool:
        """Check if moving in given direction would cause collision."""
        head_x, head_y = self.snake[0]

        if direction == Direction.UP:
            new_head = (head_x, head_y - steps)
        elif direction == Direction.RIGHT:
            new_head = (head_x + steps, head_y)
        elif direction == Direction.DOWN:
            new_head = (head_x, head_y + steps)
        else:  # LEFT
            new_head = (head_x - steps, head_y)

        # Check wall collision
        if (
            new_head[0] < 0
            or new_head[0] >= self.grid_size
            or new_head[1] < 0
            or new_head[1] >= self.grid_size
        ):
            return True

        # Check self collision (excluding tail since it will move)
        if new_head in self.snake[:-1]:
            return True

        return False

    def _get_state(self) -> tuple:
        """Get current state as a tuple for Q-table lookup."""
        features = self._get_state_features()
        return (
            features["food_dir"],
            features["danger_front"],
            features["danger_left"],
            features["danger_right"],
            features["dist_to_wall"],
            features["dist_to_self"],
            features["snake_len"],
            features["new_cell"],
        )

    def step(self, action: int) -> Tuple[tuple, float, bool, Dict[str, Any]]:
        """
        Take a step in the environment.

        Args:
            action: 0=straight, 1=left turn, 2=right turn

        Returns:
            state: new state tuple
            reward: reward for this step
            done: whether episode is done
            info: additional info
        """
        if self.game_over:
            return self._get_state(), 0, True, {}

        # Update direction based on action
        if action == 0:  # Go straight
            self.next_direction = self.direction
        elif action == 1:  # Turn left
            self.next_direction = Direction((self.direction.value - 1) % 4)
        elif action == 2:  # Turn right
            self.next_direction = Direction((self.direction.value + 1) % 4)

        self.direction = self.next_direction
        self.steps += 1

        # Move snake
        head_x, head_y = self.snake[0]
        if self.direction == Direction.UP:
            new_head = (head_x, head_y - 1)
        elif self.direction == Direction.RIGHT:
            new_head = (head_x + 1, head_y)
        elif self.direction == Direction.DOWN:
            new_head = (head_x, head_y + 1)
        else:  # LEFT
            new_head = (head_x - 1, head_y)

        # Check collisions
        hit_wall = (
            new_head[0] < 0
            or new_head[0] >= self.grid_size
            or new_head[1] < 0
            or new_head[1] >= self.grid_size
        )
        hit_self = new_head in self.snake[:-1]

        if hit_wall or hit_self:
            self.game_over = True
            reward = self._calculate_reward(new_head, game_over=True)
            return self._get_state(), reward, True, {"reason": "collision"}

        # Move snake
        self.snake.insert(0, new_head)

        # Check food
        ate_food = new_head == self.food

        if ate_food:
            self.score += 1
            self.food = self._generate_food()
            # Reset visited cells occasionally to encourage exploration
            if len(self.snake) % 5 == 0:
                self.visited_cells.clear()
        else:
            self.snake.pop()

        # Update visited cells
        self.visited_cells.add(new_head)

        # Update danger zones
        self._update_danger_zones()

        # Calculate reward
        reward = self._calculate_reward(new_head, ate_food)

        return self._get_state(), reward, self.game_over, {"ate_food": ate_food}

    def _calculate_reward(
        self, new_head: Tuple[int, int], ate_food: bool = False, game_over: bool = False
    ) -> float:
        """Calculate reward based on multiple factors."""
        reward = 0.0

        # Food reward
        if ate_food:
            reward += 30.0

        # Death penalty
        if game_over:
            reward -= 100.0

        # Step penalty
        reward -= 0.05

        # Distance improvement reward
        head_x, head_y = new_head
        food_x, food_y = self.food
        old_dist = (
            abs(self.snake[0][0] - food_x) + abs(self.snake[0][1] - food_y)
            if self.snake
            else 0
        )
        new_dist = abs(head_x - food_x) + abs(head_y - food_y)
        if new_dist < old_dist:
            reward += 0.3

        # Danger zone penalty
        if (head_x, head_y) in self.danger_cells:
            reward -= 1.5

        # Exploration reward
        if (head_x, head_y) not in self.visited_cells:
            reward += 0.3

        # Survival bonus
        reward += 0.02

        return reward

    def _get_font(self, size):
        """Safely get a font, handling platform-specific issues."""
        # Try specific common fonts first
        font_names = ["arial", "dejavusans", "freesans", "liberationsans", None]

        for font_name in font_names:
            try:
                if font_name is None:
                    # Use pygame's default font as last resort
                    return pygame.font.Font(None, size)
                else:
                    font = pygame.font.SysFont(font_name, size)
                    return font
            except Exception as e:
                # Continue to next font option
                continue

        # Absolute fallback
        return pygame.font.Font(None, size)

    def render(self, fps=60, show_danger=False):
        """Render current game state."""
        self.screen.fill(self.colors["background"])

        # Draw grid
        for x in range(0, self.width, self.cell_size):
            pygame.draw.line(
                self.screen, self.colors["grid"], (x, 0), (x, self.height), 1
            )
        for y in range(0, self.height, self.cell_size):
            pygame.draw.line(
                self.screen, self.colors["grid"], (0, y), (self.width, y), 1
            )

        # Draw danger zones
        if show_danger:
            for x, y in self.danger_cells:
                rect = pygame.Rect(
                    x * self.cell_size,
                    y * self.cell_size,
                    self.cell_size,
                    self.cell_size,
                )
                pygame.draw.rect(self.screen, self.colors["danger"], rect)

        # Draw snake
        for i, (x, y) in enumerate(self.snake):
            color = self.colors["snake_head"] if i == 0 else self.colors["snake_body"]
            rect = pygame.Rect(
                x * self.cell_size, y * self.cell_size, self.cell_size, self.cell_size
            )
            pygame.draw.rect(self.screen, color, rect)
            pygame.draw.rect(self.screen, (0, 0, 0), rect, 1)  # Border

            # Draw eyes on head
            if i == 0:
                eye_size = self.cell_size // 5
                eye_offset = self.cell_size // 3

                # Determine eye positions based on direction
                if self.direction == Direction.RIGHT:
                    left_eye = (
                        x * self.cell_size + self.cell_size - eye_offset,
                        y * self.cell_size + eye_offset,
                    )
                    right_eye = (
                        x * self.cell_size + self.cell_size - eye_offset,
                        y * self.cell_size + self.cell_size - eye_offset,
                    )
                elif self.direction == Direction.LEFT:
                    left_eye = (
                        x * self.cell_size + eye_offset,
                        y * self.cell_size + eye_offset,
                    )
                    right_eye = (
                        x * self.cell_size + eye_offset,
                        y * self.cell_size + self.cell_size - eye_offset,
                    )
                elif self.direction == Direction.UP:
                    left_eye = (
                        x * self.cell_size + eye_offset,
                        y * self.cell_size + eye_offset,
                    )
                    right_eye = (
                        x * self.cell_size + self.cell_size - eye_offset,
                        y * self.cell_size + eye_offset,
                    )
                else:  # DOWN
                    left_eye = (
                        x * self.cell_size + eye_offset,
                        y * self.cell_size + self.cell_size - eye_offset,
                    )
                    right_eye = (
                        x * self.cell_size + self.cell_size - eye_offset,
                        y * self.cell_size + self.cell_size - eye_offset,
                    )

                pygame.draw.circle(self.screen, (0, 0, 0), left_eye, eye_size)
                pygame.draw.circle(self.screen, (0, 0, 0), right_eye, eye_size)

        # Draw food
        food_rect = pygame.Rect(
            self.food[0] * self.cell_size,
            self.food[1] * self.cell_size,
            self.cell_size,
            self.cell_size,
        )
        pygame.draw.rect(self.screen, self.colors["food"], food_rect)
        pygame.draw.rect(self.screen, (0, 0, 0), food_rect, 1)

        # Draw score
        font = self._get_font(30)
        score_text = font.render(
            f"Score: {self.score}  Steps: {self.steps}", True, self.colors["text"]
        )
        self.screen.blit(score_text, (10, 10))

        # Game over text
        if self.game_over:
            game_over_font = self._get_font(50)
            game_over_text = game_over_font.render("GAME OVER", True, (255, 50, 50))
            text_rect = game_over_text.get_rect(
                center=(self.width // 2, self.height // 2)
            )
            self.screen.blit(game_over_text, text_rect)

        pygame.display.flip()
        self.clock.tick(fps)

    def close(self):
        """Close PyGame window."""
        pygame.quit()


if __name__ == "__main__":
    # Test the game
    game = SnakeGame(grid_size=15)
    state = game.reset()

    running = True
    manual_mode = False

    while running:
        action = None

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    manual_mode = not manual_mode
                elif manual_mode:
                    if event.key == pygame.K_UP:
                        game.next_direction = Direction.UP
                    elif event.key == pygame.K_RIGHT:
                        game.next_direction = Direction.RIGHT
                    elif event.key == pygame.K_DOWN:
                        game.next_direction = Direction.DOWN
                    elif event.key == pygame.K_LEFT:
                        game.next_direction = Direction.LEFT

        if not manual_mode and not game.game_over:
            # Simple AI: go straight if safe, otherwise random
            if not game._check_collision_in_direction(game.direction, steps=1):
                action = 0  # Straight
            else:
                action = random.choice([1, 2])  # Turn left or right

        if action is not None and not game.game_over:
            state, reward, done, info = game.step(action)

        game.render(show_danger=False)

    game.close()
