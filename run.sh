#!/bin/bash

# Snake Q-Learning Runner Script
# Usage: ./run.sh [command]

set -e

COMMAND="${1:-help}"

case "$COMMAND" in
    install)
        echo "Installing dependencies..."
        pip install -r requirements.txt
        ;;
    test)
        echo "Testing game..."
        python snake_game.py
        ;;
    train)
        echo "Training Q-learning agent..."
        python train.py --episodes 1000 --render-every 100 --print-every 50
        ;;
    train-fast)
        echo "Training Q-learning agent (fast, no render)..."
        python train.py --episodes 5000 --print-every 100
        ;;
    demo)
        echo "Running demo (requires trained model)..."
        python train.py --load-model --demo-final --episodes 1
        ;;
    baseline)
        echo "Evaluating random baseline..."
        python train.py --eval-baseline
        ;;
    clean)
        echo "Cleaning generated files..."
        rm -rf models plots __pycache__ *.pyc
        ;;
    help|*)
        echo "Snake Q-Learning Commands:"
        echo "  ./run.sh install     - Install dependencies"
        echo "  ./run.sh test        - Test the game manually"
        echo "  ./run.sh train       - Train agent (1000 episodes, with rendering)"
        echo "  ./run.sh train-fast  - Train agent (5000 episodes, no rendering)"
        echo "  ./run.sh demo        - Demo trained agent"
        echo "  ./run.sh baseline    - Evaluate random baseline"
        echo "  ./run.sh clean       - Clean generated files"
        echo "  ./run.sh help        - Show this help"
        ;;
esac