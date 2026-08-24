import chess
import numpy as np

from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker

from env import ChessEnv


def mask_fn(env):
    return env.get_action_mask()


def evaluate_model(model_path, num_games=10):

    print("\n" + "=" * 50)
    print("EVALUATING:", model_path)
    print("=" * 50)

    wins = 0
    losses = 0
    draws = 0

    total_rewards = []

    env = ChessEnv()
    env = ActionMasker(env, mask_fn)

    model = MaskablePPO.load(model_path)

    for game in range(num_games):

        obs, _ = env.reset()

        done = False
        total_reward = 0

        while not done:

            mask = env.env.get_action_mask()

            action, _ = model.predict(
                obs,
                action_masks=mask,
                deterministic=True
            )

            obs, reward, terminated, truncated, _ = env.step(action)

            total_reward += reward

            done = terminated or truncated

        board = env.env.board

        total_rewards.append(total_reward)

        if board.is_checkmate():

            if board.turn == chess.BLACK:
                wins += 1
            else:
                losses += 1

        else:
            draws += 1

        print(
            f"Game {game+1}: "
            f"Reward={total_reward:.2f} "
            f"Result={board.result(claim_draw=True)}"
        )

    print("\nRESULTS")
    print("-" * 30)

    print("Wins   :", wins)
    print("Losses :", losses)
    print("Draws  :", draws)

    print(
        "Average Reward:",
        round(np.mean(total_rewards), 2)
    )

    print("=" * 50)



evaluate_model("chess_masked_reward_v4", num_games=10)

