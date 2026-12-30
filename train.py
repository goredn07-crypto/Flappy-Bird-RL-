import argparse
import os

import flappy_bird_gymnasium  # noqa: F401 - registers FlappyBird-v0 with gymnasium
import gymnasium as gym
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from agent import DQNAgent


def rolling_average(values: list[float], window: int = 50) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    return np.array([arr[max(0, i - window + 1) : i + 1].mean() for i in range(len(arr))])


def compute_shaped_reward(
    base_reward: float,
    next_state: np.ndarray,
    action: int,
    prev_action: int,
    terminated: bool,
) -> float:
    """Add gap-centering smoothness bonus and penalize consecutive rapid flaps."""
    if terminated:
        return float(base_reward)

    # Find the upcoming pipe slot (x >= 0.02 and real gap < 0.99); fall back to slot 0.
    top_y, bot_y = float(next_state[1]), float(next_state[2])
    for offset in (0, 3, 6):
        px, pt, pb = float(next_state[offset]), float(next_state[offset + 1]), float(next_state[offset + 2])
        if px >= 0.02 and (pb - pt) < 0.99:
            top_y, bot_y = pt, pb
            break

    gap_center = 0.5 * (top_y + bot_y)
    dist = abs(float(next_state[9]) - gap_center)
    closeness_bonus = 0.05 * max(0.0, 1.0 - dist / 0.25)
    rapid_flap_penalty = -0.02 if (action == 1 and prev_action == 1) else 0.0
    return float(base_reward) + closeness_bonus + rapid_flap_penalty


def evaluate_agent(agent: DQNAgent, eval_env: gym.Env, num_seeds: int = 20) -> float:
    """Evaluate greedy policy across fixed seeds 0..num_seeds-1."""
    was_training = agent.policy_net.training
    agent.policy_net.eval()
    eval_scores: list[int] = []
    try:
        for seed in range(num_seeds):
            state, info = eval_env.reset(seed=seed)
            score = int(info.get("score", 0))
            done = False
            while not done:
                action = agent.select_action(state, epsilon=0.0)
                state, _, terminated, truncated, info = eval_env.step(action)
                done = terminated or truncated
                score = int(info.get("score", score))
            eval_scores.append(score)
    finally:
        if was_training:
            agent.policy_net.train()
    return float(np.mean(eval_scores))


def save_training_plot(
    rewards: list[float],
    scores: list[int],
    eval_points: list[tuple[int, float]],
    path: str,
) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    episodes = np.arange(1, len(rewards) + 1)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

    ax1.plot(episodes, rewards, alpha=0.35, label="Episode Reward")
    ax1.plot(episodes, rolling_average(rewards), linewidth=2, label="50-Ep Avg Reward")
    ax1.set_ylabel("Total Reward")
    ax1.set_title("Flappy Bird Dueling Double DQN (PER) Training")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(episodes, scores, alpha=0.35, label="Pipes Passed")
    ax2.plot(episodes, rolling_average(scores), linewidth=2, label="50-Ep Avg Score")
    if eval_points:
        eval_eps, eval_avgs = zip(*eval_points)
        ax2.plot(eval_eps, eval_avgs, "o-", linewidth=1.8, markersize=5, label="Eval Avg (20 seeds)")
    ax2.set_xlabel("Episode")
    ax2.set_ylabel("Score (Pipes)")
    ax2.legend()
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a Dueling Double DQN agent on FlappyBird-v0.")
    parser.add_argument("--episodes", type=int, default=3000, help="Number of training episodes.")
    parser.add_argument("--batch-size", type=int, default=64, help="Replay batch size.")
    parser.add_argument("--resume", type=str, default=None, help="Optional checkpoint path to resume from.")
    parser.add_argument(
        "--shaped-reward",
        action="store_true",
        help="Enable gap-centering smoothness bonus and rapid-flapping penalty.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("logs", exist_ok=True)

    agent = DQNAgent()
    start_episode = 1
    best_score = -1
    best_avg = -float("inf")
    best_eval_avg = -float("inf")

    if args.resume:
        if not os.path.exists(args.resume):
            raise FileNotFoundError(f"Resume checkpoint not found: {args.resume}")
        ckpt = agent.load(args.resume)
        start_episode = int(ckpt.get("episode", 0)) + 1
        best_score = int(ckpt.get("best_score", -1))
        best_avg = float(ckpt.get("best_avg", -float("inf")))
        best_eval_avg = float(ckpt.get("best_eval_avg", -float("inf")))
        print(f"Resumed from {args.resume} at episode {start_episode} (eps={agent.epsilon:.3f})")

    env = gym.make("FlappyBird-v0", render_mode=None, use_lidar=False)
    eval_env = gym.make("FlappyBird-v0", render_mode=None, use_lidar=False)
    rewards_history: list[float] = []
    scores_history: list[int] = []
    eval_points: list[tuple[int, float]] = []
    end_episode = start_episode + args.episodes - 1

    try:
        for episode in range(start_episode, end_episode + 1):
            state, info = env.reset()
            total_reward = 0.0
            score = int(info.get("score", 0))
            prev_action = 0
            done = False

            while not done:
                action = agent.select_action(state)
                next_state, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated

                train_reward = (
                    compute_shaped_reward(reward, next_state, action, prev_action, terminated)
                    if args.shaped_reward
                    else float(reward)
                )

                agent.memory.push(state, action, train_reward, next_state, terminated)
                agent.learn(args.batch_size)

                state = next_state
                prev_action = action
                total_reward += train_reward
                score = int(info.get("score", score))

            agent.decay_epsilon()
            rewards_history.append(total_reward)
            scores_history.append(score)

            avg_50 = float(np.mean(scores_history[-50:]))

            if score > best_score or avg_50 > best_avg:
                best_score = max(best_score, score)
                best_avg = max(best_avg, avg_50)
                agent.save(
                    "checkpoints/best_model.pt",
                    episode=episode,
                    best_score=best_score,
                    best_avg=best_avg,
                    best_eval_avg=best_eval_avg,
                )

            if episode % 100 == 0:
                eval_avg = evaluate_agent(agent, eval_env, num_seeds=20)
                eval_points.append((len(scores_history), eval_avg))
                if eval_avg > best_eval_avg:
                    best_eval_avg = eval_avg
                    agent.save(
                        "checkpoints/best_eval_model.pt",
                        episode=episode,
                        best_score=best_score,
                        best_avg=best_avg,
                        best_eval_avg=best_eval_avg,
                    )
                print(
                    f"[Eval @ Ep {episode:>4}] Avg Pipes (20 seeds): {eval_avg:>6.2f} | "
                    f"Best Eval: {best_eval_avg:>6.2f}"
                )

            if episode % 250 == 0 or episode == end_episode:
                agent.save(
                    "checkpoints/latest_model.pt",
                    episode=episode,
                    best_score=best_score,
                    best_avg=best_avg,
                    best_eval_avg=best_eval_avg,
                )

            if episode % 50 == 0 or episode == end_episode:
                print(
                    f"Episode {episode:>4}/{end_episode} | "
                    f"Score: {score:>3} | "
                    f"Avg50: {avg_50:>6.2f} | "
                    f"Eps: {agent.epsilon:.3f} | "
                    f"Device: {agent.device.type}"
                )
    finally:
        env.close()
        eval_env.close()

    save_training_plot(rewards_history, scores_history, eval_points, "logs/training_curve.png")
    print(f"Training complete. Best score: {best_score} | Best Avg50: {best_avg:.2f}")
    if best_eval_avg > -float("inf"):
        print(f"Best deterministic eval (20 seeds): {best_eval_avg:.2f}")
    print("Saved plot to logs/training_curve.png")


if __name__ == "__main__":
    main()
