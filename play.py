import argparse
import os

import flappy_bird_gymnasium  # noqa: F401 - registers FlappyBird-v0 with gymnasium
import gymnasium as gym
import numpy as np
import pygame

from agent import DQNAgent


HUD_RECT = pygame.Rect(8, 420, 272, 84)


def draw_hud(
    surface: pygame.Surface | None,
    font: pygame.font.Font,
    bold_font: pygame.font.Font,
    score: int,
    best_score: int,
    q_values: np.ndarray,
    action: int,
) -> None:
    """Render telemetry overlay on the bottom ground area without blocking pipes."""
    if surface is None:
        return

    panel = pygame.Surface(HUD_RECT.size, pygame.SRCALPHA)
    pygame.draw.rect(panel, (15, 20, 30, 210), panel.get_rect(), border_radius=8)
    pygame.draw.rect(panel, (80, 100, 130, 230), panel.get_rect(), width=1, border_radius=8)

    score_txt = bold_font.render(f"Score: {score}", True, (240, 245, 255))
    best_txt = bold_font.render(f"Best: {best_score}", True, (255, 215, 90))
    panel.blit(score_txt, (10, 8))
    panel.blit(best_txt, (HUD_RECT.width - best_txt.get_width() - 10, 8))

    q_glide, q_flap = float(q_values[0]), float(q_values[1])
    glide_color = (120, 235, 160) if action == 0 else (180, 190, 205)
    flap_color = (255, 175, 80) if action == 1 else (180, 190, 205)

    panel.blit(font.render(f"Glide Q: {q_glide:+.2f}", True, glide_color), (10, 33))
    flap_q_surf = font.render(f"Flap Q: {q_flap:+.2f}", True, flap_color)
    panel.blit(flap_q_surf, (HUD_RECT.width - flap_q_surf.get_width() - 10, 33))

    pill_rect = pygame.Rect(10, 56, HUD_RECT.width - 20, 20)
    if action == 1:
        pygame.draw.rect(panel, (235, 115, 35, 235), pill_rect, border_radius=5)
        pygame.draw.circle(panel, (255, 245, 180), (24, 66), 5)
        label = bold_font.render("FLAP TRIGGERED", True, (255, 255, 255))
    else:
        pygame.draw.rect(panel, (45, 58, 78, 220), pill_rect, border_radius=5)
        pygame.draw.circle(panel, (110, 165, 220), (24, 66), 4)
        label = font.render("GLIDING", True, (205, 218, 235))
    panel.blit(label, (36, 58))

    surface.blit(panel, HUD_RECT.topleft)
    if surface is pygame.display.get_surface():
        pygame.display.update(HUD_RECT)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Watch a trained Dueling Double DQN agent play FlappyBird-v0.")
    parser.add_argument("--model", type=str, default="checkpoints/best_model.pt", help="Path to model checkpoint.")
    parser.add_argument("--episodes", type=int, default=5, help="Number of episodes to play.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not os.path.exists(args.model):
        raise FileNotFoundError(f"Model checkpoint not found: {args.model}. Run train.py first.")

    agent = DQNAgent()
    ckpt = agent.load(args.model)
    agent.policy_net.eval()

    pygame.font.init()
    font = pygame.font.SysFont("consolas", 13)
    bold_font = pygame.font.SysFont("consolas", 14, bold=True)

    best_score = max(0, int(ckpt.get("best_score", 0)))
    env = gym.make("FlappyBird-v0", render_mode="human", use_lidar=False)
    try:
        for episode in range(1, args.episodes + 1):
            state, info = env.reset()
            total_reward = 0.0
            score = int(info.get("score", 0))
            done = False

            while not done:
                q_values = agent.get_q_values(state)
                action = int(np.argmax(q_values))
                state, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated

                total_reward += float(reward)
                score = int(info.get("score", score))
                best_score = max(best_score, score)

                draw_hud(
                    pygame.display.get_surface(),
                    font,
                    bold_font,
                    score,
                    best_score,
                    q_values,
                    action,
                )

            print(f"Episode {episode}/{args.episodes} | Score: {score} | Best: {best_score} | Reward: {total_reward:.2f}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
