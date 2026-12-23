import flappy_bird_gymnasium  # noqa: F401
import gymnasium as gym
import pygame


def main() -> None:
    env = gym.make("FlappyBird-v0", render_mode="human", use_lidar=False)
    state, info = env.reset()

    pygame.init()
    clock = pygame.time.Clock()

    running = True
    flap_cooldown = 0

    try:
        while running:
            flap = False

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_r:
                        state, info = env.reset()
                    elif event.key in (pygame.K_SPACE, pygame.K_UP, pygame.K_w):
                        flap = True
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    flap = True

            # Hold-to-flap fallback (with small cooldown so bird doesn't over-flap)
            keys = pygame.key.get_pressed()
            if flap_cooldown == 0 and (
                keys[pygame.K_SPACE] or keys[pygame.K_UP] or keys[pygame.K_w]
            ):
                flap = True

            action = 1 if flap else 0
            if action == 1:
                flap_cooldown = 4
            elif flap_cooldown > 0:
                flap_cooldown -= 1

            state, reward, terminated, truncated, info = env.step(action)

            if terminated or truncated:
                pygame.time.wait(400)
                state, info = env.reset()
                flap_cooldown = 0

            clock.tick(15)
    finally:
        env.close()
        pygame.quit()


if __name__ == "__main__":
    main()

