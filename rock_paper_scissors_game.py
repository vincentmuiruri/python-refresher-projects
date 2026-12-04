import pygame
from random import randint

pygame.init()
screen = pygame.display.set_mode((400, 600))
clock = pygame.time.Clock()

x = 180
rocks = [[randint(0, 360), 150 * i] for i in range(4)]
while True:
    for e in pygame.event.get():
        if e.type == pygame.QUIT:
            raise SystemExit
    keys = pygame.key.get_pressed()
    x += (keys[pygame.K_RIGHT] - keys[pygame.K_LEFT]) * 8
    screen.fill((30, 30, 30))
    pygame.draw.rect(screen, "orange", (x, 500, 40, 80))
    for rock in rocks:
        rock[1] = (rock[1] + 6) % 600
        pygame.draw.rect(screen, "gray", (*rock, 40, 40))
    pygame.display.flip()
    clock.tick(60)     