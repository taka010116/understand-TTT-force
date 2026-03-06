import pygame
import numpy as np
import random

# ===== 設定 =====
CELL = 32
SIZE = 21

WIDTH = CELL * SIZE
HEIGHT = CELL * SIZE

POP = 300
ELITE = 10
SURVIVORS = 60

STEPS = 80

MUTATION = 0.6

pygame.init()
screen = pygame.display.set_mode((WIDTH, HEIGHT))
clock = pygame.time.Clock()

# ===== 迷路生成 =====
def generate_maze():

    maze = np.ones((SIZE,SIZE))

    stack = [(1,1)]
    maze[1][1] = 0

    dirs = [(2,0),(-2,0),(0,2),(0,-2)]

    while stack:

        y,x = stack[-1]

        random.shuffle(dirs)

        moved = False

        for dy,dx in dirs:

            ny,nx = y+dy,x+dx

            if 1 <= ny < SIZE-1 and 1 <= nx < SIZE-1 and maze[ny][nx] == 1:

                maze[ny][nx] = 0
                maze[y+dy//2][x+dx//2] = 0

                stack.append((ny,nx))
                moved = True
                break

        if not moved:
            stack.pop()

    return maze


maze = generate_maze()

start = (1,1)
goal = (SIZE-2,SIZE-2)

# ===== ニューラルネット =====
class NeuralNet:

    def __init__(self):

        self.w1 = np.random.randn(6,16)
        self.w2 = np.random.randn(16,4)

    def forward(self,x):

        h = np.tanh(np.dot(x,self.w1))
        o = np.dot(h,self.w2)

        return np.argmax(o)

# ===== 入力 =====

dirs = [
(-1,0),
(1,0),
(0,-1),
(0,1)
]

def safe(y,x):

    if y < 0 or x < 0 or y >= SIZE or x >= SIZE:
        return 1

    return maze[y][x]


def get_inputs(pos):

    y,x = pos

    up = safe(y-1,x)
    down = safe(y+1,x)
    left = safe(y,x-1)
    right = safe(y,x+1)

    dx = (goal[1]-x)/SIZE
    dy = (goal[0]-y)/SIZE

    return np.array([up,down,left,right,dx,dy])


# ===== Agent =====

class Agent:

    def __init__(self):

        self.net = NeuralNet()
        self.reset()

    def reset(self):

        self.pos = start
        self.visited = set()
        self.visited.add(self.pos)
        self.path = [self.pos]

    def step(self):

        inp = get_inputs(self.pos)

        action = self.net.forward(inp)

        dy,dx = dirs[action]

        ny = self.pos[0]+dy
        nx = self.pos[1]+dx

        if 0 <= ny < SIZE and 0 <= nx < SIZE:

            if maze[ny][nx] == 0:

                self.pos = (ny,nx)

        self.visited.add(self.pos)
        self.path.append(self.pos)

# ===== fitness =====

def fitness(agent):

    dist = abs(agent.pos[0]-goal[0]) + abs(agent.pos[1]-goal[1])

    score = -dist

    score += len(agent.visited) * 1.2

    if agent.pos == goal:
        score += 2000

    return score


# ===== crossover =====

def crossover(a,b):

    child = NeuralNet()

    mask = np.random.rand(*a.w1.shape) < 0.5
    child.w1 = np.where(mask,a.w1,b.w1)

    mask = np.random.rand(*a.w2.shape) < 0.5
    child.w2 = np.where(mask,a.w2,b.w2)

    return child


# ===== mutate =====

def mutate(net):

    net.w1 += np.random.randn(*net.w1.shape) * MUTATION
    net.w2 += np.random.randn(*net.w2.shape) * MUTATION


# ===== 初期集団 =====

agents = [Agent() for _ in range(POP)]

generation = 0
best_path = []

# ===== 描画 =====

def draw():

    screen.fill((30,30,30))

    # 壁
    for y in range(SIZE):
        for x in range(SIZE):

            if maze[y][x] == 1:

                pygame.draw.rect(
                    screen,
                    (70,70,70),
                    (x*CELL,y*CELL,CELL,CELL)
                )

    # ゴール
    pygame.draw.rect(
        screen,
        (0,255,0),
        (goal[1]*CELL,goal[0]*CELL,CELL,CELL)
    )

    # 最強AIの軌跡
    for p in best_path:

        pygame.draw.circle(
            screen,
            (255,200,0),
            (p[1]*CELL+CELL//2,p[0]*CELL+CELL//2),
            3
        )

    # 全AI
    for a in agents:

        pygame.draw.circle(
            screen,
            (0,150,255),
            (a.pos[1]*CELL+CELL//2,a.pos[0]*CELL+CELL//2),
            3
        )

    pygame.display.set_caption(f"Generation {generation}")

    pygame.display.flip()


# ===== メインループ =====

while True:

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            pygame.quit()
            quit()

    # AIを動かす
    for _ in range(STEPS):

        for a in agents:
            a.step()

    # 評価
    agents.sort(key=fitness, reverse=True)

    best = agents[0]

    print("gen",generation,"fitness",fitness(best))

    best_path = best.path

    # ===== 次世代 =====

    new_agents = []

    # ① エリート保存
    for i in range(ELITE):

        elite = Agent()
        elite.net = agents[i].net
        new_agents.append(elite)

    # 生存者
    survivors = agents[:SURVIVORS]

    while len(new_agents) < POP:

        p1 = random.choice(survivors)
        p2 = random.choice(survivors)

        child = Agent()

        # ② 交叉
        child.net = crossover(p1.net,p2.net)

        # ③ 突然変異
        mutate(child.net)

        new_agents.append(child)

    agents = new_agents

    # リセット
    for a in agents:
        a.reset()

    generation += 1

    draw()

    clock.tick(15)