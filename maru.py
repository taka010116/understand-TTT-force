import numpy as np
import random
import pickle

POP = 220
GEN = 600
ELITE = 12
MUT = 0.25

INPUT = 36
H = 48
OUTPUT = 9


lines = [
[0,1,2],[3,4,5],[6,7,8],
[0,3,6],[1,4,7],[2,5,8],
[0,4,8],[2,4,6]
]


def winner(b):

    for l in lines:
        s = b[l[0]] + b[l[1]] + b[l[2]]

        if s == 3:
            return 1

        if s == -3:
            return -1

    if 0 not in b:
        return 2

    return 0


def features(board, player):

    b = board * player
    opp = board * -player

    feat = []

    # 盤面
    feat += list(b)

    my_threats = 0
    opp_threats = 0

    # ライン情報
    for l in lines:

        s = b[l[0]] + b[l[1]] + b[l[2]]
        o = opp[l[0]] + opp[l[1]] + opp[l[2]]

        feat.append(s/2)
        feat.append(o/2)

        if s == 2:
            my_threats += 1

        if o == 2:
            opp_threats += 1

    # リーチ数
    feat.append(my_threats)
    feat.append(opp_threats)

    # 中央
    feat.append(b[4])

    # 角
    feat += [b[0],b[2],b[6],b[8]]

    # 辺
    feat += [b[1],b[3],b[5],b[7]]

    return np.array(feat)


class Net:

    def __init__(self):

        self.w1 = np.random.randn(INPUT,H)*0.5
        self.w2 = np.random.randn(H,H)*0.5
        self.w3 = np.random.randn(H,OUTPUT)*0.5


    def forward(self,x):

        h1 = np.tanh(x @ self.w1)

        h2 = np.tanh(h1 @ self.w2)

        out = h2 @ self.w3

        return out


def move(net, board, player):

    x = features(board, player)

    out = net.forward(x)

    order = np.argsort(-out)

    for m in order:

        if board[m] == 0:
            return m

    return random.choice([i for i in range(9) if board[i]==0])


def play(net1, net2):

    board = np.zeros(9)

    player = 1

    while True:

        if player == 1:

            m = move(net1, board, 1)

        else:

            m = move(net2, board, -1)

        board[m] = player

        w = winner(board)

        if w != 0:
            return w

        player *= -1


def fitness(net, population):

    score = 0

    for _ in range(25):

        opp = random.choice(population)

        r = play(net, opp)

        if r == 1:
            score += 12

        elif r == 2:
            score += 3

        elif r == -1:
            score -= 12

    return score


def crossover(a,b):

    c = Net()

    c.w1 = np.where(np.random.rand(*a.w1.shape)<0.5,a.w1,b.w1)

    c.w2 = np.where(np.random.rand(*a.w2.shape)<0.5,a.w2,b.w2)

    c.w3 = np.where(np.random.rand(*a.w3.shape)<0.5,a.w3,b.w3)

    return c


def mutate(n):

    if random.random() < MUT:

        n.w1 += np.random.randn(*n.w1.shape)*0.2

    if random.random() < MUT:

        n.w2 += np.random.randn(*n.w2.shape)*0.2

    if random.random() < MUT:

        n.w3 += np.random.randn(*n.w3.shape)*0.2


def evolve():

    pop = [Net() for _ in range(POP)]

    for g in range(GEN):

        scores = [(fitness(n,pop),n) for n in pop]

        scores.sort(key=lambda x:x[0], reverse=True)

        best = scores[0][0]

        print("gen",g,"fitness",best)

        new = []

        # エリート保存
        for i in range(ELITE):

            new.append(scores[i][1])

        while len(new) < POP:

            a = random.choice(scores[:60])[1]
            b = random.choice(scores[:60])[1]

            child = crossover(a,b)

            mutate(child)

            new.append(child)

        pop = new

    best = scores[0][1]

    with open("best_ttt_ai.pkl","wb") as f:

        pickle.dump(best,f)

    return best


def human_vs_ai(net):

    board = np.zeros(9)

    while True:

        print(board.reshape(3,3))

        m = int(input("move 0-8:"))

        board[m] = -1

        if winner(board) != 0:

            print("game end")
            break

        ai = move(net, board, 1)

        board[ai] = 1

        if winner(board) != 0:

            print(board.reshape(3,3))
            print("AI win")
            break


if __name__ == "__main__":

    best = evolve()

    human_vs_ai(best)