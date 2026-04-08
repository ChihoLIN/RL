import numpy as np
gamma = 0.9
R_pi= np.zeros(25)
P_pi= np.zeros((25,25))
actions = [(-1,0),(1,0),(0,-1),(0,1)]
for r in range(5):
    for c in range(5):
        s= r * 5 + c
        for dr, dc in actions:
            if r == 0 and c == 1:
                next_r, next_c = 4, 1
                reward = 10.0
            elif r == 0 and c == 3:
                next_r, next_c = 2, 3
                reward = 5.0
            else:
                next_r = r+dr
                next_c = c+dc
                if next_r < 0 or next_r >= 5 or next_c < 0 or next_c >= 5:
                    next_r, next_c = r, c
                    reward = -1.0
                else:
                    reward= 0.0
            s_prime = next_r * 5 + next_c
            P_pi[s,s_prime] += 0.25
            R_pi[s] += 0.25 * reward

I = np.eye(25)
V = np.linalg.solve(I - gamma *  P_pi, R_pi)

print("Optimal Value Function v_pi:")
print(V.reshape(5,5).round(1))