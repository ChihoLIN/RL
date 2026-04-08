import numpy as np
class QLearningAgent:
    def __init__(self, num_states, num_actions, alpha=0.1, gamma=0.9, epsilon_0=1.0, max_episodes=1000):
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon_0 = epsilon_0
        self.max_episodes = max_episodes
        self.num_actions = num_actions
        self.Q_table = np.zeros((num_states, num_actions))  

    def get_epsilon(self, current_episode):
        epsilon = self.epsilon_0 - (self.epsilon_0 / self.max_episodes) * current_episode 
        return max(0, epsilon)

    def choose_action(self, state, current_episode):
        epsilon = self.get_epsilon(current_episode)
        if np.random.rand() < epsilon:
            action = np.random.randint(0, self.num_actions)
        else:
            action = np.argmax(self.Q_table[state])
        return action


    def update_q(self, state, action, reward, next_state, done=False):
        if done:
            next_max_q = 0  
        else:
            next_max_q = np.max(self.Q_table[next_state])
        self.Q_table[state, action] += self.alpha * (reward + self.gamma * next_max_q - self.Q_table[state, action])
        

    def get_optimal_policy(self):
        optimal_policy = np.argmax(self.Q_table, axis=1)  
        return optimal_policy