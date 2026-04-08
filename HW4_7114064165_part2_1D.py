import numpy as np
import matplotlib.pyplot as plt
from cat_and_mouse import Cat_and_Mouse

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
  
if __name__ == '__main__':
    cm = Cat_and_Mouse(rows=1, columns=7, mouseInitLoc=[0,3], 
                   cheeseLocs=[[0,0], [0,6]], stickyLocs=[[0,2]], slipperyLocs=[[0,4]])
    max_episodes = 1500
    agent = QLearningAgent(num_states=cm.numStates, num_actions=cm.numActions, 
                           alpha=0.1, gamma=0.9, epsilon_0=1.0, max_episodes=max_episodes)
    steps_per_episode = []
    for episode in range(max_episodes):
    
        cm.reset(initLoc=[0,3])
        state = cm.currentState()  
        done = False 
        step_count = 0 
    

        while not done:

            action = agent.choose_action(state, episode)
            next_state, reward, done = cm.step(action) 

            agent.update_q(state, action, reward, next_state)
        
            state = next_state
            step_count += 1
        

            if step_count > 500:
                break

        steps_per_episode.append(step_count)

best_policy = agent.get_optimal_policy()
print("Training complete! The optimal policy for the mouse is:", best_policy)

plt.figure(figsize=(10, 5))
plt.plot(steps_per_episode)
plt.xlabel('Episode')
plt.ylabel('Length (Steps)')
plt.title('Q-Learning Performance (1-D Case)')
plt.grid(True)
plt.show()


policy_formatted = best_policy.reshape(-1, 1)
final_steps = cm.policy2gif(policy_formatted, mouseInitLoc=[0,3], filebaseName='1d_optimal_run')
231321321