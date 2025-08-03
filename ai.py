
import numpy as np
from keras._tf_keras.keras import Sequential
from keras._tf_keras.keras.layers import Dense
from keras._tf_keras.keras.models import load_model
from collections import deque
from tetris import LocalTetris
import random

class TetrisAgent:
    def __init__(self, state_size, modelFile = None, epsilon = 1.0):
        self.state_size = state_size
        self.memory = deque(maxlen=30000)
        self.discount = 0.95
        self.epsilon = epsilon
        self.epsilon_min = 0.0001
        self.epsilon_end_episode = 1500
        self.epsilon_decay = (self.epsilon - self.epsilon_min) / self.epsilon_end_episode

        self.batch_size = 512
        self.replay_start = 5000
        self.epochs = 3
        if modelFile is not None:
            self.model = load_model(modelFile)
        else:
            self.model = self.build_model()
    def build_model(self):
        model = Sequential([
                Dense(32, input_dim=self.state_size, activation='relu'),
                Dense(32, activation='relu'),
                Dense(32, activation='relu'),
                Dense(1, activation='linear')
        ])
        model.compile(loss='mse', optimizer='adam')
        return model
    def add_to_memory(self, current_state, next_state, reward, done):
        self.memory.append((current_state, next_state, reward, done))
    def act(self, states):
        states = list(states)
        if random.random() <= self.epsilon:
            return random.choice(states)
        else:
            reshaped_states = np.reshape(states, [len(states), self.state_size])
            values = self.model.predict(reshaped_states, verbose=0)
            best = states[np.argmax(values)]
        return best
    def train(self):
        if len(self.memory) <= self.replay_start:
            return
        batch = random.sample(self.memory, self.batch_size)
        next_states = np.array([x[1] for x in batch])
        next_q = self.model.predict(next_states, verbose=0).flatten()
        
        done_array = np.array([done for _, _, _, done in batch])
        rewards = np.array([reward for _, _, reward, _ in batch])
        new_q = rewards + (1 - done_array) * self.discount * next_q

        x_train = np.array([state for state, _, _, _ in batch])
        y_train = new_q
        self.model.fit(x_train, y_train, batch_size=self.batch_size, epochs=self.epochs, verbose=0)
        if self.epsilon > self.epsilon_min:
            self.epsilon -= self.epsilon_decay
    def save_model(self, name='tetris_model.keras'):
        self.model.save(name)

def train_model():
    env = LocalTetris()
    agent = TetrisAgent(env.get_state_size())

    for generation in range(10):
        agent.epsilon = 1.0
        for episode in range(1800):
            current_state = env.reset()
            done = False
            placed_pieces = 0
            print(f"Running episode: {episode} in Generation: {generation} with Epsilon:{agent.epsilon}")

            while not done and placed_pieces < 20000:
                next_states = {tuple(v):k for k, v in env.get_next_states().items()}
                best_state = agent.act(next_states.keys())
                best_action = next_states[best_state]
                _, reward, done = env.step(best_action[0], best_action[1])
                agent.add_to_memory(current_state, best_state, reward, done)
                current_state = best_state
                placed_pieces += 1
            agent.train()
            agent.save_model()
        agent.save_model(f"generation_{generation}.keras")
if __name__ == "__main__":
    train_model()