from ai import TetrisAgent
from tetris import LocalTetris
from visualizer import TetrisVisualizer
import random

def random_player():
    done = False
    env = LocalTetris()
    env.reset()
    visualizer = TetrisVisualizer(env)
    placed_pieces = 0
    while not done:
        next_states = {tuple(v): k for k, v in env.get_next_states().items()}
        random_state = random.choice(list(next_states.keys()))
        random_action = next_states[random_state]
        _, _, done = env.step(random_action[0], random_action[1])
        visualizer.visualize()
        placed_pieces += 1
    visualizer.close()
    return (env.get_game_score(), placed_pieces)

def AIPlayer():
    max_placed_pieces = 10000
    placed_pieces = 0
    total_lines_cleared = 0
    env = LocalTetris()
    env.reset()
    agent = TetrisAgent(env.get_state_size(), modelFile='model.keras', epsilon=0)
    visualizer = TetrisVisualizer(env)
    done = False

    while not done and placed_pieces <= max_placed_pieces:
        next_states = {tuple(v): k for k, v in env.get_next_states().items()}
        best_state = agent.act(next_states.keys())
        best_action = next_states[best_state]
        _, _, done = env.step(best_action[0], best_action[1])
        total_lines_cleared += env.cleared_lines
        visualizer.visualize()
        placed_pieces += 1
    visualizer.close()
    return (total_lines_cleared, env.get_game_score(), placed_pieces)

def test_random():
    results = []
    for i in range(1000):
        results.append(random_player())
    max_score = max(result[0] for result in results)
    max_placed_pieces = max(result[1] for result in results)
    print(f"Max score: {max_score}")
    print(f"Max placed_pieces: {max_placed_pieces}")

def test_agent():
    results = []
    sims = 5
    for i in range(sims):
        results.append(AIPlayer())
    earliest_death = min(result[2] for result in results)
    early_deaths = sum(1 for result in results if result[2] < 10000)
    average_score = sum(result[1] for result in results) / sims
    average_lines_cleared = sum(result[0] for result in results) / sims
    print(f"Earliest death(placed_pieces): {earliest_death}")
    print(f"Average score: {average_score:.4f}")
    print(f"Average lines cleared: {average_lines_cleared:.4f}")
    print(f"Early deaths: {early_deaths}")

if __name__ == "__main__":
    AIPlayer()