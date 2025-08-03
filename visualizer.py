from tetris import LocalTetris
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

class TetrisVisualizer:
    def __init__(self, env: LocalTetris):
        self.env = env
        self.fig = plt.figure(figsize=(12, 8))
        gs = gridspec.GridSpec(2, 2, height_ratios=[6, 2], width_ratios=[4, 1]) 
        self.score_text = None

        self.ax_tetris = self.fig.add_subplot(gs[:, 0]) 
        self.ax_current_piece = self.fig.add_subplot(gs[0, 1]) 
        self.ax_next_piece = self.fig.add_subplot(gs[1, 1]) 
        plt.subplots_adjust(hspace=0.3) 
    def draw_grid(self, grid, ax, title="Tetris Grid"):
        ax.clear()
        ax.imshow(grid, cmap="Greys", interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title)

    def draw_piece(self, piece, ax, title):
        ax.clear() 
        if piece is None: 
            grid = np.zeros((4, 4)) 
        else:
            rotation = piece.spawn_rotation 
            grid = np.zeros((4, 4), dtype=int) 
            piece_height, piece_width = rotation.shape
            grid[:piece_height, :piece_width] = rotation
        ax.imshow(grid, cmap="Greys", interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title)
    def display_score(self):
        if self.score_text:
            self.score_text.remove()
        
        bbox = self.ax_tetris.get_position()
        x_center = (bbox.x0 + bbox.x1) / 2 
        y_bottom = bbox.y0 - 0.05

        self.score_text = self.fig.text(x_center, y_bottom, f"Score: {self.env.score}", fontsize=18, ha='center', va='top')
    def visualize(self):
        self.draw_grid(self.env.grid, self.ax_tetris, title="Tetris Grid")
        self.draw_piece(self.env.current_piece, self.ax_current_piece, title="Current Piece")
        self.draw_piece(self.env.next_piece, self.ax_next_piece, title="Next Piece")
        self.display_score()
        
        plt.pause(0.01)
    def close(self):
        plt.close(self.fig)