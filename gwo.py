import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import random

class GrayWolfOptimizer:
    
    def __init__(self, objective_function, dim, search_space, pack_size=30, max_iter=500):
        """
        Initialize GWO optimizer
        
        Parameters:
        - objective_function: Hàm cần tối ưu hóa (f(x) → scalar)
        - dim: Số chiều của bài toán (ví dụ: 2D, 3D, 10D...)
        - search_space: Miền tìm kiếm cho mỗi biến [(-5,5), (-3,8)]
        - pack_size: Số lượng sói trong bầy
        - max_iter: Số vòng lặp tối đa
        """
        self.objective_function = objective_function
        self.dim = dim
        self.search_space = search_space
        self.pack_size = pack_size
        self.max_iter = max_iter
        
        # Initialize wolf positions
        self.positions = np.random.uniform(
            low=[space[0] for space in search_space],
            high=[space[1] for space in search_space],
            size=(pack_size, dim)
        )
        
        # Initialize alpha, beta, delta wolves
        self.alpha_pos = np.zeros(dim)
        self.beta_pos = np.zeros(dim)
        self.delta_pos = np.zeros(dim)
        
        self.alpha_score = float('inf')
        self.beta_score = float('inf')
        self.delta_score = float('inf')
        
        # For tracking convergence
        self.convergence_curve = []
        self.history = []
        
    def optimize(self, verbose=True):
        """
        Main optimization loop
        """
        for iteration in range(self.max_iter):
            # Calculate fitness for each wolf
            for i in range(self.pack_size):
                # Ensure wolves stay within search space
                self.positions[i] = np.clip(self.positions[i], 
                                          [space[0] for space in self.search_space],
                                          [space[1] for space in self.search_space])
                
                # Calculate fitness
                fitness = self.objective_function(self.positions[i])
                
                # Update alpha, beta, delta
                if fitness < self.alpha_score:
                    self.alpha_score = fitness
                    self.alpha_pos = self.positions[i].copy()
                
                if fitness > self.alpha_score and fitness < self.beta_score:
                    self.beta_score = fitness
                    self.beta_pos = self.positions[i].copy()
                
                if fitness > self.alpha_score and fitness > self.beta_score and fitness < self.delta_score:
                    self.delta_score = fitness
                    self.delta_pos = self.positions[i].copy()
            
            # Update a (linearly decreased from 2 to 0)
            a = 2 - iteration * (2.0 / self.max_iter)
            
            # Update position of each wolf
            for i in range(self.pack_size):
                for j in range(self.dim):
                    # Calculate coefficients
                    r1 = random.random()
                    r2 = random.random()
                    A1 = 2 * a * r1 - a
                    C1 = 2 * r2
                    
                    r1 = random.random()
                    r2 = random.random()
                    A2 = 2 * a * r1 - a
                    C2 = 2 * r2
                    
                    r1 = random.random()
                    r2 = random.random()
                    A3 = 2 * a * r1 - a
                    C3 = 2 * r2
                    
                    # Calculate distance from alpha, beta, delta
                    D_alpha = abs(C1 * self.alpha_pos[j] - self.positions[i, j])
                    D_beta = abs(C2 * self.beta_pos[j] - self.positions[i, j])
                    D_delta = abs(C3 * self.delta_pos[j] - self.positions[i, j])
                    
                    # Calculate positions based on alpha, beta, delta
                    X1 = self.alpha_pos[j] - A1 * D_alpha
                    X2 = self.beta_pos[j] - A2 * D_beta
                    X3 = self.delta_pos[j] - A3 * D_delta
                    
                    # Update position
                    self.positions[i, j] = (X1 + X2 + X3) / 3
            
            # Save convergence data
            self.convergence_curve.append(self.alpha_score)
            self.history.append(self.positions.copy())
            
            if verbose and iteration % 50 == 0:
                print(f"Iteration {iteration}: Best fitness = {self.alpha_score:.6f}")
        
        if verbose:
            print(f"Final iteration {self.max_iter}: Best fitness = {self.alpha_score:.6f}")
            print(f"Best position: {self.alpha_pos}")
        
        return self.alpha_pos, self.alpha_score
    
    def plot_convergence(self):
        """
        Plot convergence curve
        """
        plt.figure(figsize=(10, 6))
        plt.plot(self.convergence_curve, 'b-', linewidth=2)
        plt.title('GWO Convergence Curve')
        plt.xlabel('Iteration')
        plt.ylabel('Best Fitness')
        plt.grid(True)
        plt.show()
    
    def animate_2d(self, function_name="Function"):
        """
        Create animation for 2D problems
        """
        if self.dim != 2:
            print("Animation only available for 2D problems")
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Plot function contour
        x_range = self.search_space[0]
        y_range = self.search_space[1]
        x = np.linspace(x_range[0], x_range[1], 100)
        y = np.linspace(y_range[0], y_range[1], 100)
        X, Y = np.meshgrid(x, y)
        Z = np.array([[self.objective_function([x_val, y_val]) for x_val in x] for y_val in y])
        
        ax1.contour(X, Y, Z, levels=20, alpha=0.6)
        ax1.set_title(f'GWO on {function_name}')
        ax1.set_xlabel('X1')
        ax1.set_ylabel('X2')
        
        # Initialize scatter plot with initial data to avoid legend issues
        if len(self.positions) > 0:
            scat = ax1.scatter(self.positions[:, 0], self.positions[:, 1], c='red', s=30, alpha=0.7, label='Wolf Pack')
        else:
            scat = ax1.scatter([], [], c='red', s=30, alpha=0.7, label='Wolf Pack')
        
        # Target position (theoretical optimum) 
        if function_name == "Demo Function":
            target_pos = [3, 4]  # Known optimum for demo function
            ax1.scatter(target_pos[0], target_pos[1], c='gold', s=150, marker='*', 
                       label='Target (Prey)', edgecolors='black', linewidth=2)
        
        # Best found position (Alpha) - initialize with alpha position
        alpha_point = ax1.scatter([self.alpha_pos[0]], [self.alpha_pos[1]], c='blue', s=100, marker='o', label='Best Found (Alpha)')
        
        # Create legend once and make it static
        legend = ax1.legend(loc='upper right')
        legend.set_draggable(False)
        
        # Convergence plot
        line, = ax2.plot([], [], 'b-', linewidth=2)
        ax2.set_title('Convergence')
        ax2.set_xlabel('Iteration')
        ax2.set_ylabel('Best Fitness')
        
        # Cố định scale cho convergence plot
        ax2.set_xlim(0, 100)      # Trục hoành: 0-100 iterations
        ax2.set_ylim(-0.5, 12)    # Trục tung: -0.5 đến 12 fitness
        
        ax2.grid(True)
        
        def animate(frame):
            if frame < len(self.history):
                positions = self.history[frame]
                scat.set_offsets(positions)
                
                # Update alpha position - use final alpha position for all frames for simplicity
                alpha_point.set_offsets([self.alpha_pos])
                
                # Update convergence plot
                if frame < len(self.convergence_curve):
                    line.set_data(range(frame + 1), self.convergence_curve[:frame + 1])
                    # KHÔNG gọi relim() và autoscale_view() để giữ scale cố định
                
            return scat, alpha_point, line
        
        anim = FuncAnimation(fig, animate, frames=len(self.history), 
                           interval=150, blit=True, repeat=True, cache_frame_data=False)
        plt.tight_layout()
        plt.show()
        return anim

# Benchmark functions for testing
class BenchmarkFunctions:
    """
    Collection of benchmark functions for optimization testing
    """
    
    @staticmethod
    def sphere(x):
        """
        Sphere function: f(x) = sum(x_i^2)
        Global minimum: f(0,...,0) = 0
        """
        return np.sum(x**2)
    
    @staticmethod
    def rastrigin(x):
        """
        Rastrigin function: f(x) = An + sum(x_i^2 - A*cos(2*pi*x_i))
        Global minimum: f(0,...,0) = 0
        """
        A = 10
        n = len(x)
        return A * n + np.sum(x**2 - A * np.cos(2 * np.pi * x))
    
    @staticmethod
    def ackley(x):
        """
        Ackley function
        Global minimum: f(0,...,0) = 0
        """
        a = 20
        b = 0.2
        c = 2 * np.pi
        n = len(x)
        
        sum1 = np.sum(x**2)
        sum2 = np.sum(np.cos(c * x))
        
        return -a * np.exp(-b * np.sqrt(sum1 / n)) - np.exp(sum2 / n) + a + np.exp(1)
    
    @staticmethod
    def rosenbrock(x):
        """
        Rosenbrock function
        Global minimum: f(1,...,1) = 0
        """
        return np.sum(100 * (x[1:] - x[:-1]**2)**2 + (1 - x[:-1])**2)
    
    @staticmethod
    def griewank(x):
        """
        Griewank function
        Global minimum: f(0,...,0) = 0
        """
        sum_part = np.sum(x**2) / 4000
        prod_part = np.prod(np.cos(x / np.sqrt(np.arange(1, len(x) + 1))))
        return sum_part - prod_part + 1
