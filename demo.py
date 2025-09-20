"""
Demo script for Gray Wolf Optimizer (GWO)
Demonstrates the usage of GWO on various benchmark functions
"""

import numpy as np
import matplotlib.pyplot as plt
from gwo import GrayWolfOptimizer, BenchmarkFunctions

def demo_sphere_function():
    """
    Demo GWO on Sphere function (2D)
    """
    print("=" * 60)
    print("DEMO 1: Sphere Function (2D)")
    print("Global minimum: f(0,0) = 0")
    print("=" * 60)
    
    # Setup optimization
    dim = 2
    search_space = [(-5, 5), (-5, 5)]
    pack_size = 20
    max_iter = 100
    
    # Create optimizer
    gwo = GrayWolfOptimizer(
        objective_function=BenchmarkFunctions.sphere,
        dim=dim,
        search_space=search_space,
        pack_size=pack_size,
        max_iter=max_iter
    )
    
    # Run optimization
    best_pos, best_fitness = gwo.optimize()
    
    print(f"\nResults:")
    print(f"Best position: [{best_pos[0]:.6f}, {best_pos[1]:.6f}]")
    print(f"Best fitness: {best_fitness:.6f}")
    print(f"Error from global optimum: {abs(best_fitness - 0):.6f}")
    
    # Plot convergence
    gwo.plot_convergence()
    
    return gwo

def demo_rastrigin_function():
    """
    Demo GWO on Rastrigin function (2D)
    """
    print("=" * 60)
    print("DEMO 2: Rastrigin Function (2D)")
    print("Global minimum: f(0,0) = 0")
    print("=" * 60)
    
    # Setup optimization
    dim = 2
    search_space = [(-5.12, 5.12), (-5.12, 5.12)]
    pack_size = 30
    max_iter = 200
    
    # Create optimizer
    gwo = GrayWolfOptimizer(
        objective_function=BenchmarkFunctions.rastrigin,
        dim=dim,
        search_space=search_space,
        pack_size=pack_size,
        max_iter=max_iter
    )
    
    # Run optimization
    best_pos, best_fitness = gwo.optimize()
    
    print(f"\nResults:")
    print(f"Best position: [{best_pos[0]:.6f}, {best_pos[1]:.6f}]")
    print(f"Best fitness: {best_fitness:.6f}")
    print(f"Error from global optimum: {abs(best_fitness - 0):.6f}")
    
    # Plot convergence
    gwo.plot_convergence()
    
    return gwo

def demo_ackley_function():
    """
    Demo GWO on Ackley function (2D)
    """
    print("=" * 60)
    print("DEMO 3: Ackley Function (2D)")
    print("Global minimum: f(0,0) = 0")
    print("=" * 60)
    
    # Setup optimization
    dim = 2
    search_space = [(-32.768, 32.768), (-32.768, 32.768)]
    pack_size = 25
    max_iter = 300
    
    # Create optimizer
    gwo = GrayWolfOptimizer(
        objective_function=BenchmarkFunctions.ackley,
        dim=dim,
        search_space=search_space,
        pack_size=pack_size,
        max_iter=max_iter
    )
    
    # Run optimization
    best_pos, best_fitness = gwo.optimize()
    
    print(f"\nResults:")
    print(f"Best position: [{best_pos[0]:.6f}, {best_pos[1]:.6f}]")
    print(f"Best fitness: {best_fitness:.6f}")
    print(f"Error from global optimum: {abs(best_fitness - 0):.6f}")
    
    # Plot convergence
    gwo.plot_convergence()
    
    return gwo

def demo_high_dimensional():
    """
    Demo GWO on high-dimensional Sphere function (10D)
    """
    print("=" * 60)
    print("DEMO 4: High-Dimensional Sphere Function (10D)")
    print("Global minimum: f(0,0,...,0) = 0")
    print("=" * 60)
    
    # Setup optimization
    dim = 10
    search_space = [(-5, 5)] * dim
    pack_size = 40
    max_iter = 500
    
    # Create optimizer
    gwo = GrayWolfOptimizer(
        objective_function=BenchmarkFunctions.sphere,
        dim=dim,
        search_space=search_space,
        pack_size=pack_size,
        max_iter=max_iter
    )
    
    # Run optimization
    best_pos, best_fitness = gwo.optimize()
    
    print(f"\nResults:")
    print(f"Best position: {best_pos}")
    print(f"Best fitness: {best_fitness:.6f}")
    print(f"Error from global optimum: {abs(best_fitness - 0):.6f}")
    
    # Plot convergence
    gwo.plot_convergence()
    
    return gwo

def demo_custom_function():
    """
    Demo GWO on a custom function
    """
    print("=" * 60)
    print("DEMO 5: Custom Function")
    print("f(x,y) = x² + y² + sin(5x) + cos(5y)")
    print("=" * 60)
    
    def custom_function(x):
        return x[0]**2 + x[1]**2 + np.sin(5*x[0]) + np.cos(5*x[1])
    
    # Setup optimization
    dim = 2
    search_space = [(-2, 2), (-2, 2)]
    pack_size = 25
    max_iter = 200
    
    # Create optimizer
    gwo = GrayWolfOptimizer(
        objective_function=custom_function,
        dim=dim,
        search_space=search_space,
        pack_size=pack_size,
        max_iter=max_iter
    )
    
    # Run optimization
    best_pos, best_fitness = gwo.optimize()
    
    print(f"\nResults:")
    print(f"Best position: [{best_pos[0]:.6f}, {best_pos[1]:.6f}]")
    print(f"Best fitness: {best_fitness:.6f}")
    
    # Plot convergence
    gwo.plot_convergence()
    
    return gwo

def compare_functions():
    """
    Compare GWO performance on different benchmark functions
    """
    print("=" * 60)
    print("COMPARISON: GWO Performance on Different Functions")
    print("=" * 60)
    
    functions = [
        ("Sphere", BenchmarkFunctions.sphere, [(-5, 5), (-5, 5)]),
        ("Rastrigin", BenchmarkFunctions.rastrigin, [(-5.12, 5.12), (-5.12, 5.12)]),
        ("Ackley", BenchmarkFunctions.ackley, [(-32.768, 32.768), (-32.768, 32.768)]),
        ("Rosenbrock", BenchmarkFunctions.rosenbrock, [(-2.048, 2.048), (-2.048, 2.048)])
    ]
    
    results = []
    convergence_curves = []
    
    for name, func, search_space in functions:
        print(f"\nOptimizing {name} function...")
        
        gwo = GrayWolfOptimizer(
            objective_function=func,
            dim=2,
            search_space=search_space,
            pack_size=30,
            max_iter=200
        )
        
        best_pos, best_fitness = gwo.optimize(verbose=False)
        results.append((name, best_fitness, best_pos))
        convergence_curves.append((name, gwo.convergence_curve))
    
    # Display results
    print("\n" + "=" * 80)
    print("FINAL COMPARISON RESULTS")
    print("=" * 80)
    print(f"{'Function':<15} {'Best Fitness':<15} {'Best Position'}")
    print("-" * 60)
    
    for name, fitness, position in results:
        pos_str = f"[{position[0]:.3f}, {position[1]:.3f}]"
        print(f"{name:<15} {fitness:<15.6f} {pos_str}")
    
    # Plot comparison
    plt.figure(figsize=(12, 8))
    for name, curve in convergence_curves:
        plt.plot(curve, label=name, linewidth=2)
    
    plt.title('GWO Convergence Comparison on Different Functions')
    plt.xlabel('Iteration')
    plt.ylabel('Best Fitness (log scale)')
    plt.yscale('log')
    plt.legend()
    plt.grid(True)
    plt.show()

def main():
    """
    Main demo function
    """
    print("GRAY WOLF OPTIMIZER (GWO) DEMONSTRATION")
    print("Authors: Inspired by Mirjalili et al. (2014)")
    print("Implementation: Python Demo")
    print("\n")
    
    while True:
        print("\nSelect a demo to run:")
        print("1. Sphere Function (2D)")
        print("2. Rastrigin Function (2D)")
        print("3. Ackley Function (2D)")
        print("4. High-Dimensional Sphere (10D)")
        print("5. Custom Function")
        print("6. Compare All Functions")
        print("7. Run All Demos")
        print("0. Exit")
        
        choice = input("\nEnter your choice (0-7): ").strip()
        
        if choice == '0':
            print("Goodbye!")
            break
        elif choice == '1':
            demo_sphere_function()
        elif choice == '2':
            demo_rastrigin_function()
        elif choice == '3':
            demo_ackley_function()
        elif choice == '4':
            demo_high_dimensional()
        elif choice == '5':
            demo_custom_function()
        elif choice == '6':
            compare_functions()
        elif choice == '7':
            print("Running all demos...")
            demo_sphere_function()
            demo_rastrigin_function()
            demo_ackley_function()
            demo_high_dimensional()
            demo_custom_function()
            compare_functions()
        else:
            print("Invalid choice. Please try again.")

if __name__ == "__main__":
    main()
