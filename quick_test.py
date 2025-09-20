import numpy as np
import matplotlib.pyplot as plt
from gwo import GrayWolfOptimizer, BenchmarkFunctions

def quick_test():
    """
    Test nhanh các chức năng chính của GWO
    """
    print("🔥 GRAY WOLF OPTIMIZER - QUICK TEST")
    print("=" * 50)
    
    # Test 1: Hàm đơn giản
    print("\n✅ Test 1: Sphere Function")
    gwo1 = GrayWolfOptimizer(
        objective_function=BenchmarkFunctions.sphere,
        dim=2,
        search_space=[(-5, 5), (-5, 5)],
        pack_size=20,
        max_iter=50
    )
    best_pos1, best_fitness1 = gwo1.optimize(verbose=False)
    print(f"   Result: {best_fitness1:.8f} (target: 0.0)")
    print(f"   Position: [{best_pos1[0]:.4f}, {best_pos1[1]:.4f}]")
    
    # Test 2: Hàm phức tạp
    print("\n✅ Test 2: Rastrigin Function")
    gwo2 = GrayWolfOptimizer(
        objective_function=BenchmarkFunctions.rastrigin,
        dim=2,
        search_space=[(-5.12, 5.12), (-5.12, 5.12)],
        pack_size=25,
        max_iter=100
    )
    best_pos2, best_fitness2 = gwo2.optimize(verbose=False)
    print(f"   Result: {best_fitness2:.8f} (target: 0.0)")
    print(f"   Position: [{best_pos2[0]:.4f}, {best_pos2[1]:.4f}]")
    
    # Test 3: Hàm tự định nghĩa
    print("\n✅ Test 3: Custom Function")
    def custom_func(x):
        return (x[0] - 1)**2 + (x[1] + 2)**2
    
    gwo3 = GrayWolfOptimizer(
        objective_function=custom_func,
        dim=2,
        search_space=[(-5, 5), (-5, 5)],
        pack_size=15,
        max_iter=80
    )
    best_pos3, best_fitness3 = gwo3.optimize(verbose=False)
    print(f"   Result: {best_fitness3:.8f} (target: 0.0)")
    print(f"   Position: [{best_pos3[0]:.4f}, {best_pos3[1]:.4f}] (target: [1.0, -2.0])")
    
    # Test 4: High dimension
    print("\n✅ Test 4: High-Dimensional (5D)")
    gwo4 = GrayWolfOptimizer(
        objective_function=BenchmarkFunctions.sphere,
        dim=5,
        search_space=[(-3, 3)] * 5,
        pack_size=30,
        max_iter=100
    )
    best_pos4, best_fitness4 = gwo4.optimize(verbose=False)
    print(f"   Result: {best_fitness4:.8f} (target: 0.0)")
    print(f"   Position norm: {np.linalg.norm(best_pos4):.6f}")
    
    # Đánh giá kết quả
    print("\n" + "=" * 50)
    print("📊 EVALUATION SUMMARY")
    print("=" * 50)
    
    tests = [
        ("Sphere 2D", best_fitness1, 0.0, 0.001),
        ("Rastrigin 2D", best_fitness2, 0.0, 0.1),
        ("Custom 2D", best_fitness3, 0.0, 0.001),
        ("Sphere 5D", best_fitness4, 0.0, 0.01)
    ]
    
    passed = 0
    for name, result, target, threshold in tests:
        error = abs(result - target)
        status = "✅ PASS" if error < threshold else "❌ FAIL"
        print(f"{name:<15}: {result:.6f} (error: {error:.6f}) {status}")
        if error < threshold:
            passed += 1
    
    print(f"\nOverall: {passed}/{len(tests)} tests passed")
    
    if passed == len(tests):
        print("🎉 ALL TESTS PASSED! GWO is working correctly!")
    else:
        print("⚠️  Some tests failed. This might be due to randomness in optimization.")
    
    # Vẽ convergence curves
    plt.figure(figsize=(12, 8))
    
    plt.subplot(2, 2, 1)
    plt.plot(gwo1.convergence_curve, 'b-', linewidth=2)
    plt.title('Sphere Function')
    plt.ylabel('Fitness')
    plt.yscale('log')
    plt.grid(True)
    
    plt.subplot(2, 2, 2)
    plt.plot(gwo2.convergence_curve, 'r-', linewidth=2)
    plt.title('Rastrigin Function')
    plt.ylabel('Fitness')
    plt.yscale('log')
    plt.grid(True)
    
    plt.subplot(2, 2, 3)
    plt.plot(gwo3.convergence_curve, 'g-', linewidth=2)
    plt.title('Custom Function')
    plt.xlabel('Iteration')
    plt.ylabel('Fitness')
    plt.yscale('log')
    plt.grid(True)
    
    plt.subplot(2, 2, 4)
    plt.plot(gwo4.convergence_curve, 'm-', linewidth=2)
    plt.title('Sphere 5D')
    plt.xlabel('Iteration')
    plt.ylabel('Fitness')
    plt.yscale('log')
    plt.grid(True)
    
    plt.suptitle('GWO Convergence on Different Problems')
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    quick_test()
