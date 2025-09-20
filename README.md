# Gray Wolf Optimizer (GWO) Demo

Đây là demo thuật toán Gray Wolf Optimizer (GWO) được implement bằng Python.

## Thuật toán Gray Wolf Optimizer

Gray Wolf Optimizer là một thuật toán tối ưu hóa meta-heuristic được phát triển bởi Mirjalili et al. (2014), lấy ý tưởng từ hành vi săn mồi và cấu trúc xã hội của bầy sói xám.

### Đặc điểm chính:
- **Alpha (α)**: Sói đầu đàn - giải pháp tốt nhất
- **Beta (β)**: Sói phó - giải pháp tốt thứ hai  
- **Delta (δ)**: Sói thăm dò - giải pháp tốt thứ ba
- **Omega (ω)**: Các sói còn lại - các giải pháp khác

## Cấu trúc Project

```
Demo_GWO/
├── gwo.py              # Implementation thuật toán GWO
├── demo.py             # Script demo với các ví dụ
├── README.md           # File này
├── requirements.txt    # Dependencies
└── examples/           # Các ví dụ chi tiết
```

## Cài đặt

1. **Clone hoặc download project**
2. **Cài đặt dependencies:**
```bash
pip install -r requirements.txt
```

## Sử dụng

### 1. Chạy Demo Cơ Bản
```bash
python demo.py
```

### 2. Sử dụng trong Code

```python
from gwo import GrayWolfOptimizer, BenchmarkFunctions

# Tạo optimizer
gwo = GrayWolfOptimizer(
    objective_function=BenchmarkFunctions.sphere,
    dim=2,
    search_space=[(-5, 5), (-5, 5)],
    pack_size=30,
    max_iter=500
)

# Chạy optimization
best_position, best_fitness = gwo.optimize()
print(f"Best solution: {best_position}")
print(f"Best fitness: {best_fitness}")

# Vẽ đồ thị convergence
gwo.plot_convergence()
```

## Các Benchmark Functions

Demo bao gồm các hàm test chuẩn:

1. **Sphere Function**: `f(x) = Σx²`
2. **Rastrigin Function**: `f(x) = An + Σ[x² - A·cos(2πx)]`
3. **Ackley Function**: Hàm phức tạp với nhiều local minima
4. **Rosenbrock Function**: "Banana function" 
5. **Griewank Function**: Hàm có nhiều local optima

## Tùy chỉnh

### Tạo Hàm Objective Function riêng:
```python
def my_function(x):
    # x là numpy array
    return x[0]**2 + x[1]**2 + np.sin(x[0]) + np.cos(x[1])

gwo = GrayWolfOptimizer(
    objective_function=my_function,
    dim=2,
    search_space=[(-10, 10), (-10, 10)],
    pack_size=25,
    max_iter=300
)
```

### Tùy chỉnh Parameters:
- `pack_size`: Số lượng sói (thường 20-50)
- `max_iter`: Số vòng lặp tối đa
- `search_space`: Không gian tìm kiếm cho từng dimension

## Features

### 1. Visualization
- Convergence curves
- 2D animation cho bài toán 2 chiều
- So sánh hiệu suất trên nhiều functions

### 2. Monitoring
- Theo dõi quá trình optimization
- Lưu lịch sử positions của các sói
- Tracking alpha, beta, delta wolves

### 3. Benchmarking
- So sánh với multiple functions
- Đánh giá hiệu suất
- Export kết quả

## Ví dụ Kết quả

```
DEMO 1: Sphere Function (2D)
Global minimum: f(0,0) = 0
============================================================
Iteration 0: Best fitness = 2.456789
Iteration 50: Best fitness = 0.001234
Iteration 100: Best fitness = 0.000001

Results:
Best position: [0.000123, -0.000456]
Best fitness: 0.000001
Error from global optimum: 0.000001
```

## Tham khảo

Mirjalili, S., Mirjalili, S. M., & Lewis, A. (2014). Grey wolf optimizer. Advances in engineering software, 69, 46-61.

## License

MIT License - Tự do sử dụng cho mục đích học tập và nghiên cứu.
