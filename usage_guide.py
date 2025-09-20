"""
🐺 HƯỚNG DẪN SỬ DỤNG GRAY WOLF OPTIMIZER (GWO) 
===============================================

Cách sử dụng cơ bản trong 3 bước đơn giản:
"""

from gwo import GrayWolfOptimizer
import numpy as np
import matplotlib.pyplot as plt

# 📝 BƯỚC 1: ĐỊNH NGHĨA HÀM MỤC TIÊU
# ===================================

def my_function(x):
    """
    Hàm mục tiêu - mô phỏng việc tìm con mồi
    Con mồi ở vị trí (3, 4) với fitness = 0
    """
    return (x[0] - 3)**2 + (x[1] - 4)**2

# 📝 BƯỚC 2: TẠO VÀ CẤU HÌNH GWO
# ===============================

print("BÀI TOÁN DEMO: Đàn sói săn mồi")
print("   Con mồi (Prey) ở vị trí: (3, 4)")  
print("   Mục tiêu: Tất cả sói tìm đến vị trí con mồi")
print("   Hàm số: f(x,y) = (x-3)² + (y-4)² → minimum = 0")

gwo = GrayWolfOptimizer(
    objective_function=my_function,   # Hàm cần tối ưu
    dim=2,                           # Số chiều (dimension)
    search_space=[(-10, 10), (-10, 10)],  # Miền tìm kiếm cho mỗi biến
    pack_size=30,                    # Số lượng sói (thường 20-50)
    max_iter=100                     # Số vòng lặp tối đa
)

#  BƯỚC 3: CHẠY TỐI ƯU HÓA VÀ NHẬN KẾT QUẢ
# ==========================================

print("\n Bắt đầu tối ưu hóa...")
best_position, best_fitness = gwo.optimize()

print(f"\n KẾT QUẢ SĂNN MỒI:")
print(f"    Alpha tìm thấy: [{best_position[0]:.6f}, {best_position[1]:.6f}]")
print(f"    Vị trí con mồi: [3.000000, 4.000000]")
print(f"    Distance to prey: {best_fitness:.8f}")
print(f"    Độ chính xác: {abs(best_fitness):.8f}")

print(f"\n PHÂN TÍCH:")
print(f"    Alpha: Sói tốt nhất (gần con mồi nhất)")
print(f"    Beta: Sói tốt thứ 2") 
print(f"    Delta: Sói tốt thứ 3")
print(f"    Tất cả đều hướng về con mồi ở (3,4)!")

#  HIỂN THỊ ĐỒ THỊ CONVERGENCE
gwo.plot_convergence()

# 🎥 TẠO ANIMATION CHO BÀI TOÁN 2D (tùy chọn)
if gwo.dim == 2:
    print("\n Tạo animation...")
    animation = gwo.animate_2d("Demo Function")

# Vẽ đồ thị 3D của hàm số và điểm tối ưu
    fig = plt.figure(figsize=(12, 5))
    
    # Subplot 1: Contour plot
    ax1 = fig.add_subplot(121)
    x_range = np.linspace(-5, 7, 100)
    y_range = np.linspace(-2, 8, 100)
    X, Y = np.meshgrid(x_range, y_range)
    Z = (X - 3)**2 + (Y - 4)**2

    contour = ax1.contour(X, Y, Z, levels=20)
    ax1.clabel(contour, inline=True, fontsize=8)
    ax1.plot(3, 4, 'r*', markersize=15, label='Minimum lý thuyết (3,4)')
    ax1.plot(best_position[0], best_position[1], 'bo', markersize=10, label='GWO result')
    ax1.set_xlabel('x')
    ax1.set_ylabel('y')
    ax1.set_title('Contour Plot')
    ax1.legend()
    ax1.grid(True)
    
    # Subplot 2: 3D surface
    ax2 = fig.add_subplot(122, projection='3d')
    ax2.plot_surface(X, Y, Z, alpha=0.6, cmap='viridis')
    ax2.scatter([3], [4], [0], color='red', s=100, label='Minimum lý thuyết')
    ax2.scatter([best_position[0]], [best_position[1]], [best_fitness], 
               color='blue', s=100, label='GWO result')
    ax2.set_xlabel('x')
    ax2.set_ylabel('y')
    ax2.set_zlabel('f(x,y)')
    ax2.set_title('3D Surface')
    ax2.legend()
    
    plt.tight_layout()
    plt.show()

print("\n HOÀN THÀNH! Đàn sói đã tìm thấy con mồi!")
print("\n TÓM TẮT:")
print("    Con mồi = Vị trí tối ưu (3,4)")
print("    Alpha, Beta, Delta = 3 sói dẫn đầu tìm con mồi")
print("    Tất cả sói di chuyển để săn con mồi")
