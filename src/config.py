"""
Cấu hình tham số cho bài toán Drone-Truck Resupply
Tham khảo: Archetti et al. (2018, 2020), Pina-Pardo et al. (2024)
"""

from dataclasses import dataclass
from typing import Tuple


@dataclass
class DepotConfig:
    """Cấu hình kho hàng (depot)"""
    # Hai vị trí có thể: Trung tâm hoặc Biên
    CENTER: Tuple[float, float] = (10.0, 10.0)  # Vị trí trung tâm
    BORDER: Tuple[float, float] = (0.0, 10.0)   # Vị trí biên
    # Vị trí mặc định
    position: Tuple[float, float] = (10.0, 10.0)


@dataclass
class TruckConfig:
    """Tham số xe tải"""
    capacity: int = 50           # M_T: Sức chứa tối đa (số gói hàng)
    speed: float = 30.0          # Tốc độ (km/h)
    service_time: float = 3.0    # δ: Thời gian phục vụ mỗi khách hàng (phút)
    receive_time_at_depot: float = 5.0  # δt: Thời gian nhận hàng tại depot (phút)
    
    @property
    def speed_per_minute(self) -> float:
        """Tốc độ tính theo km/phút"""
        return self.speed / 60.0


@dataclass  
class DroneConfig:
    """Tham số drone - Model Avidrone 210TL"""
    model: str = "Avidrone 210TL"
    payload_capacity_kg: float = 25.0    # Tải trọng tối đa (kg)
    flight_endurance: float = 90.0       # L_d: Thời gian bay tối đa (phút)
    speed: float = 60.0                  # Tốc độ (km/h)
    handling_time_enroute: float = 5.0   # δm: Thời gian giao hàng tại điểm gặp (phút)
    handling_time_depot: float = 5.0     # δd: Thời gian nhận hàng tại depot (phút)
    
    # Sức chứa theo số lượng đơn hàng (Q)
    capacity_small_instance: int = 2     # Cho instance <= 20 khách hàng
    capacity_large_instance: int = 10    # Cho instance lớn hơn
    
    # Trọng lượng mặc định mỗi đơn hàng
    order_weight: float = 1.0            # qi = 1 cho tất cả i
    
    @property
    def speed_per_minute(self) -> float:
        """Tốc độ tính theo km/phút"""
        return self.speed / 60.0
    
    def get_capacity(self, num_customers: int) -> int:
        """Lấy sức chứa drone dựa trên kích thước instance"""
        if num_customers <= 20:
            return self.capacity_small_instance
        return self.capacity_large_instance


@dataclass
class ProblemConfig:
    """Cấu hình tổng thể bài toán"""
    num_trucks: int = 2   # Số lượng xe tải
    num_drones: int = 2   # Số lượng drone
    
    # Cách tính khoảng cách
    truck_distance_metric: str = "manhattan"   # Xe tải dùng khoảng cách Manhattan
    drone_distance_metric: str = "euclidean"   # Drone dùng khoảng cách Euclidean
    
    # Kích thước khu vực phục vụ (20x20 km)
    area_width: float = 20.0
    area_height: float = 20.0


@dataclass
class TabuSearchConfig:
    """Tham số thuật toán Tabu Search"""
    max_iterations_no_improve: int = 500  # IT_max: Số vòng lặp tối đa không cải thiện
    iterations_to_increase_r: int = 50    # IT_r: Số vòng lặp trước khi tăng r
    delta_r: float = 0.5                  # Δr: Bước tăng r
    
    # Tham số phạt (penalty)
    alpha1_initial: float = 1.0   # Phạt vi phạm endurance drone
    alpha2_initial: float = 1.0   # Phạt vi phạm capacity
    beta: float = 0.5             # Hệ số điều chỉnh penalty
    
    # Tham số kích thước tabu list
    routing_tabu_a1: int = 4
    routing_tabu_a2: int = 2
    sampling_tabu_a3: float = 0.1
    sampling_tabu_a4: float = 0.2


@dataclass
class InitialSolutionConfig:
    """Tham số tạo lời giải khởi tạo"""
    # Ngưỡng phân loại ready_time
    ready_time_threshold_ratio: float = 0.3  # 30% của max ready time
    
    # Trọng số đánh giá độ phù hợp drone
    weight_ready_time: float = 40.0   # Trọng số ready_time
    weight_distance: float = 30.0     # Trọng số khoảng cách
    weight_capacity: float = 20.0     # Trọng số capacity
    weight_isolation: float = 10.0    # Trọng số cô lập
    
    # Ngưỡng điểm để coi là phù hợp drone
    drone_suitability_threshold: float = 50.0


# Khởi tạo các instance cấu hình toàn cục
DEPOT = DepotConfig()
TRUCK = TruckConfig()
DRONE = DroneConfig()
PROBLEM = ProblemConfig()
TABU = TabuSearchConfig()
INIT_SOLUTION = InitialSolutionConfig()


def get_config_summary() -> str:
    """Trả về tóm tắt tất cả cấu hình"""
    lines = [
        "=" * 50,
        "CONFIGURATION SUMMARY",
        "=" * 50,
        "",
        "DEPOT:",
        f"  Position: {DEPOT.position}",
        "",
        "TRUCK:",
        f"  Capacity: {TRUCK.capacity} packages",
        f"  Speed: {TRUCK.speed} km/h ({TRUCK.speed_per_minute:.4f} km/min)",
        f"  Service time: {TRUCK.service_time} min",
        f"  Depot receive time: {TRUCK.receive_time_at_depot} min",
        "",
        "DRONE:",
        f"  Model: {DRONE.model}",
        f"  Payload: {DRONE.payload_capacity_kg} kg",
        f"  Endurance: {DRONE.flight_endurance} min",
        f"  Speed: {DRONE.speed} km/h ({DRONE.speed_per_minute:.4f} km/min)",
        f"  Handling time (enroute): {DRONE.handling_time_enroute} min",
        f"  Handling time (depot): {DRONE.handling_time_depot} min",
        "",
        "PROBLEM:",
        f"  Trucks: {PROBLEM.num_trucks}",
        f"  Drones: {PROBLEM.num_drones}",
        f"  Truck distance: {PROBLEM.truck_distance_metric}",
        f"  Drone distance: {PROBLEM.drone_distance_metric}",
        "",
        "=" * 50,
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    print(get_config_summary())
