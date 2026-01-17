"""
Các hàm tiện ích cho bài toán Drone-Truck Resupply
Tính khoảng cách, thời gian di chuyển, timeline, v.v.
"""

import math
from typing import Tuple, List, Optional

from src.config import TRUCK, DRONE, DEPOT, PROBLEM


# ============================================
# CÁC HÀM TÍNH KHOẢNG CÁCH
# ============================================

def euclidean_distance(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    """
    Tính khoảng cách Euclidean (đường chim bay) giữa 2 điểm
    Công thức: sqrt((x1-x2)^2 + (y1-y2)^2)
    """
    return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)


def manhattan_distance(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    """
    Tính khoảng cách Manhattan (đường phố) giữa 2 điểm
    Công thức: |x1-x2| + |y1-y2|
    """
    return abs(p1[0] - p2[0]) + abs(p1[1] - p2[1])


def get_truck_distance(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    """
    Tính khoảng cách cho xe tải (sử dụng metric được cấu hình)
    Mặc định: Manhattan (xe tải đi theo đường phố)
    """
    if PROBLEM.truck_distance_metric == "manhattan":
        return manhattan_distance(p1, p2)
    return euclidean_distance(p1, p2)


def get_drone_distance(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    """
    Tính khoảng cách cho drone (sử dụng metric được cấu hình)
    Mặc định: Euclidean (drone bay đường thẳng)
    """
    if PROBLEM.drone_distance_metric == "euclidean":
        return euclidean_distance(p1, p2)
    return manhattan_distance(p1, p2)


# ============================================
# CÁC HÀM TÍNH THỜI GIAN DI CHUYỂN
# ============================================

def truck_travel_time(distance: float) -> float:
    """
    Tính thời gian xe tải di chuyển (phút)
    Công thức: distance / speed_per_minute
    """
    return distance / TRUCK.speed_per_minute


def drone_travel_time(distance: float) -> float:
    """
    Tính thời gian drone bay (phút)
    Công thức: distance / speed_per_minute
    """
    return distance / DRONE.speed_per_minute


def truck_travel_time_between(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    """Tính thời gian xe tải di chuyển giữa 2 điểm"""
    dist = get_truck_distance(p1, p2)  # Tính khoảng cách
    return truck_travel_time(dist)      # Chuyển sang thời gian


def drone_travel_time_between(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    """Tính thời gian drone bay giữa 2 điểm"""
    dist = get_drone_distance(p1, p2)  # Tính khoảng cách
    return drone_travel_time(dist)      # Chuyển sang thời gian


def drone_round_trip_time(meeting_point: Tuple[float, float], 
                          depot: Tuple[float, float] = None,
                          include_handling: bool = True) -> float:
    """
    Tính tổng thời gian drone bay một chuyến khứ hồi
    Lộ trình: depot -> meeting_point -> depot
    
    Tham số:
        meeting_point: Vị trí gặp xe tải
        depot: Vị trí kho (dùng mặc định nếu None)
        include_handling: Bao gồm thời gian bốc dỡ hàng
    
    Trả về:
        Tổng thời gian (phút)
    """
    if depot is None:
        depot = DEPOT.position
    
    # Thời gian bay đến điểm gặp
    time_to_meeting = drone_travel_time_between(depot, meeting_point)
    
    # Thời gian bay về depot
    time_return = drone_travel_time_between(meeting_point, depot)
    
    total = time_to_meeting + time_return
    
    if include_handling:
        total += DRONE.handling_time_depot    # Thời gian nhận hàng tại depot (δd)
        total += DRONE.handling_time_enroute  # Thời gian giao hàng cho truck (δm)
    
    return total


def is_within_drone_range(point: Tuple[float, float], 
                          depot: Tuple[float, float] = None) -> bool:
    """
    Kiểm tra điểm có nằm trong tầm bay của drone không
    Drone phải bay đi và về trong giới hạn thời gian (L_d)
    """
    if depot is None:
        depot = DEPOT.position
    
    # Tính thời gian khứ hồi
    round_trip = drone_round_trip_time(point, depot, include_handling=True)
    # So sánh với giới hạn endurance
    return round_trip <= DRONE.flight_endurance


def get_drone_max_range() -> float:
    """
    Tính khoảng cách tối đa drone có thể bay từ depot (một chiều)
    Drone cần quay về nên phải chia đôi thời gian khả dụng
    """
    # Thời gian bay khả dụng (trừ handling)
    available_time = DRONE.flight_endurance - DRONE.handling_time_depot - DRONE.handling_time_enroute
    
    # Chia đôi cho đi và về
    one_way_time = available_time / 2
    
    # Chuyển sang khoảng cách
    max_distance = one_way_time * DRONE.speed_per_minute
    
    return max_distance


# ============================================
# CÁC HÀM TÍNH TOÁN CHO ROUTE
# ============================================

def calculate_route_distance(trip) -> float:
    """
    Tính tổng quãng đường của một chuyến xe tải
    Lộ trình: depot -> các khách hàng -> depot
    """
    from src.models import TruckTrip
    
    if not isinstance(trip, TruckTrip) or not trip.stops:
        return 0.0
    
    depot = DEPOT.position
    total = 0.0
    
    # Từ depot đến khách hàng đầu tiên
    first_pos = trip.stops[0].customer.position
    total += get_truck_distance(depot, first_pos)
    
    # Giữa các khách hàng
    for i in range(len(trip.stops) - 1):
        pos1 = trip.stops[i].customer.position
        pos2 = trip.stops[i + 1].customer.position
        total += get_truck_distance(pos1, pos2)
    
    # Từ khách hàng cuối về depot
    last_pos = trip.stops[-1].customer.position
    total += get_truck_distance(last_pos, depot)
    
    return total


def calculate_insertion_cost(trip, new_customer, position: int) -> float:
    """
    Tính chi phí (quãng đường thêm) khi chèn khách hàng vào một vị trí
    
    Tham số:
        trip: Chuyến xe cần chèn
        new_customer: Khách hàng mới
        position: Vị trí chèn (0 = đầu, len(stops) = cuối)
    
    Trả về:
        Quãng đường tăng thêm
    """
    from src.models import TruckTrip
    
    if not isinstance(trip, TruckTrip):
        return float('inf')
    
    depot = DEPOT.position
    new_pos = new_customer.position
    
    if not trip.stops:
        # Route rỗng: depot -> new -> depot
        return 2 * get_truck_distance(depot, new_pos)
    
    if position == 0:
        # Chèn vào đầu
        first_pos = trip.stops[0].customer.position
        old_dist = get_truck_distance(depot, first_pos)  # Khoảng cách cũ
        new_dist = get_truck_distance(depot, new_pos) + get_truck_distance(new_pos, first_pos)  # Khoảng cách mới
        return new_dist - old_dist  # Chi phí tăng thêm
    
    if position >= len(trip.stops):
        # Chèn vào cuối
        last_pos = trip.stops[-1].customer.position
        old_dist = get_truck_distance(last_pos, depot)
        new_dist = get_truck_distance(last_pos, new_pos) + get_truck_distance(new_pos, depot)
        return new_dist - old_dist
    
    # Chèn vào giữa
    prev_pos = trip.stops[position - 1].customer.position
    next_pos = trip.stops[position].customer.position
    old_dist = get_truck_distance(prev_pos, next_pos)
    new_dist = get_truck_distance(prev_pos, new_pos) + get_truck_distance(new_pos, next_pos)
    return new_dist - old_dist


def calculate_c2_insertion_cost(trip, pickup, delivery, 
                                 pickup_pos: int, delivery_pos: int) -> float:
    """
    Tính chi phí chèn một cặp C2 (pickup rồi delivery)
    
    Tham số:
        trip: Chuyến xe cần chèn
        pickup: Khách hàng pickup
        delivery: Khách hàng delivery
        pickup_pos: Vị trí chèn pickup
        delivery_pos: Vị trí chèn delivery (phải > pickup_pos)
    
    Trả về:
        Quãng đường tăng thêm
    """
    from src.models import TruckTrip
    
    if not isinstance(trip, TruckTrip):
        return float('inf')
    
    if delivery_pos <= pickup_pos:
        return float('inf')  # Không hợp lệ: delivery phải sau pickup
    
    # Tính chi phí chèn pickup
    pickup_cost = calculate_insertion_cost(trip, pickup, pickup_pos)
    
    # Tính chi phí chèn delivery (đơn giản hóa)
    delivery_cost = calculate_insertion_cost(trip, delivery, delivery_pos)
    
    return pickup_cost + delivery_cost


# ============================================
# CÁC HÀM TÍNH TIMELINE
# ============================================

def calculate_trip_timeline(trip, departure_time: float = 0.0) -> List[dict]:
    """
    Tính chi tiết timeline cho một chuyến xe tải
    
    Tham số:
        trip: Chuyến xe cần tính
        departure_time: Thời điểm xe xuất phát từ depot
    
    Trả về:
        Danh sách thông tin thời gian cho mỗi điểm dừng
    """
    from src.models import TruckTrip
    
    if not isinstance(trip, TruckTrip) or not trip.stops:
        return []
    
    depot = DEPOT.position
    timeline = []
    current_time = departure_time  # Thời gian hiện tại
    
    for i, stop in enumerate(trip.stops):
        # Tính thời gian di chuyển từ vị trí trước đó
        if i == 0:
            prev_pos = depot  # Điểm đầu là depot
        else:
            prev_pos = trip.stops[i - 1].customer.position
        
        # Thời gian di chuyển
        travel_time = truck_travel_time_between(prev_pos, stop.customer.position)
        # Thời gian đến
        arrival_time = current_time + travel_time
        
        # Thời gian chờ (nếu cần)
        wait_time = 0.0
        
        # Thời gian phục vụ
        service_start = arrival_time + wait_time
        service_end = service_start + TRUCK.service_time  # Thêm thời gian phục vụ (δ)
        
        # Lưu thông tin
        timing_info = {
            'stop_index': i,                              # Chỉ số điểm dừng
            'customer_id': stop.customer.id,              # ID khách hàng
            'customer_type': stop.customer.type.value,    # Loại khách hàng
            'arrival_time': arrival_time,                 # Thời gian đến
            'wait_time': wait_time,                       # Thời gian chờ
            'service_start': service_start,               # Bắt đầu phục vụ
            'service_end': service_end,                   # Kết thúc phục vụ
            'position': stop.customer.position            # Vị trí
        }
        timeline.append(timing_info)
        
        # Cập nhật thời gian hiện tại
        current_time = service_end
    
    # Quay về depot
    last_pos = trip.stops[-1].customer.position
    return_travel = truck_travel_time_between(last_pos, depot)  # Thời gian về depot
    return_time = current_time + return_travel
    
    # Thêm thông tin về depot
    timeline.append({
        'stop_index': len(trip.stops),
        'customer_id': -1,  # -1 = Depot
        'customer_type': 'DEPOT',
        'arrival_time': return_time,
        'wait_time': 0,
        'service_start': return_time,
        'service_end': return_time,
        'position': depot
    })
    
    return timeline


def calculate_drone_trip_timing(item_ready_time: float,
                                 meeting_point: Tuple[float, float],
                                 truck_arrival_at_meeting: float) -> dict:
    """
    Tính timing cho một chuyến drone resupply
    
    Tham số:
        item_ready_time: Thời điểm hàng sẵn sàng tại depot (r_i)
        meeting_point: Vị trí gặp xe tải
        truck_arrival_at_meeting: Thời điểm xe tải đến điểm gặp
    
    Trả về:
        Dictionary chứa chi tiết timing
    """
    depot = DEPOT.position
    
    # Thời điểm sớm nhất drone có thể xuất phát (sau khi hàng sẵn sàng + handling)
    drone_earliest_departure = item_ready_time + DRONE.handling_time_depot
    
    # Thời gian bay đến điểm gặp
    flight_time_to_meeting = drone_travel_time_between(depot, meeting_point)
    
    # Thời điểm sớm nhất drone đến điểm gặp
    drone_earliest_arrival = drone_earliest_departure + flight_time_to_meeting
    
    # Xác định timing thực tế dựa trên ai đến trước
    if drone_earliest_arrival <= truck_arrival_at_meeting:
        # Drone đến trước, chờ xe tải
        drone_departure = drone_earliest_departure
        drone_arrival = drone_earliest_arrival
        drone_wait = truck_arrival_at_meeting - drone_arrival  # Thời gian drone chờ
        truck_wait = 0.0
        sync_time = truck_arrival_at_meeting  # Thời điểm gặp nhau
    else:
        # Xe tải đến trước, chờ drone
        drone_departure = drone_earliest_departure
        drone_arrival = drone_earliest_arrival
        drone_wait = 0.0
        truck_wait = drone_arrival - truck_arrival_at_meeting  # Thời gian truck chờ
        sync_time = drone_arrival  # Thời điểm gặp nhau
    
    # Thời gian giao hàng (handover)
    handover_end = sync_time + DRONE.handling_time_enroute
    
    # Bay về depot
    flight_time_return = drone_travel_time_between(meeting_point, depot)
    drone_return = handover_end + flight_time_return
    
    # Tổng thời gian bay (từ xuất phát đến về - bao gồm thời gian chờ)
    total_drone_time = drone_return - drone_departure
    
    # Kiểm tra khả thi (không vượt quá endurance)
    is_feasible = total_drone_time <= DRONE.flight_endurance
    
    return {
        'item_ready_time': item_ready_time,           # Thời điểm hàng sẵn sàng
        'drone_departure': drone_departure,           # Thời điểm drone xuất phát
        'drone_arrival': drone_arrival,               # Thời điểm drone đến điểm gặp
        'truck_arrival': truck_arrival_at_meeting,    # Thời điểm truck đến điểm gặp
        'drone_wait': drone_wait,                     # Thời gian drone chờ truck
        'truck_wait': truck_wait,                     # Thời gian truck chờ drone
        'sync_time': sync_time,                       # Thời điểm gặp nhau
        'handover_end': handover_end,                 # Thời điểm kết thúc giao hàng
        'drone_return': drone_return,                 # Thời điểm drone về depot
        'total_drone_time': total_drone_time,         # Tổng thời gian bay
        'flight_time_to_meeting': flight_time_to_meeting,  # Thời gian bay đi
        'flight_time_return': flight_time_return,     # Thời gian bay về
        'is_feasible': is_feasible                    # Có khả thi không
    }


# ============================================
# CÁC HÀM HỖ TRỢ
# ============================================

def get_nearest_customer(position: Tuple[float, float], 
                         customers: List, 
                         exclude_ids: set = None) -> Optional[tuple]:
    """
    Tìm khách hàng gần nhất với một vị trí
    
    Tham số:
        position: Vị trí hiện tại
        customers: Danh sách khách hàng
        exclude_ids: Tập ID cần loại trừ
    
    Trả về:
        Tuple (customer, distance) hoặc None
    """
    if exclude_ids is None:
        exclude_ids = set()
    
    nearest = None
    min_dist = float('inf')
    
    for customer in customers:
        if customer.id in exclude_ids:
            continue
        
        dist = get_truck_distance(position, customer.position)
        if dist < min_dist:
            min_dist = dist
            nearest = customer
    
    if nearest is None:
        return None
    return (nearest, min_dist)


def sort_customers_by_distance(origin: Tuple[float, float], 
                               customers: List,
                               use_truck_metric: bool = True) -> List:
    """
    Sắp xếp khách hàng theo khoảng cách từ gốc
    
    Tham số:
        origin: Vị trí gốc
        customers: Danh sách khách hàng
        use_truck_metric: Dùng metric xe tải (mặc định) hay drone
    
    Trả về:
        Danh sách đã sắp xếp (gần nhất trước)
    """
    if use_truck_metric:
        dist_func = get_truck_distance
    else:
        dist_func = get_drone_distance
    
    return sorted(customers, key=lambda c: dist_func(origin, c.position))


def calculate_total_ready_wait(customers: List) -> float:
    """
    Tính tổng thời gian chờ nếu lấy hàng tuần tự từ depot
    """
    return sum(c.ready_time for c in customers if hasattr(c, 'ready_time'))


if __name__ == "__main__":
    # Test các hàm tiện ích
    print("Testing utility functions...")
    
    p1 = (0, 0)
    p2 = (3, 4)
    
    print(f"Euclidean distance {p1} to {p2}: {euclidean_distance(p1, p2)}")
    print(f"Manhattan distance {p1} to {p2}: {manhattan_distance(p1, p2)}")
    
    print(f"\nTruck travel time for 10km: {truck_travel_time(10):.2f} min")
    print(f"Drone travel time for 10km: {drone_travel_time(10):.2f} min")
    
    print(f"\nDrone max range: {get_drone_max_range():.2f} km")
    
    depot = DEPOT.position
    test_point = (15, 15)
    print(f"\nDrone round trip {depot} -> {test_point}: {drone_round_trip_time(test_point):.2f} min")
    print(f"Within drone range: {is_within_drone_range(test_point)}")
