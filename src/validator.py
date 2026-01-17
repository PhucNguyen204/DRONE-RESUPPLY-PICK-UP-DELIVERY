"""
Validator cho bài toán Drone-Truck Resupply
Kiểm tra tất cả ràng buộc và tính các chỉ số vi phạm
"""

from typing import List, Set, Dict, Tuple, Optional
from src.models import (
    Solution, Instance, TruckRoute, TruckTrip, DroneTrip,
    Customer, CustomerType, C2Request, EvaluationResult, ItemSource
)
from src.config import TRUCK, DRONE, DEPOT, PROBLEM
from src.utils import (
    get_truck_distance, get_drone_distance,
    truck_travel_time_between, drone_travel_time_between,
    is_within_drone_range, calculate_trip_timeline
)


class SolutionValidator:
    """Kiểm tra tính khả thi của lời giải và tính các chỉ số"""
    
    def __init__(self, instance: Instance):
        self.instance = instance        # Instance bài toán
        self.errors: List[str] = []     # Danh sách lỗi
        self.warnings: List[str] = []   # Danh sách cảnh báo
    
    def validate(self, solution: Solution) -> EvaluationResult:
        """
        Kiểm tra lời giải và trả về kết quả đánh giá
        """
        self.errors = []
        self.warnings = []
        
        result = EvaluationResult()
        
        # 1. Kiểm tra tất cả khách hàng được phục vụ
        self._check_all_customers_served(solution, result)
        
        # 2. Kiểm tra ràng buộc C2 (pickup trước delivery)
        self._check_c2_precedence(solution, result)
        
        # 3. Kiểm tra ràng buộc capacity xe tải
        self._check_truck_capacity(solution, result)
        
        # 4. Kiểm tra ràng buộc drone
        self._check_drone_constraints(solution, result)
        
        # 5. Kiểm tra tính nhất quán về thời gian
        self._check_timing_consistency(solution, result)
        
        # 6. Tính các chỉ số
        self._calculate_metrics(solution, result)
        
        # Xác định tính khả thi tổng thể
        result.is_feasible = (
            len(self.errors) == 0 and                    # Không có lỗi
            result.drone_endurance_violation == 0 and    # Không vi phạm endurance
            result.truck_capacity_violation == 0 and     # Không vi phạm capacity
            result.c2_precedence_violations == 0         # Không vi phạm thứ tự C2
        )
        
        result.errors = self.errors.copy()
        
        return result
    
    def _check_all_customers_served(self, solution: Solution, result: EvaluationResult):
        """Kiểm tra tất cả khách hàng được phục vụ đúng 1 lần"""
        # Lấy tất cả ID khách hàng từ instance
        all_customer_ids = {c.id for c in self.instance.customers}
        
        # Lấy ID khách hàng đã được phục vụ từ lời giải
        served_ids: Set[int] = set()
        
        for route in solution.truck_routes:
            for trip in route.trips:
                for stop in trip.stops:
                    cid = stop.customer.id
                    if cid in served_ids:
                        # Khách hàng bị phục vụ nhiều lần
                        self.errors.append(f"Customer {cid} served multiple times")
                    served_ids.add(cid)
        
        # Kiểm tra khách hàng chưa được phục vụ
        unserved = all_customer_ids - served_ids
        if unserved:
            self.errors.append(f"Unserved customers: {unserved}")
        
        # Kiểm tra khách hàng không có trong instance
        extra = served_ids - all_customer_ids
        if extra:
            self.errors.append(f"Unknown customers in solution: {extra}")
    
    def _check_c2_precedence(self, solution: Solution, result: EvaluationResult):
        """
        Kiểm tra ràng buộc C2:
        1. Pickup và delivery phải trên cùng một xe tải
        2. Pickup phải đến trước delivery
        """
        violations = 0
        
        for c2_req in self.instance.c2_requests:
            pickup_id = c2_req.pickup.id      # ID điểm pickup
            delivery_id = c2_req.delivery.id  # ID điểm delivery
            
            # Tìm xe tải chứa pickup và delivery
            pickup_route = None
            pickup_trip_idx = None
            pickup_pos = None
            
            delivery_route = None
            delivery_trip_idx = None
            delivery_pos = None
            
            # Duyệt qua tất cả routes để tìm
            for route in solution.truck_routes:
                for trip_idx, trip in enumerate(route.trips):
                    for pos, stop in enumerate(trip.stops):
                        if stop.customer.id == pickup_id:
                            pickup_route = route
                            pickup_trip_idx = trip_idx
                            pickup_pos = pos
                        elif stop.customer.id == delivery_id:
                            delivery_route = route
                            delivery_trip_idx = trip_idx
                            delivery_pos = pos
            
            # Kiểm tra các ràng buộc
            if pickup_route is None:
                self.errors.append(f"C2 pair {c2_req.pair_id}: Pickup {pickup_id} not found")
                violations += 1
                continue
            
            if delivery_route is None:
                self.errors.append(f"C2 pair {c2_req.pair_id}: Delivery {delivery_id} not found")
                violations += 1
                continue
            
            # Kiểm tra cùng xe tải
            if pickup_route.truck_id != delivery_route.truck_id:
                self.errors.append(
                    f"C2 pair {c2_req.pair_id}: Pickup and delivery on different trucks "
                    f"(truck {pickup_route.truck_id} vs {delivery_route.truck_id})"
                )
                violations += 1
                continue
            
            # Kiểm tra thứ tự (pickup phải trước delivery)
            if pickup_trip_idx > delivery_trip_idx:
                # Pickup ở trip sau delivery
                self.errors.append(
                    f"C2 pair {c2_req.pair_id}: Pickup in later trip than delivery"
                )
                violations += 1
            elif pickup_trip_idx == delivery_trip_idx:
                # Cùng trip, kiểm tra vị trí
                if pickup_pos >= delivery_pos:
                    self.errors.append(
                        f"C2 pair {c2_req.pair_id}: Pickup not before delivery "
                        f"(pos {pickup_pos} vs {delivery_pos})"
                    )
                    violations += 1
        
        result.c2_precedence_violations = violations
    
    def _check_truck_capacity(self, solution: Solution, result: EvaluationResult):
        """
        Kiểm tra ràng buộc capacity xe tải tại mỗi điểm
        
        Thay đổi tải trọng:
        - Tại depot (đầu trip): Chất C1 items từ depot
        - Pickup (P): +1 (nhận từ khách hàng cho C2)
        - Delivery (DL): -1 (giao cho khách hàng C2)
        - Delivery (D/C1): -1 nếu item đã được chất (từ depot hoặc drone)
        - Resupply point: +n (nhận từ drone)
        """
        total_violation = 0
        
        for route in solution.truck_routes:
            for trip in route.trips:
                # Tải trọng ban đầu (C1 items chất từ depot)
                current_load = trip.initial_load
                
                # Theo dõi items đã nhận từ drone
                drone_received_items: Set[int] = set()
                
                for stop in trip.stops:
                    customer = stop.customer
                    
                    # Xử lý resupply (nhận từ drone) - TRƯỚC khi kiểm tra delivery
                    if stop.is_resupply_point:
                        items_received = len(stop.resupply_items)
                        current_load += items_received  # Tải tăng
                        for item_id in stop.resupply_items:
                            drone_received_items.add(item_id)
                    
                    # Xử lý phục vụ khách hàng
                    if customer.type == CustomerType.PICKUP:
                        # C2 Pickup: nhận hàng từ khách -> tải tăng
                        current_load += int(customer.weight)
                        
                    elif customer.type == CustomerType.DELIVERY_LOC:
                        # C2 Delivery: giao hàng cho khách -> tải giảm
                        current_load -= int(customer.weight)
                        
                    elif customer.type == CustomerType.DELIVERY:
                        # C1 Delivery: giao hàng cho khách
                        # Item phải đã được chất từ depot hoặc nhận từ drone
                        if stop.item_source == ItemSource.DRONE_RESUPPLY:
                            # Item từ drone
                            if customer.id in drone_received_items:
                                current_load -= int(customer.weight)
                            else:
                                self.warnings.append(
                                    f"C1 item {customer.id} marked as drone resupply but not yet received"
                                )
                                current_load -= int(customer.weight)
                        else:
                            # Item từ depot
                            current_load -= int(customer.weight)
                    
                    # Kiểm tra capacity
                    if current_load > TRUCK.capacity:
                        violation = current_load - TRUCK.capacity
                        total_violation += violation
                        self.errors.append(
                            f"Truck {route.truck_id} capacity violation at customer {customer.id}: "
                            f"load={current_load}, capacity={TRUCK.capacity}"
                        )
                    
                    # Kiểm tra tải âm (không hợp lệ)
                    if current_load < 0:
                        self.errors.append(
                            f"Truck {route.truck_id} negative load at customer {customer.id}: "
                            f"load={current_load}. Item may not have been loaded properly."
                        )
                        total_violation += abs(current_load)
                    
                    stop.load_after = current_load  # Lưu tải sau khi xử lý
        
        result.truck_capacity_violation = total_violation
    
    def _check_drone_constraints(self, solution: Solution, result: EvaluationResult):
        """
        Kiểm tra ràng buộc drone:
        1. Thời gian bay (endurance)
        2. Sức chứa (capacity)
        3. Điểm gặp trong tầm bay
        """
        total_endurance_violation = 0
        
        for schedule in solution.drone_schedules:
            for trip in schedule.trips:
                # Kiểm tra endurance
                if trip.total_flight_time > DRONE.flight_endurance:
                    violation = trip.total_flight_time - DRONE.flight_endurance
                    total_endurance_violation += violation
                    self.errors.append(
                        f"Drone {schedule.drone_id} trip {trip.trip_id}: "
                        f"flight time {trip.total_flight_time:.1f} min > "
                        f"endurance {DRONE.flight_endurance} min"
                    )
                
                # Kiểm tra capacity
                drone_capacity = DRONE.get_capacity(self.instance.num_customers)
                if len(trip.items) > drone_capacity:
                    self.errors.append(
                        f"Drone {schedule.drone_id} trip {trip.trip_id}: "
                        f"carrying {len(trip.items)} items > capacity {drone_capacity}"
                    )
                
                # Kiểm tra điểm gặp trong tầm bay
                if not is_within_drone_range(trip.meeting_position):
                    self.errors.append(
                        f"Drone {schedule.drone_id} trip {trip.trip_id}: "
                        f"meeting point {trip.meeting_position} out of range"
                    )
        
        result.drone_endurance_violation = total_endurance_violation
    
    def _check_timing_consistency(self, solution: Solution, result: EvaluationResult):
        """
        Kiểm tra tính nhất quán về thời gian:
        1. Xe tải không thể phục vụ C1 trước khi ready (trừ drone resupply)
        2. Drone không thể xuất phát trước khi hàng ready
        3. Timing resupply phải nhất quán
        """
        # Kiểm tra timing xe tải
        for route in solution.truck_routes:
            for trip in route.trips:
                timeline = calculate_trip_timeline(trip, trip.departure_time)
                
                for i, stop in enumerate(trip.stops):
                    customer = stop.customer
                    
                    if customer.is_c1:
                        # Kiểm tra timing C1
                        if stop.item_source == ItemSource.DEPOT:
                            # Item chất tại depot - xe phải xuất phát sau ready_time
                            if trip.departure_time < customer.ready_time:
                                self.warnings.append(
                                    f"Truck {route.truck_id} departs at {trip.departure_time:.1f} "
                                    f"but item {customer.id} ready at {customer.ready_time:.1f}"
                                )
        
        # Kiểm tra timing drone
        for schedule in solution.drone_schedules:
            for trip in schedule.trips:
                for item_id in trip.items:
                    customer = self.instance.get_customer_by_id(item_id)
                    if customer and trip.departure_time < customer.ready_time + DRONE.handling_time_depot:
                        self.errors.append(
                            f"Drone {schedule.drone_id} departs at {trip.departure_time:.1f} "
                            f"but item {item_id} ready at {customer.ready_time:.1f}"
                        )
    
    def _calculate_metrics(self, solution: Solution, result: EvaluationResult):
        """Tính các chỉ số của lời giải"""
        # Makespan (thời gian hoàn thành)
        result.makespan = solution.makespan
        
        # Tổng quãng đường
        result.total_distance = solution.total_distance
        
        # Số chuyến drone
        result.num_drone_trips = solution.num_drone_trips
        
        # Đếm C1 items theo nguồn
        c1_by_drone = 0
        c1_by_depot = 0
        
        for route in solution.truck_routes:
            for trip in route.trips:
                for stop in trip.stops:
                    if stop.customer.is_c1:
                        if stop.item_source == ItemSource.DRONE_RESUPPLY:
                            c1_by_drone += 1
                        else:
                            c1_by_depot += 1
        
        result.c1_by_drone_count = c1_by_drone
        result.c1_by_depot_count = c1_by_depot
        
        # Thời gian chờ
        total_truck_wait = 0.0
        total_drone_wait = 0.0
        
        for schedule in solution.drone_schedules:
            for trip in schedule.trips:
                total_drone_wait += trip.drone_wait_time
                total_truck_wait += trip.truck_wait_time
        
        result.total_truck_wait_time = total_truck_wait
        result.total_drone_wait_time = total_drone_wait


def validate_solution(solution: Solution, instance: Instance) -> EvaluationResult:
    """Hàm tiện ích để validate lời giải"""
    validator = SolutionValidator(instance)
    return validator.validate(solution)


def quick_check_feasibility(solution: Solution, instance: Instance) -> Tuple[bool, List[str]]:
    """Kiểm tra nhanh tính khả thi"""
    result = validate_solution(solution, instance)
    return result.is_feasible, result.errors


def get_validation_summary(result: EvaluationResult) -> str:
    """Trả về tóm tắt kết quả validation dễ đọc"""
    lines = [
        "=" * 50,
        "VALIDATION SUMMARY",
        "=" * 50,
        f"Feasible: {result.is_feasible}",
        "",
        "Metrics:",
        f"  Makespan: {result.makespan:.2f} min",
        f"  Total distance: {result.total_distance:.2f} km",
        f"  Drone trips: {result.num_drone_trips}",
        "",
        "C1 Assignment:",
        f"  By drone: {result.c1_by_drone_count}",
        f"  From depot: {result.c1_by_depot_count}",
        "",
        "Violations:",
        f"  Drone endurance: {result.drone_endurance_violation:.2f}",
        f"  Truck capacity: {result.truck_capacity_violation:.2f}",
        f"  C2 precedence: {result.c2_precedence_violations}",
        "",
        "Wait times:",
        f"  Truck wait: {result.total_truck_wait_time:.2f} min",
        f"  Drone wait: {result.total_drone_wait_time:.2f} min",
    ]
    
    if result.errors:
        lines.append("")
        lines.append("Errors:")
        for error in result.errors[:10]:
            lines.append(f"  - {error}")
        if len(result.errors) > 10:
            lines.append(f"  ... and {len(result.errors) - 10} more errors")
    
    lines.append("=" * 50)
    
    return "\n".join(lines)


if __name__ == "__main__":
    print("Validator module loaded successfully")
