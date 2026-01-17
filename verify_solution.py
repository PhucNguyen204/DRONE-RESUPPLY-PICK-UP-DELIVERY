"""
Script kiểm tra tính chính xác của lời giải
Kiểm tra:
1. Tất cả customers được phục vụ
2. Makespan được tính đúng
3. Timeline nhất quán
4. Không có thời gian chờ dư thừa
"""

import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

from src.instance_loader import load_instance
from src.initial_solution import build_initial_solution
from src.tabu_search import run_tabu_search
from src.validator import validate_solution, get_validation_summary
from src.config import TRUCK, DRONE, DEPOT
from src.utils import (
    calculate_trip_timeline, get_truck_distance, 
    truck_travel_time_between, drone_travel_time_between
)


def verify_solution(solution, instance):
    """Kiểm tra chi tiết lời giải"""
    print("\n" + "="*70)
    print("KIỂM TRA TÍNH CHÍNH XÁC CỦA LỜI GIẢI")
    print("="*70)
    
    errors = []
    warnings = []
    
    # ====================================================================
    # 1. KIỂM TRA TẤT CẢ CUSTOMERS ĐƯỢC PHỤC VỤ
    # ====================================================================
    print("\n[1] KIỂM TRA PHỤC VỤ KHÁCH HÀNG")
    print("-" * 50)
    
    all_customer_ids = {c.id for c in instance.customers}
    served_ids = set()
    
    for route in solution.truck_routes:
        for trip in route.trips:
            for stop in trip.stops:
                if stop.customer.id in served_ids:
                    errors.append(f"Customer {stop.customer.id} được phục vụ NHIỀU LẦN!")
                served_ids.add(stop.customer.id)
    
    unserved = all_customer_ids - served_ids
    if unserved:
        errors.append(f"Customers CHƯA được phục vụ: {unserved}")
    
    print(f"  Tổng customers: {len(all_customer_ids)}")
    print(f"  Đã phục vụ: {len(served_ids)}")
    print(f"  Chưa phục vụ: {len(unserved)}")
    print(f"  Kết quả: {'✓ OK' if not unserved else '✗ LỖI'}")
    
    # ====================================================================
    # 2. KIỂM TRA MAKESPAN
    # ====================================================================
    print("\n[2] KIỂM TRA MAKESPAN")
    print("-" * 50)
    
    truck_completion_times = []
    for route in solution.truck_routes:
        if route.trips:
            comp_time = route.trips[-1].return_time
            truck_completion_times.append((route.truck_id, comp_time))
            print(f"  Truck {route.truck_id}: Completion time = {comp_time:.2f} min")
    
    drone_completion_times = []
    for schedule in solution.drone_schedules:
        if schedule.trips:
            max_return = max(trip.return_to_depot for trip in schedule.trips)
            drone_completion_times.append((schedule.drone_id, max_return))
            print(f"  Drone {schedule.drone_id}: Max return time = {max_return:.2f} min")
    
    # Tính makespan thủ công
    all_times = [t[1] for t in truck_completion_times] + [d[1] for d in drone_completion_times]
    calculated_makespan = max(all_times) if all_times else 0.0
    reported_makespan = solution.makespan
    
    print(f"\n  Makespan tính thủ công: {calculated_makespan:.2f} min")
    print(f"  Makespan báo cáo: {reported_makespan:.2f} min")
    print(f"  Chênh lệch: {abs(calculated_makespan - reported_makespan):.4f} min")
    
    if abs(calculated_makespan - reported_makespan) > 0.1:
        errors.append(f"Makespan không khớp: {calculated_makespan:.2f} vs {reported_makespan:.2f}")
        print(f"  Kết quả: ✗ LỖI")
    else:
        print(f"  Kết quả: ✓ OK")
    
    # ====================================================================
    # 3. KIỂM TRA CÂN BẰNG TẢI
    # ====================================================================
    print("\n[3] KIỂM TRA CÂN BẰNG TẢI GIỮA CÁC TRUCK")
    print("-" * 50)
    
    if len(truck_completion_times) >= 2:
        times = sorted([t[1] for t in truck_completion_times])
        max_time = times[-1]
        min_time = times[0]
        imbalance = max_time - min_time
        imbalance_pct = (imbalance / max_time) * 100 if max_time > 0 else 0
        
        print(f"  Truck nhanh nhất: {min_time:.2f} min")
        print(f"  Truck chậm nhất: {max_time:.2f} min")
        print(f"  Chênh lệch: {imbalance:.2f} min ({imbalance_pct:.1f}%)")
        
        if imbalance_pct > 50:
            warnings.append(f"Mất cân bằng tải nghiêm trọng: {imbalance_pct:.1f}%")
            print(f"  Kết quả: ⚠ CẢNH BÁO - Mất cân bằng tải!")
        else:
            print(f"  Kết quả: ✓ OK")
    
    # ====================================================================
    # 4. KIỂM TRA TIMELINE CONSISTENCY
    # ====================================================================
    print("\n[4] KIỂM TRA TIMELINE CONSISTENCY")
    print("-" * 50)
    
    timeline_errors = 0
    for route in solution.truck_routes:
        for trip in route.trips:
            if not trip.stops:
                continue
            
            # Kiểm tra thời gian arrival tăng dần
            prev_departure = trip.departure_time
            depot = DEPOT.position
            prev_pos = depot
            
            for i, stop in enumerate(trip.stops):
                # Tính thời gian di chuyển từ vị trí trước
                travel_time = truck_travel_time_between(prev_pos, stop.customer.position)
                expected_arrival = prev_departure + travel_time
                
                actual_arrival = stop.arrival_time
                
                if actual_arrival < expected_arrival - 0.1:
                    timeline_errors += 1
                    errors.append(
                        f"Truck {route.truck_id} stop {i}: Arrival {actual_arrival:.2f} "
                        f"< Expected {expected_arrival:.2f}"
                    )
                
                # Cập nhật cho stop tiếp theo
                prev_pos = stop.customer.position
                prev_departure = actual_arrival + TRUCK.service_time
    
    print(f"  Timeline errors: {timeline_errors}")
    print(f"  Kết quả: {'✓ OK' if timeline_errors == 0 else '✗ LỖI'}")
    
    # ====================================================================
    # 5. KIỂM TRA DRONE RESUPPLY CONSISTENCY
    # ====================================================================
    print("\n[5] KIỂM TRA DRONE RESUPPLY")
    print("-" * 50)
    
    drone_resupply_items = set()
    for schedule in solution.drone_schedules:
        for trip in schedule.trips:
            for item_id in trip.items:
                if item_id in drone_resupply_items:
                    errors.append(f"Item {item_id} được resupply NHIỀU LẦN bởi drone!")
                drone_resupply_items.add(item_id)
    
    # Kiểm tra items được đánh dấu drone có thực sự được resupply không
    items_marked_drone = set()
    for route in solution.truck_routes:
        for trip in route.trips:
            for stop in trip.stops:
                if hasattr(stop, 'item_source') and stop.item_source:
                    from src.models import ItemSource
                    if stop.item_source == ItemSource.DRONE_RESUPPLY:
                        items_marked_drone.add(stop.customer.id)
    
    missing_resupply = items_marked_drone - drone_resupply_items
    if missing_resupply:
        errors.append(f"Items đánh dấu drone nhưng không có chuyến bay: {missing_resupply}")
    
    print(f"  Items được drone resupply: {len(drone_resupply_items)}")
    print(f"  Items đánh dấu cần drone: {len(items_marked_drone)}")
    print(f"  Thiếu chuyến bay: {len(missing_resupply)}")
    print(f"  Kết quả: {'✓ OK' if not missing_resupply else '✗ LỖI'}")
    
    # ====================================================================
    # 6. KIỂM TRA THỜI GIAN CHỜ DƯ THỪA
    # ====================================================================
    print("\n[6] KIỂM TRA THỜI GIAN CHỜ")
    print("-" * 50)
    
    total_truck_wait = 0.0
    total_drone_wait = 0.0
    
    for schedule in solution.drone_schedules:
        for trip in schedule.trips:
            total_truck_wait += trip.truck_wait_time
            total_drone_wait += trip.drone_wait_time
    
    print(f"  Tổng thời gian truck chờ drone: {total_truck_wait:.2f} min")
    print(f"  Tổng thời gian drone chờ truck: {total_drone_wait:.2f} min")
    
    if total_truck_wait > 0:
        warnings.append(f"Truck phải chờ drone tổng cộng {total_truck_wait:.2f} min - có thể tối ưu thêm")
    
    # ====================================================================
    # 7. TÓM TẮT
    # ====================================================================
    print("\n" + "="*70)
    print("TÓM TẮT KẾT QUẢ KIỂM TRA")
    print("="*70)
    
    if errors:
        print(f"\n❌ CÓ {len(errors)} LỖI:")
        for err in errors:
            print(f"   - {err}")
    else:
        print("\n✅ KHÔNG CÓ LỖI")
    
    if warnings:
        print(f"\n⚠️ CÓ {len(warnings)} CẢNH BÁO:")
        for warn in warnings:
            print(f"   - {warn}")
    
    print(f"\nKẾT LUẬN: {'LỜI GIẢI CHÍNH XÁC' if not errors else 'CẦN SỬA LỖI'}")
    
    return len(errors) == 0, errors, warnings


def analyze_makespan_breakdown(solution, instance):
    """Phân tích chi tiết makespan"""
    print("\n" + "="*70)
    print("PHÂN TÍCH CHI TIẾT MAKESPAN")
    print("="*70)
    
    for route in solution.truck_routes:
        print(f"\n--- TRUCK {route.truck_id} ---")
        
        for trip in route.trips:
            print(f"\n  Trip {trip.trip_id}:")
            print(f"    Departure: {trip.departure_time:.2f} min")
            print(f"    Initial load: {trip.initial_load}")
            print(f"    Stops: {len(trip.stops)}")
            
            if trip.stops:
                # Tính các thành phần thời gian
                total_travel_time = 0.0
                total_service_time = len(trip.stops) * TRUCK.service_time
                total_wait_time = 0.0
                
                depot = DEPOT.position
                prev_pos = depot
                
                for stop in trip.stops:
                    travel = truck_travel_time_between(prev_pos, stop.customer.position)
                    total_travel_time += travel
                    prev_pos = stop.customer.position
                
                # Quay về depot
                return_travel = truck_travel_time_between(prev_pos, depot)
                total_travel_time += return_travel
                
                trip_duration = trip.return_time - trip.departure_time
                
                print(f"\n    Breakdown:")
                print(f"      Travel time: {total_travel_time:.2f} min")
                print(f"      Service time: {total_service_time:.2f} min ({len(trip.stops)} x {TRUCK.service_time} min)")
                print(f"      Total calculated: {total_travel_time + total_service_time:.2f} min")
                print(f"      Actual duration: {trip_duration:.2f} min")
                print(f"      Difference: {trip_duration - (total_travel_time + total_service_time):.2f} min")
                
                if trip_duration > total_travel_time + total_service_time + 1:
                    print(f"      ⚠️ Có thể có thời gian chờ ẩn!")
            
            print(f"    Return time: {trip.return_time:.2f} min")
        
        print(f"\n  COMPLETION TIME: {route.completion_time:.2f} min")


def suggest_improvements(solution, instance):
    """Đề xuất cải thiện"""
    print("\n" + "="*70)
    print("ĐỀ XUẤT CẢI THIỆN")
    print("="*70)
    
    # Tìm truck chậm nhất
    truck_times = [(r.truck_id, r.completion_time) for r in solution.truck_routes]
    truck_times.sort(key=lambda x: x[1], reverse=True)
    
    slowest_truck_id, slowest_time = truck_times[0]
    fastest_truck_id, fastest_time = truck_times[-1]
    
    print(f"\n  Truck chậm nhất: Truck {slowest_truck_id} ({slowest_time:.2f} min)")
    print(f"  Truck nhanh nhất: Truck {fastest_truck_id} ({fastest_time:.2f} min)")
    
    if len(truck_times) >= 2 and (slowest_time - fastest_time) > 100:
        print(f"\n  💡 ĐỀ XUẤT 1: Cân bằng lại khách hàng giữa các truck")
        print(f"     Di chuyển một số customers từ Truck {slowest_truck_id} sang Truck {fastest_truck_id}")
    
    # Kiểm tra drone utilization
    total_drone_trips = sum(len(s.trips) for s in solution.drone_schedules)
    print(f"\n  Tổng chuyến drone: {total_drone_trips}")
    
    if total_drone_trips > 40:
        print(f"\n  💡 ĐỀ XUẤT 2: Gom nhóm các chuyến drone")
        print(f"     Nhiều chuyến drone có thể gộp lại để giảm overhead")


if __name__ == "__main__":
    import sys
    
    # Chọn instance để test
    if len(sys.argv) > 1:
        instance_file = sys.argv[1]
    else:
        instance_file = "Instance/U_100_0.5_Num_3_pd.txt"
    
    print(f"Loading instance: {instance_file}")
    
    try:
        instance = load_instance(instance_file)
    except FileNotFoundError:
        print(f"Không tìm thấy file: {instance_file}")
        print("Đang thử với instance nhỏ hơn...")
        instance_file = "Instance/U_30_1.0_Num_1_pd.txt"
        instance = load_instance(instance_file)
    
    print(f"\nBuilding initial solution...")
    solution = build_initial_solution(instance)
    
    print(f"\nRunning Tabu Search (50 iterations)...")
    optimized = run_tabu_search(solution, instance, max_iterations=50)
    
    # Kiểm tra lời giải
    is_valid, errors, warnings = verify_solution(optimized, instance)
    
    # Phân tích makespan
    analyze_makespan_breakdown(optimized, instance)
    
    # Đề xuất cải thiện
    suggest_improvements(optimized, instance)
    
    # Validation cuối cùng
    print("\n" + "="*70)
    print("VALIDATION CUỐI CÙNG")
    print("="*70)
    result = validate_solution(optimized, instance)
    print(get_validation_summary(result))
