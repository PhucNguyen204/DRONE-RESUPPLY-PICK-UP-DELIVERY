"""
Thuật toán Tabu Search cho bài toán Drone-Truck Resupply
Triển khai theo cấu trúc trong TabuSearch.pdf
"""

import random
import copy
import time
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass

from src.models import (
    Customer, CustomerType, Instance,
    Solution, TruckRoute, TruckTrip, RouteStop, ItemSource
)
from src.config import DEPOT, TRUCK, DRONE, PROBLEM
from src.utils import (
    get_truck_distance, euclidean_distance,
    truck_travel_time_between, calculate_trip_timeline
)
from src.validator import validate_solution


@dataclass
class TabuEntry:
    """Entry trong tabu list với loại move"""
    move_type: str      # Loại move: 'relocate', 'exchange', '2opt'
    customer_id: int    # ID khách hàng
    customer_id2: int   # ID khách hàng thứ 2 (cho exchange)
    iteration: int      # Vòng lặp tạo entry
    tenure: int         # Số vòng lặp giữ tabu


class TabuSearch:
    """
    Tabu Search theo cấu trúc TabuSearch.pdf:
    1. Tạo lời giải khởi tạo (greedy - thực hiện bên ngoài)
    2. Vòng lặp chính: khám phá neighborhoods, cập nhật tabu list
    3. Post-optimization: 2-opt, Or-opt
    """
    
    def __init__(self, instance: Instance, initial_solution: Solution,
                 max_iterations: int = 500, verbose: bool = True):
        self.instance = instance                              # Instance bài toán
        self.initial_solution = copy.deepcopy(initial_solution)  # Lời giải ban đầu
        self.max_iterations = max_iterations                  # Số vòng lặp tối đa
        self.verbose = verbose                                # In thông tin chi tiết
        self.depot = DEPOT.position                           # Vị trí depot
        
        # Quản lý tabu - danh sách riêng cho mỗi loại move (Section 5)
        self.tabu_relocate: List[TabuEntry] = []  # Tabu cho relocate
        self.tabu_exchange: List[TabuEntry] = []  # Tabu cho exchange
        self.tabu_2opt: List[TabuEntry] = []      # Tabu cho 2-opt
        
        # Tabu tenure: [|C|*k/a1, |C|*k/a2] (Section 5)
        n_customers = instance.num_customers
        k_trucks = PROBLEM.num_trucks
        self.tenure_min = max(5, n_customers * k_trucks // 6)   # Tenure tối thiểu
        self.tenure_max = max(10, n_customers * k_trucks // 3)  # Tenure tối đa
        
        # Neighborhood selection (Section 6)
        self.r = 1          # Tham số chọn neighborhood (ban đầu = 1)
        self.IT_r = 20      # Số vòng lặp trước khi tăng r
        self.delta_r = 0.5  # Bước tăng r
        
        # Tham số penalty (Section 2)
        self.alpha1 = 1.0  # Phạt vi phạm capacity
        self.alpha2 = 1.0  # Phạt vi phạm thời gian
        self.beta = 0.5    # Hệ số điều chỉnh
        
        # Lời giải tốt nhất
        self.best_solution = None
        self.best_fitness = float('inf')
        
        # Thống kê
        self.stats = {'improvements': 0, 'by_type': {}}
    
    def solve(self) -> Solution:
        """Vòng lặp chính Tabu Search (Algorithm 1)"""
        start_time = time.time()
        
        # Validate lời giải ban đầu
        init_result = validate_solution(self.initial_solution, self.instance)
        if not init_result.is_feasible:
            if self.verbose:
                print("  WARNING: Initial solution infeasible!")
            return self.initial_solution
        
        # Line 1-2: z_best ← z
        current = copy.deepcopy(self.initial_solution)     # Lời giải hiện tại
        self.best_solution = copy.deepcopy(self.initial_solution)  # Lời giải tốt nhất
        self.best_fitness = init_result.makespan
        
        if self.verbose:
            print(f"\n  Initial makespan: {self.best_fitness:.2f} min")
        
        no_improve = 0   # Số vòng lặp không cải thiện
        iteration = 0    # Vòng lặp hiện tại
        
        # Line 3-10: Vòng lặp chính
        while iteration < self.max_iterations:
            iteration += 1
            
            # Xóa các tabu entry hết hạn
            self._clean_tabu(iteration)
            
            # Line 4-5: Chọn neighborhood và tìm move tốt nhất không tabu
            z_prime, move_type, move_info = self._find_best_move(current, iteration)
            
            if z_prime is None:
                no_improve += 1
                # Line 6: Tăng r sau IT_r vòng lặp không cải thiện
                if no_improve >= self.IT_r:
                    self.r = min(self.r + self.delta_r, 3.0)
                continue
            
            result = validate_solution(z_prime, self.instance)
            fitness = self._calculate_fitness(z_prime, result)
            
            # Line 6-8: Cập nhật lời giải tốt nhất
            if result.is_feasible and result.makespan < self.best_fitness:
                self.best_fitness = result.makespan
                self.best_solution = copy.deepcopy(z_prime)
                self.stats['improvements'] += 1
                self.stats['by_type'][move_type] = self.stats['by_type'].get(move_type, 0) + 1
                no_improve = 0
                self.r = 1  # Reset r khi có cải thiện
                
                if self.verbose:
                    print(f"  Iter {iteration}: {self.best_fitness:.2f} min ({move_type})")
            else:
                no_improve += 1
                if no_improve >= self.IT_r:
                    self.r = min(self.r + self.delta_r, 3.0)
            
            # Cập nhật penalty (Section 2)
            self._update_penalty(result)
            
            # Line 9: z ← z'
            current = z_prime
            
            # Thêm vào tabu list
            self._add_tabu(move_type, move_info, iteration)
            
            # Dừng sớm nếu không cải thiện quá lâu
            if no_improve > self.max_iterations // 2:
                break
        
        # Line 11: Post-optimization
        if self.verbose:
            print(f"\n  Running Post-optimization...")
        
        self.best_solution = self._post_optimization(self.best_solution)
        
        final_result = validate_solution(self.best_solution, self.instance)
        if final_result.is_feasible:
            self.best_fitness = final_result.makespan
        
        elapsed = time.time() - start_time
        
        if self.verbose:
            improvement = (init_result.makespan - self.best_fitness) / init_result.makespan * 100
            print(f"\n  Completed in {elapsed:.2f}s")
            print(f"  Final: {self.best_fitness:.2f} min ({improvement:.1f}% improvement)")
        
        return self.best_solution
    
    def _calculate_fitness(self, sol: Solution, result) -> float:
        """
        Hàm fitness f(z) = c(z) + α1*d(z) + α2*w(z) (Section 2)
        c(z): makespan
        d(z): vi phạm capacity
        w(z): vi phạm thời gian
        """
        fitness = result.makespan
        
        # Penalty vi phạm capacity
        capacity_violation = 0
        for route in sol.truck_routes:
            for trip in route.trips:
                load = trip.initial_load
                for stop in trip.stops:
                    if stop.customer.is_c1:
                        load -= 1
                    elif stop.customer.type == CustomerType.PICKUP:
                        load += 1
                    elif stop.customer.type == CustomerType.DELIVERY_LOC:
                        load -= 1
                    if load > TRUCK.capacity:
                        capacity_violation += load - TRUCK.capacity
        
        # Penalty vi phạm thời gian (drone endurance)
        time_violation = 0
        for schedule in sol.drone_schedules:
            for trip in schedule.trips:
                flight_time = trip.return_to_depot - trip.departure_time
                if flight_time > DRONE.flight_endurance:
                    time_violation += flight_time - DRONE.flight_endurance
        
        return fitness + self.alpha1 * capacity_violation + self.alpha2 * time_violation
    
    def _update_penalty(self, result):
        """Cập nhật tham số penalty (Section 2)"""
        # Nếu khả thi, giảm penalty; ngược lại tăng
        factor = 1 + self.beta
        if result.is_feasible:
            self.alpha1 /= factor
            self.alpha2 /= factor
        else:
            self.alpha1 *= factor
            self.alpha2 *= factor
        
        # Giữ trong khoảng hợp lý
        self.alpha1 = max(0.1, min(100, self.alpha1))
        self.alpha2 = max(0.1, min(100, self.alpha2))
    
    def _find_best_move(self, current: Solution, iteration: int) -> Tuple[Optional[Solution], str, dict]:
        """Tìm move tốt nhất từ neighborhood được chọn (Line 4-5)"""
        
        # Chọn neighborhood dựa trên r (Section 6)
        # P(routing) = r / (2 + 3r)
        p_routing = self.r / (2 + 3 * self.r)
        
        # Các routing neighborhoods
        neighborhoods = [
            ('relocate', 0.25 * p_routing),       # Di chuyển khách hàng
            ('exchange', 0.25 * p_routing),       # Đổi chỗ 2 khách hàng
            ('2opt', 0.15 * p_routing),           # Đảo đoạn route
            ('cross_relocate', 0.20 * p_routing), # Di chuyển giữa routes
            ('or_opt', 0.15 * p_routing),         # Or-opt (di chuyển chuỗi 2-3 customers)
        ]
        
        # Chọn neighborhood ngẫu nhiên theo xác suất
        rand = random.random()
        cumulative = 0
        selected = 'relocate'
        for name, prob in neighborhoods:
            cumulative += prob
            if rand <= cumulative:
                selected = name
                break
        
        # Tạo và đánh giá các moves
        best_solution = None
        best_fitness = float('inf')
        best_info = {}
        
        # Tạo danh sách moves theo neighborhood được chọn
        if selected == 'relocate':
            moves = self._gen_relocate_moves(current)
        elif selected == 'exchange':
            moves = self._gen_exchange_moves(current)
        elif selected == '2opt':
            moves = self._gen_2opt_moves(current)
        elif selected == 'or_opt':
            moves = self._gen_or_opt_moves(current)
        else:  # cross_relocate
            moves = self._gen_cross_relocate_moves(current)
        
        for move in moves:
            # Kiểm tra tabu status
            if self._is_tabu(selected, move, iteration):
                # Aspiration: chấp nhận nếu cải thiện best (Section 5)
                new_sol = self._apply_move(current, selected, move)
                if new_sol:
                    result = validate_solution(new_sol, self.instance)
                    if result.is_feasible and result.makespan < self.best_fitness:
                        # Aspiration criterion thỏa mãn
                        fitness = self._calculate_fitness(new_sol, result)
                        if fitness < best_fitness:
                            best_fitness = fitness
                            best_solution = new_sol
                            best_info = move
                continue
            
            # Áp dụng move
            new_sol = self._apply_move(current, selected, move)
            if new_sol:
                result = validate_solution(new_sol, self.instance)
                fitness = self._calculate_fitness(new_sol, result)
                if fitness < best_fitness:
                    best_fitness = fitness
                    best_solution = new_sol
                    best_info = move
        
        return best_solution, selected, best_info
    
    # ==================== TẠO MOVES ====================
    
    def _gen_relocate_moves(self, sol: Solution) -> List[dict]:
        """Tạo các relocate moves (Section 4)"""
        moves = []
        for ri, route in enumerate(sol.truck_routes):
            for ti, trip in enumerate(route.trips):
                # Lấy các stops có thể di chuyển
                movable = [(i, s) for i, s in enumerate(trip.stops) if self._is_movable(s)]
                for from_pos, stop in movable:
                    for to_pos in range(len(trip.stops) + 1):
                        if to_pos != from_pos and to_pos != from_pos + 1:
                            moves.append({
                                'ri': ri, 'ti': ti, 
                                'from': from_pos, 'to': to_pos,
                                'cid': stop.customer.id
                            })
        random.shuffle(moves)
        return moves[:150]  # Tăng số moves để khám phá nhiều hơn
    
    def _gen_exchange_moves(self, sol: Solution) -> List[dict]:
        """Tạo các exchange moves (Section 4)"""
        moves = []
        for ri, route in enumerate(sol.truck_routes):
            for ti, trip in enumerate(route.trips):
                movable = [(i, s) for i, s in enumerate(trip.stops) if self._is_movable(s)]
                for i in range(len(movable)):
                    for j in range(i + 1, len(movable)):
                        moves.append({
                            'ri': ri, 'ti': ti,
                            'p1': movable[i][0], 'p2': movable[j][0],
                            'cid1': movable[i][1].customer.id,
                            'cid2': movable[j][1].customer.id
                        })
        random.shuffle(moves)
        return moves[:120]  # Tăng số moves
    
    def _gen_2opt_moves(self, sol: Solution) -> List[dict]:
        """Tạo các 2-opt moves (Section 4)"""
        moves = []
        for ri, route in enumerate(sol.truck_routes):
            for ti, trip in enumerate(route.trips):
                if len(trip.stops) < 4:
                    continue
                for i in range(len(trip.stops) - 2):
                    for j in range(i + 2, len(trip.stops)):  # Bỏ giới hạn i+8
                        if self._is_2opt_safe(trip, i, j):
                            moves.append({
                                'ri': ri, 'ti': ti, 
                                'i': i, 'j': j,
                                'cid1': trip.stops[i].customer.id,
                                'cid2': trip.stops[j].customer.id
                            })
        random.shuffle(moves)
        return moves[:80]  # Tăng số moves
    
    def _gen_cross_relocate_moves(self, sol: Solution) -> List[dict]:
        """Tạo các cross-route relocate moves"""
        moves = []
        for r1, route1 in enumerate(sol.truck_routes):
            for t1, trip1 in enumerate(route1.trips):
                movable = [(i, s) for i, s in enumerate(trip1.stops) if self._is_movable(s)]
                for from_pos, stop in movable:  # Bỏ giới hạn [:10]
                    for r2, route2 in enumerate(sol.truck_routes):
                        if r1 == r2:
                            continue
                        for t2, trip2 in enumerate(route2.trips):
                            for to_pos in range(len(trip2.stops) + 1):
                                moves.append({
                                    'r1': r1, 't1': t1, 'from': from_pos,
                                    'r2': r2, 't2': t2, 'to': to_pos,
                                    'cid': stop.customer.id
                                })
        random.shuffle(moves)
        return moves[:100]  # Tăng số moves
    
    def _gen_or_opt_moves(self, sol: Solution) -> List[dict]:
        """Tạo các Or-opt moves (di chuyển chuỗi 2-3 customers liên tiếp)"""
        moves = []
        for ri, route in enumerate(sol.truck_routes):
            for ti, trip in enumerate(route.trips):
                n = len(trip.stops)
                if n < 4:
                    continue
                # Thử di chuyển chuỗi 2 hoặc 3 customers
                for seg_len in [2, 3]:
                    for start in range(n - seg_len):
                        # Kiểm tra đoạn có thể di chuyển
                        can_move = all(self._is_movable(trip.stops[start + k]) 
                                      for k in range(seg_len))
                        if not can_move:
                            continue
                        
                        # Thử các vị trí đích
                        for to_pos in range(n - seg_len + 1):
                            if to_pos >= start and to_pos <= start + seg_len:
                                continue  # Vị trí trùng
                            moves.append({
                                'ri': ri, 'ti': ti,
                                'start': start, 'seg_len': seg_len, 'to': to_pos,
                                'cid': trip.stops[start].customer.id
                            })
        random.shuffle(moves)
        return moves[:80]
    
    # ==================== ÁP DỤNG MOVES ====================
    
    def _apply_move(self, sol: Solution, move_type: str, move: dict) -> Optional[Solution]:
        """Áp dụng move và trả về lời giải mới"""
        try:
            new_sol = copy.deepcopy(sol)
            
            if move_type == 'relocate':
                # Di chuyển khách hàng trong cùng trip
                trip = new_sol.truck_routes[move['ri']].trips[move['ti']]
                from_pos, to_pos = move['from'], move['to']
                stop = trip.stops.pop(from_pos)
                if to_pos > from_pos:
                    to_pos -= 1
                trip.stops.insert(to_pos, stop)
            
            elif move_type == 'exchange':
                # Đổi chỗ 2 khách hàng
                trip = new_sol.truck_routes[move['ri']].trips[move['ti']]
                p1, p2 = move['p1'], move['p2']
                trip.stops[p1], trip.stops[p2] = trip.stops[p2], trip.stops[p1]
            
            elif move_type == '2opt':
                # Đảo đoạn route
                trip = new_sol.truck_routes[move['ri']].trips[move['ti']]
                i, j = move['i'], move['j']
                trip.stops[i+1:j+1] = trip.stops[i+1:j+1][::-1]
            
            elif move_type == 'cross_relocate':
                # Di chuyển giữa 2 routes
                trip1 = new_sol.truck_routes[move['r1']].trips[move['t1']]
                trip2 = new_sol.truck_routes[move['r2']].trips[move['t2']]
                stop = trip1.stops.pop(move['from'])
                
                # Cập nhật tải trọng
                if stop.customer.is_c1 and stop.item_source == ItemSource.DEPOT:
                    trip1.initial_load -= 1
                    trip2.initial_load += 1
                
                trip2.stops.insert(move['to'], stop)
            
            elif move_type == 'or_opt':
                # Di chuyển chuỗi customers liên tiếp
                trip = new_sol.truck_routes[move['ri']].trips[move['ti']]
                start, seg_len, to_pos = move['start'], move['seg_len'], move['to']
                
                # Lấy đoạn cần di chuyển
                segment = [trip.stops.pop(start) for _ in range(seg_len)]
                
                # Điều chỉnh vị trí đích nếu cần
                adj_to = to_pos if to_pos < start else to_pos - seg_len
                
                # Chèn đoạn vào vị trí mới
                for i, stop in enumerate(segment):
                    trip.stops.insert(adj_to + i, stop)
            
            # Tính lại timing
            self._recalc_timing(new_sol)
            return new_sol
        except:
            return None
    
    # ==================== QUẢN LÝ TABU ====================
    
    def _is_tabu(self, move_type: str, move: dict, iteration: int) -> bool:
        """Kiểm tra move có bị tabu không (Section 5)"""
        if move_type == 'relocate' or move_type == 'cross_relocate':
            cid = move['cid']
            for entry in self.tabu_relocate:
                if entry.customer_id == cid and iteration < entry.iteration + entry.tenure:
                    return True
        elif move_type == 'exchange':
            cid1, cid2 = move['cid1'], move['cid2']
            for entry in self.tabu_exchange:
                if ((entry.customer_id == cid1 and entry.customer_id2 == cid2) or
                    (entry.customer_id == cid2 and entry.customer_id2 == cid1)):
                    if iteration < entry.iteration + entry.tenure:
                        return True
        elif move_type == '2opt':
            cid1, cid2 = move['cid1'], move['cid2']
            for entry in self.tabu_2opt:
                if entry.customer_id == cid1 and entry.customer_id2 == cid2:
                    if iteration < entry.iteration + entry.tenure:
                        return True
        return False
    
    def _add_tabu(self, move_type: str, move: dict, iteration: int):
        """Thêm move vào tabu list (Section 5)"""
        # Chọn tenure ngẫu nhiên trong khoảng
        tenure = random.randint(self.tenure_min, self.tenure_max)
        
        if move_type == 'relocate' or move_type == 'cross_relocate':
            cid = move.get('cid', 0)
            self.tabu_relocate.append(TabuEntry(move_type, cid, 0, iteration, tenure))
        elif move_type == 'exchange':
            cid1, cid2 = move.get('cid1', 0), move.get('cid2', 0)
            self.tabu_exchange.append(TabuEntry(move_type, cid1, cid2, iteration, tenure))
        elif move_type == '2opt':
            cid1, cid2 = move.get('cid1', 0), move.get('cid2', 0)
            self.tabu_2opt.append(TabuEntry(move_type, cid1, cid2, iteration, tenure))
    
    def _clean_tabu(self, iteration: int):
        """Xóa các tabu entry hết hạn"""
        self.tabu_relocate = [e for e in self.tabu_relocate if iteration < e.iteration + e.tenure]
        self.tabu_exchange = [e for e in self.tabu_exchange if iteration < e.iteration + e.tenure]
        self.tabu_2opt = [e for e in self.tabu_2opt if iteration < e.iteration + e.tenure]
    
    # ==================== CÁC HÀM HỖ TRỢ ====================
    
    def _is_movable(self, stop: RouteStop) -> bool:
        """Kiểm tra stop có thể di chuyển không"""
        if stop.is_resupply_point:
            return False  # Điểm resupply không di chuyển
        if stop.customer.type in [CustomerType.PICKUP, CustomerType.DELIVERY_LOC]:
            return False  # C2 không di chuyển (giữ cặp pickup-delivery)
        if stop.item_source == ItemSource.DRONE_RESUPPLY:
            return False  # Item từ drone không di chuyển
        return True
    
    def _is_2opt_safe(self, trip: TruckTrip, i: int, j: int) -> bool:
        """Kiểm tra đoạn 2-opt có an toàn không (không có C2 hoặc drone items)"""
        for k in range(i + 1, j + 1):
            s = trip.stops[k]
            if s.customer.type in [CustomerType.PICKUP, CustomerType.DELIVERY_LOC]:
                return False
            if s.is_resupply_point or s.item_source == ItemSource.DRONE_RESUPPLY:
                return False
        return True
    
    def _recalc_timing(self, sol: Solution):
        """Tính lại tất cả timing sau khi thay đổi"""
        for route in sol.truck_routes:
            current = 0.0
            for trip in route.trips:
                if not trip.stops:
                    continue
                
                # Tìm thời gian xuất phát tối thiểu (dựa trên ready_time)
                min_dep = 0.0
                for s in trip.stops:
                    if s.customer.is_c1 and s.item_source == ItemSource.DEPOT:
                        min_dep = max(min_dep, s.customer.ready_time + TRUCK.receive_time_at_depot)
                
                trip.departure_time = max(current, min_dep)
                timeline = calculate_trip_timeline(trip, trip.departure_time)
                
                # Cập nhật timing cho mỗi stop
                for i, s in enumerate(trip.stops):
                    if i < len(timeline):
                        s.arrival_time = timeline[i]['arrival_time']
                        s.departure_time = timeline[i]['service_end']
                
                # Tính thời gian về depot
                if timeline:
                    last = trip.stops[-1].customer.position
                    trip.return_time = timeline[-1]['service_end'] + truck_travel_time_between(last, self.depot)
                else:
                    trip.return_time = trip.departure_time
                
                current = trip.return_time + TRUCK.receive_time_at_depot
    
    # ==================== POST-OPTIMIZATION (Section 7) ====================
    
    def _post_optimization(self, sol: Solution) -> Solution:
        """
        Thủ tục post-optimization (Section 7):
        1. Inter-route: λ-interchange operators
        2. Intra-route: 2-opt, Or-opt
        """
        best = copy.deepcopy(sol)
        best_result = validate_solution(best, self.instance)
        best_makespan = best_result.makespan if best_result.is_feasible else float('inf')
        
        # Phase 1: Inter-route optimization (λ-interchange)
        improved = True
        while improved:
            improved = False
            routes = best.truck_routes
            
            for i in range(len(routes)):
                for j in range(i + 1, len(routes)):
                    for ti in range(len(routes[i].trips)):
                        for tj in range(len(routes[j].trips)):
                            # (1,0)-interchange: Relocate
                            new_sol = self._inter_relocate(best, i, ti, j, tj)
                            if new_sol:
                                result = validate_solution(new_sol, self.instance)
                                if result.is_feasible and result.makespan < best_makespan:
                                    best = new_sol
                                    best_makespan = result.makespan
                                    improved = True
                                    if self.verbose:
                                        print(f"    Inter-relocate: {best_makespan:.2f}")
                            
                            # (1,1)-interchange: Exchange
                            new_sol = self._inter_exchange(best, i, ti, j, tj)
                            if new_sol:
                                result = validate_solution(new_sol, self.instance)
                                if result.is_feasible and result.makespan < best_makespan:
                                    best = new_sol
                                    best_makespan = result.makespan
                                    improved = True
                                    if self.verbose:
                                        print(f"    Inter-exchange: {best_makespan:.2f}")
        
        # Phase 2: Intra-route optimization (2-opt, Or-opt)
        for ri, route in enumerate(best.truck_routes):
            for ti, trip in enumerate(route.trips):
                if len(trip.stops) < 3:
                    continue
                
                # 2-opt
                intra_improved = True
                while intra_improved:
                    intra_improved = False
                    for i in range(len(trip.stops) - 2):
                        for j in range(i + 2, len(trip.stops)):
                            if not self._is_2opt_safe(trip, i, j):
                                continue
                            
                            new_sol = copy.deepcopy(best)
                            new_trip = new_sol.truck_routes[ri].trips[ti]
                            new_trip.stops[i+1:j+1] = new_trip.stops[i+1:j+1][::-1]
                            self._recalc_timing(new_sol)
                            
                            result = validate_solution(new_sol, self.instance)
                            if result.is_feasible and result.makespan < best_makespan:
                                best = new_sol
                                best_makespan = result.makespan
                                intra_improved = True
                                if self.verbose:
                                    print(f"    2-opt: {best_makespan:.2f}")
                                break
                        if intra_improved:
                            break
                
                # Or-opt (relocate single customer)
                intra_improved = True
                while intra_improved:
                    intra_improved = False
                    trip = best.truck_routes[ri].trips[ti]  # Refresh reference
                    
                    movable = [i for i, s in enumerate(trip.stops) if self._is_movable(s)]
                    
                    for from_pos in movable:
                        for to_pos in range(len(trip.stops) + 1):
                            if to_pos == from_pos or to_pos == from_pos + 1:
                                continue
                            
                            new_sol = copy.deepcopy(best)
                            new_trip = new_sol.truck_routes[ri].trips[ti]
                            stop = new_trip.stops.pop(from_pos)
                            adj_to = to_pos - 1 if to_pos > from_pos else to_pos
                            new_trip.stops.insert(adj_to, stop)
                            self._recalc_timing(new_sol)
                            
                            result = validate_solution(new_sol, self.instance)
                            if result.is_feasible and result.makespan < best_makespan:
                                best = new_sol
                                best_makespan = result.makespan
                                intra_improved = True
                                if self.verbose:
                                    print(f"    Or-opt: {best_makespan:.2f}")
                                break
                        if intra_improved:
                            break
        
        return best
    
    def _inter_relocate(self, sol: Solution, r1: int, t1: int, r2: int, t2: int) -> Optional[Solution]:
        """Inter-route relocate (1,0)-interchange"""
        trip1 = sol.truck_routes[r1].trips[t1]
        trip2 = sol.truck_routes[r2].trips[t2]
        
        movable = [i for i, s in enumerate(trip1.stops) if self._is_movable(s)]
        if not movable:
            return None
        
        from_pos = random.choice(movable)
        to_pos = random.randint(0, len(trip2.stops))
        
        try:
            new_sol = copy.deepcopy(sol)
            new_trip1 = new_sol.truck_routes[r1].trips[t1]
            new_trip2 = new_sol.truck_routes[r2].trips[t2]
            
            stop = new_trip1.stops.pop(from_pos)
            
            if stop.customer.is_c1 and stop.item_source == ItemSource.DEPOT:
                new_trip1.initial_load -= 1
                new_trip2.initial_load += 1
            
            new_trip2.stops.insert(to_pos, stop)
            self._recalc_timing(new_sol)
            return new_sol
        except:
            return None
    
    def _inter_exchange(self, sol: Solution, r1: int, t1: int, r2: int, t2: int) -> Optional[Solution]:
        """Inter-route exchange (1,1)-interchange"""
        trip1 = sol.truck_routes[r1].trips[t1]
        trip2 = sol.truck_routes[r2].trips[t2]
        
        movable1 = [i for i, s in enumerate(trip1.stops) if self._is_movable(s)]
        movable2 = [i for i, s in enumerate(trip2.stops) if self._is_movable(s)]
        
        if not movable1 or not movable2:
            return None
        
        p1 = random.choice(movable1)
        p2 = random.choice(movable2)
        
        try:
            new_sol = copy.deepcopy(sol)
            new_trip1 = new_sol.truck_routes[r1].trips[t1]
            new_trip2 = new_sol.truck_routes[r2].trips[t2]
            
            new_trip1.stops[p1], new_trip2.stops[p2] = new_trip2.stops[p2], new_trip1.stops[p1]
            self._recalc_timing(new_sol)
            return new_sol
        except:
            return None


def run_tabu_search(instance: Instance, initial_solution: Solution,
                    max_iterations: int = 500, verbose: bool = True) -> Solution:
    """Chạy Tabu Search"""
    ts = TabuSearch(instance, initial_solution, max_iterations, verbose)
    return ts.solve()
