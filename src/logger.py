"""
Logger for Drone-Truck Resupply Problem
Detailed logging for debugging and solution analysis
"""

import os
from datetime import datetime
from typing import List, Optional
from pathlib import Path

from src.models import (
    Solution, Instance, TruckRoute, DroneTrip, DroneSchedule,
    Customer, CustomerType, C2Request, EvaluationResult, ItemSource
)
from src.config import DEPOT, TRUCK, DRONE
from src.utils import (
    get_truck_distance, euclidean_distance,
    calculate_trip_timeline
)


class SolutionLogger:
    """Logger for detailed solution output"""
    
    def __init__(self, output_dir: str = "output"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def log_solution(self, solution: Solution, instance: Instance,
                     eval_result: Optional[EvaluationResult] = None,
                     filename: Optional[str] = None) -> str:
        """
        Create detailed log of a solution
        
        Args:
            solution: Solution to log
            instance: Problem instance
            eval_result: Optional evaluation result
            filename: Output filename (auto-generated if None)
        
        Returns:
            Path to log file
        """
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"solution_{instance.name}_{timestamp}.log"
        
        filepath = self.output_dir / filename
        
        lines = []
        
        # Header
        lines.extend(self._log_header(instance))
        
        # Summary
        lines.extend(self._log_summary(solution, instance, eval_result))
        
        # C1 Assignment details
        lines.extend(self._log_c1_assignment(solution, instance))
        
        # C2 Verification
        lines.extend(self._log_c2_verification(solution, instance))
        
        # Truck routes
        lines.extend(self._log_truck_routes(solution, instance))
        
        # Drone schedules
        lines.extend(self._log_drone_schedules(solution, instance))
        
        # Timeline visualization
        lines.extend(self._log_timeline(solution, instance))
        
        # Write to file
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines))
        
        return str(filepath)
    
    def _log_header(self, instance: Instance) -> List[str]:
        """Generate log header"""
        return [
            "=" * 70,
            "DRONE-TRUCK RESUPPLY SOLUTION LOG",
            "=" * 70,
            f"Instance: {instance.name}",
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "",
            "Instance Info:",
            f"  Total customers: {instance.num_customers}",
            f"  C1 (Delivery from depot): {instance.num_c1}",
            f"    - Immediate (r=0): {len(instance.c1_immediate)}",
            f"    - Early: {len(instance.c1_early)}",
            f"    - Late: {len(instance.c1_late)}",
            f"  C2 (Pickup-Delivery): {instance.num_c2_pairs} pairs",
            "",
        ]
    
    def _log_summary(self, solution: Solution, instance: Instance,
                     eval_result: Optional[EvaluationResult]) -> List[str]:
        """Generate summary section"""
        lines = [
            "=" * 70,
            "SOLUTION SUMMARY",
            "=" * 70,
        ]
        
        if eval_result:
            lines.extend([
                f"Feasible: {eval_result.is_feasible}",
                f"Makespan: {eval_result.makespan:.2f} min",
                f"Total truck distance: {eval_result.total_distance:.2f} km",
                "",
                "Assignment:",
                f"  C1 by drone resupply: {eval_result.c1_by_drone_count}",
                f"  C1 from depot: {eval_result.c1_by_depot_count}",
                "",
                "Drone usage:",
                f"  Total drone trips: {eval_result.num_drone_trips}",
                "",
                "Violations:",
                f"  Drone endurance: {eval_result.drone_endurance_violation:.2f} min",
                f"  Truck capacity: {eval_result.truck_capacity_violation:.2f}",
                f"  C2 precedence: {eval_result.c2_precedence_violations}",
            ])
            
            if eval_result.errors:
                lines.extend([
                    "",
                    "ERRORS:",
                ])
                for error in eval_result.errors:
                    lines.append(f"  ! {error}")
        else:
            lines.extend([
                f"Makespan: {solution.makespan:.2f} min",
                f"Total truck distance: {solution.total_distance:.2f} km",
                f"Drone trips: {solution.num_drone_trips}",
            ])
        
        lines.append("")
        return lines
    
    def _log_c1_assignment(self, solution: Solution, instance: Instance) -> List[str]:
        """Log how C1 items are assigned (drone vs depot)"""
        lines = [
            "=" * 70,
            "C1 ASSIGNMENT DETAILS",
            "=" * 70,
            "",
            "Legend: [D]=Drone resupply, [T]=Truck from depot",
            "",
        ]
        
        # Build assignment map
        c1_info = {}
        for c in instance.c1_customers:
            c1_info[c.id] = {
                'customer': c,
                'source': 'unknown',
                'truck_id': None,
                'meeting_point': None
            }
        
        # Find assignments from truck routes
        for route in solution.truck_routes:
            for trip in route.trips:
                for stop in trip.stops:
                    if stop.customer.id in c1_info:
                        c1_info[stop.customer.id]['truck_id'] = route.truck_id
                        if stop.item_source == ItemSource.DRONE_RESUPPLY:
                            c1_info[stop.customer.id]['source'] = 'drone'
                        else:
                            c1_info[stop.customer.id]['source'] = 'depot'
        
        # Sort by ready_time
        sorted_c1 = sorted(instance.c1_customers, key=lambda c: c.ready_time)
        
        for c in sorted_c1:
            info = c1_info[c.id]
            source_marker = "[D]" if info['source'] == 'drone' else "[T]"
            lines.append(
                f"  {source_marker} Item {c.id:3d}: "
                f"ready={c.ready_time:6.1f}, "
                f"pos=({c.x:5.2f}, {c.y:5.2f}), "
                f"truck={info['truck_id']}"
            )
        
        lines.append("")
        return lines
    
    def _log_c2_verification(self, solution: Solution, instance: Instance) -> List[str]:
        """Log C2 constraint verification"""
        lines = [
            "=" * 70,
            "C2 VERIFICATION (Pickup-Delivery Pairs)",
            "=" * 70,
            "",
        ]
        
        for req in instance.c2_requests:
            pickup_id = req.pickup.id
            delivery_id = req.delivery.id
            
            # Find positions
            pickup_info = None
            delivery_info = None
            
            for route in solution.truck_routes:
                for trip_idx, trip in enumerate(route.trips):
                    for pos, stop in enumerate(trip.stops):
                        if stop.customer.id == pickup_id:
                            pickup_info = (route.truck_id, trip_idx, pos)
                        elif stop.customer.id == delivery_id:
                            delivery_info = (route.truck_id, trip_idx, pos)
            
            # Check validity
            valid = "✓"
            if pickup_info is None or delivery_info is None:
                valid = "✗ MISSING"
            elif pickup_info[0] != delivery_info[0]:
                valid = "✗ DIFF TRUCK"
            elif pickup_info[1] > delivery_info[1]:
                valid = "✗ WRONG TRIP ORDER"
            elif pickup_info[1] == delivery_info[1] and pickup_info[2] >= delivery_info[2]:
                valid = "✗ WRONG ORDER"
            
            lines.append(
                f"  Pair {req.pair_id}: "
                f"P[{pickup_id}]@({req.pickup.x:.1f},{req.pickup.y:.1f}) -> "
                f"DL[{delivery_id}]@({req.delivery.x:.1f},{req.delivery.y:.1f}) "
                f"| {valid}"
            )
            
            if pickup_info:
                lines.append(f"    Pickup: truck {pickup_info[0]}, trip {pickup_info[1]}, pos {pickup_info[2]}")
            if delivery_info:
                lines.append(f"    Delivery: truck {delivery_info[0]}, trip {delivery_info[1]}, pos {delivery_info[2]}")
        
        lines.append("")
        return lines
    
    def _log_truck_routes(self, solution: Solution, instance: Instance) -> List[str]:
        """Log detailed truck routes"""
        lines = [
            "=" * 70,
            "TRUCK ROUTES",
            "=" * 70,
            "",
        ]
        
        depot = DEPOT.position
        
        for route in solution.truck_routes:
            lines.append(f"TRUCK {route.truck_id}:")
            lines.append("-" * 50)
            
            total_distance = 0
            
            for trip_idx, trip in enumerate(route.trips):
                lines.append(f"  Trip {trip_idx}:")
                lines.append(f"    Departure: t={trip.departure_time:.1f} min")
                lines.append(f"    Initial load: {trip.initial_load}")
                
                # Calculate timeline
                timeline = calculate_trip_timeline(trip, trip.departure_time)
                
                prev_pos = depot
                current_load = trip.initial_load
                
                for i, stop in enumerate(trip.stops):
                    c = stop.customer
                    dist = get_truck_distance(prev_pos, c.position)
                    total_distance += dist
                    
                    # Load change
                    if c.type == CustomerType.PICKUP:
                        load_change = f"+{int(c.weight)}"
                        current_load += int(c.weight)
                    elif c.type in [CustomerType.DELIVERY, CustomerType.DELIVERY_LOC]:
                        load_change = f"-{int(c.weight)}"
                        current_load -= int(c.weight)
                    else:
                        load_change = "0"
                    
                    # Resupply info
                    resupply_str = ""
                    if stop.is_resupply_point:
                        resupply_str = f" [RESUPPLY: {stop.resupply_items}]"
                        current_load += len(stop.resupply_items)
                    
                    # Source info for C1
                    source_str = ""
                    if c.is_c1:
                        if stop.item_source == ItemSource.DRONE_RESUPPLY:
                            source_str = " [from drone]"
                        else:
                            source_str = " [from depot]"
                    
                    timing = timeline[i] if i < len(timeline) else {}
                    arr_time = timing.get('arrival_time', 0)
                    
                    lines.append(
                        f"    [{i}] Customer {c.id:3d} ({c.type.value:2s}): "
                        f"arr={arr_time:6.1f}, "
                        f"pos=({c.x:5.2f},{c.y:5.2f}), "
                        f"dist={dist:5.2f}km, "
                        f"load={load_change}→{current_load}"
                        f"{source_str}{resupply_str}"
                    )
                    
                    prev_pos = c.position
                
                # Return to depot
                return_dist = get_truck_distance(prev_pos, depot)
                total_distance += return_dist
                lines.append(f"    Return to depot: dist={return_dist:.2f}km, t={trip.return_time:.1f}")
            
            lines.append(f"  Total distance: {total_distance:.2f} km")
            lines.append(f"  Completion time: {route.completion_time:.1f} min")
            lines.append("")
        
        return lines
    
    def _log_drone_schedules(self, solution: Solution, instance: Instance) -> List[str]:
        """Log detailed drone schedules"""
        lines = [
            "=" * 70,
            "DRONE SCHEDULES",
            "=" * 70,
            "",
        ]
        
        if not solution.drone_schedules:
            lines.append("  No drone trips.")
            lines.append("")
            return lines
        
        depot = DEPOT.position
        
        for schedule in solution.drone_schedules:
            lines.append(f"DRONE {schedule.drone_id}:")
            lines.append("-" * 50)
            
            if not schedule.trips:
                lines.append("  No trips.")
                continue
            
            for trip in schedule.trips:
                # Get item details
                item_details = []
                for item_id in trip.items:
                    c = instance.get_customer_by_id(item_id)
                    if c:
                        item_details.append(f"{item_id}(r={c.ready_time})")
                
                meeting_dist = euclidean_distance(depot, trip.meeting_position)
                
                lines.append(f"  Trip {trip.trip_id}:")
                lines.append(f"    Items: {item_details}")
                lines.append(f"    Target truck: {trip.target_truck_id}")
                lines.append(f"    Meeting point: customer {trip.meeting_customer_id} @ {trip.meeting_position}")
                lines.append(f"    Meeting distance from depot: {meeting_dist:.2f} km")
                lines.append(f"    Timing:")
                lines.append(f"      Departure: {trip.departure_time:.1f} min")
                lines.append(f"      Arrival at meeting: {trip.arrival_at_meeting:.1f} min")
                lines.append(f"      Drone wait: {trip.drone_wait_time:.1f} min")
                lines.append(f"      Truck wait: {trip.truck_wait_time:.1f} min")
                lines.append(f"      Handover end: {trip.handover_end_time:.1f} min")
                lines.append(f"      Return to depot: {trip.return_to_depot:.1f} min")
                lines.append(f"    Total flight time: {trip.total_flight_time:.1f} min (limit: {DRONE.flight_endurance})")
                
                feasible = "✓" if trip.is_feasible else "✗ VIOLATION"
                lines.append(f"    Feasible: {feasible}")
            
            lines.append(f"  Total trips: {len(schedule.trips)}")
            lines.append(f"  Total flight time: {schedule.total_flight_time:.1f} min")
            lines.append("")
        
        return lines
    
    def _log_timeline(self, solution: Solution, instance: Instance) -> List[str]:
        """Generate timeline visualization"""
        lines = [
            "=" * 70,
            "TIMELINE VISUALIZATION",
            "=" * 70,
            "",
        ]
        
        # Collect all events
        events = []
        
        # Truck events
        for route in solution.truck_routes:
            for trip in route.trips:
                timeline = calculate_trip_timeline(trip, trip.departure_time)
                
                events.append({
                    'time': trip.departure_time,
                    'type': 'TRUCK_DEPART',
                    'vehicle': f'Truck {route.truck_id}',
                    'details': f'Trip {trip.trip_id} starts'
                })
                
                for info in timeline[:-1]:  # Exclude depot return
                    events.append({
                        'time': info['arrival_time'],
                        'type': 'TRUCK_ARRIVE',
                        'vehicle': f'Truck {route.truck_id}',
                        'details': f"Customer {info['customer_id']} ({info['customer_type']})"
                    })
                
                events.append({
                    'time': trip.return_time,
                    'type': 'TRUCK_RETURN',
                    'vehicle': f'Truck {route.truck_id}',
                    'details': f'Trip {trip.trip_id} ends'
                })
        
        # Drone events
        for schedule in solution.drone_schedules:
            for trip in schedule.trips:
                events.append({
                    'time': trip.departure_time,
                    'type': 'DRONE_DEPART',
                    'vehicle': f'Drone {schedule.drone_id}',
                    'details': f'Items {trip.items}'
                })
                
                events.append({
                    'time': trip.arrival_at_meeting,
                    'type': 'DRONE_MEET',
                    'vehicle': f'Drone {schedule.drone_id}',
                    'details': f'Meet Truck {trip.target_truck_id} at customer {trip.meeting_customer_id}'
                })
                
                events.append({
                    'time': trip.return_to_depot,
                    'type': 'DRONE_RETURN',
                    'vehicle': f'Drone {schedule.drone_id}',
                    'details': 'Back to depot'
                })
        
        # Sort by time
        events.sort(key=lambda e: (e['time'], e['type']))
        
        # Output events
        for event in events:
            lines.append(
                f"  t={event['time']:7.1f} | {event['type']:13s} | "
                f"{event['vehicle']:10s} | {event['details']}"
            )
        
        lines.append("")
        lines.append(f"Makespan: {solution.makespan:.1f} min")
        lines.append("")
        
        return lines


def create_solution_log(solution: Solution, instance: Instance,
                        eval_result: Optional[EvaluationResult] = None,
                        output_dir: str = "output",
                        filename: Optional[str] = None) -> str:
    """Convenience function to create solution log"""
    logger = SolutionLogger(output_dir)
    return logger.log_solution(solution, instance, eval_result, filename)


if __name__ == "__main__":
    print("Logger module loaded successfully")
