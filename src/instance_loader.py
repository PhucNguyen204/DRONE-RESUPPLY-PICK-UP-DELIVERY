"""
Instance loader for Drone-Truck Resupply Problem
Parses instance files and creates problem data structures
"""

import os
from typing import List, Optional, Dict
from pathlib import Path

from src.models import (
    Customer, CustomerType, Instance, C2Request
)
from src.config import INIT_SOLUTION, DEPOT


def parse_customer_type(type_str: str) -> CustomerType:
    """Convert string type to CustomerType enum"""
    type_map = {
        'D': CustomerType.DELIVERY,
        'P': CustomerType.PICKUP,
        'DL': CustomerType.DELIVERY_LOC
    }
    if type_str not in type_map:
        raise ValueError(f"Unknown customer type: {type_str}")
    return type_map[type_str]


def load_instance(filepath: str) -> Instance:
    """
    Load an instance from file
    
    File format:
    # id X Y type ready_time pair_id
    1 16.15 18.5 D 115 0
    ...
    """
    filepath = Path(filepath)
    instance_name = filepath.stem
    
    customers: List[Customer] = []
    
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            
            # Skip empty lines and comments
            if not line or line.startswith('#'):
                continue
            
            parts = line.split()
            if len(parts) < 6:
                continue
            
            try:
                customer = Customer(
                    id=int(parts[0]),
                    x=float(parts[1]),
                    y=float(parts[2]),
                    type=parse_customer_type(parts[3]),
                    ready_time=float(parts[4]),
                    pair_id=int(parts[5])
                )
                customers.append(customer)
            except (ValueError, IndexError) as e:
                print(f"Warning: Could not parse line: {line} - {e}")
                continue
    
    # Create instance
    instance = Instance(name=instance_name, customers=customers)
    
    # Separate C1 and C2
    _separate_customer_types(instance)
    
    # Classify C1 by ready_time
    _classify_c1(instance)
    
    return instance


def _separate_customer_types(instance: Instance):
    """Separate customers into C1 and C2 groups"""
    c1_list: List[Customer] = []
    pickups: Dict[int, Customer] = {}
    deliveries: Dict[int, Customer] = {}
    
    for customer in instance.customers:
        if customer.type == CustomerType.DELIVERY:
            # C1: Delivery from depot
            c1_list.append(customer)
        elif customer.type == CustomerType.PICKUP:
            # C2: Pickup point
            pickups[customer.pair_id] = customer
        elif customer.type == CustomerType.DELIVERY_LOC:
            # C2: Delivery location
            deliveries[customer.pair_id] = customer
    
    # Create C2 requests (pair pickup with delivery)
    c2_list: List[C2Request] = []
    for pair_id, pickup in pickups.items():
        if pair_id in deliveries:
            delivery = deliveries[pair_id]
            c2_request = C2Request(
                pair_id=pair_id,
                pickup=pickup,
                delivery=delivery
            )
            c2_list.append(c2_request)
        else:
            print(f"Warning: No delivery found for pickup pair_id {pair_id}")
    
    # Check for orphan deliveries
    for pair_id in deliveries:
        if pair_id not in pickups:
            print(f"Warning: No pickup found for delivery pair_id {pair_id}")
    
    instance.c1_customers = c1_list
    instance.c2_requests = c2_list


def _classify_c1(instance: Instance):
    """
    Classify C1 customers by ready_time:
    - immediate: ready_time = 0
    - early: 0 < ready_time <= threshold
    - late: ready_time > threshold
    """
    c1_list = instance.c1_customers
    
    if not c1_list:
        return
    
    # Find max ready_time
    max_ready = max(c.ready_time for c in c1_list)
    
    if max_ready == 0:
        # All items are immediate
        instance.c1_immediate = c1_list.copy()
        instance.c1_early = []
        instance.c1_late = []
        return
    
    # Calculate threshold
    threshold = max_ready * INIT_SOLUTION.ready_time_threshold_ratio
    
    immediate: List[Customer] = []
    early: List[Customer] = []
    late: List[Customer] = []
    
    for customer in c1_list:
        if customer.ready_time == 0:
            immediate.append(customer)
        elif customer.ready_time <= threshold:
            early.append(customer)
        else:
            late.append(customer)
    
    instance.c1_immediate = immediate
    instance.c1_early = early
    instance.c1_late = late


def calculate_drone_suitability(customer: Customer, instance: Instance) -> float:
    """
    Calculate drone suitability score for a C1 customer
    
    Factors:
    - ready_time: Higher = more suitable for drone (avoid truck waiting)
    - distance from depot: Further = more suitable (truck saves time)
    - isolation: More isolated = more suitable (not on efficient truck route)
    """
    from src.utils import euclidean_distance
    
    if not customer.is_c1:
        return 0.0
    
    c1_list = instance.c1_customers
    if not c1_list:
        return 0.0
    
    # Factor 1: Ready time (normalized)
    max_ready = max(c.ready_time for c in c1_list) or 1
    ready_score = (customer.ready_time / max_ready) * INIT_SOLUTION.weight_ready_time
    
    # Factor 2: Distance from depot (normalized)
    depot_pos = DEPOT.position
    customer_pos = customer.position
    dist_to_depot = euclidean_distance(depot_pos, customer_pos)
    
    # Max possible distance in 20x20 grid is ~28.28
    max_dist = 28.28
    distance_score = (dist_to_depot / max_dist) * INIT_SOLUTION.weight_distance
    
    # Factor 3: Drone capacity compatibility
    from src.config import DRONE
    drone_capacity = DRONE.get_capacity(len(instance.customers))
    if customer.weight <= drone_capacity:
        capacity_score = INIT_SOLUTION.weight_capacity
    else:
        capacity_score = 0.0
    
    # Factor 4: Isolation (distance to nearest other customer)
    min_neighbor_dist = float('inf')
    for other in instance.customers:
        if other.id != customer.id:
            d = euclidean_distance(customer.position, other.position)
            min_neighbor_dist = min(min_neighbor_dist, d)
    
    if min_neighbor_dist == float('inf'):
        isolation_score = 0.0
    else:
        isolation_score = (min_neighbor_dist / max_dist) * INIT_SOLUTION.weight_isolation
    
    total_score = ready_score + distance_score + capacity_score + isolation_score
    
    return total_score


def analyze_instance(instance: Instance):
    """
    Analyze instance and calculate drone suitability for all C1 customers
    """
    for customer in instance.c1_customers:
        score = calculate_drone_suitability(customer, instance)
        customer.drone_score = score
        customer.is_drone_suitable = score >= INIT_SOLUTION.drone_suitability_threshold


def load_all_instances(directory: str) -> List[Instance]:
    """Load all instances from a directory"""
    instances = []
    dir_path = Path(directory)
    
    for filepath in sorted(dir_path.glob("*.txt")):
        try:
            instance = load_instance(str(filepath))
            instances.append(instance)
        except Exception as e:
            print(f"Error loading {filepath}: {e}")
    
    return instances


def get_instance_info(instance: Instance) -> str:
    """Get summary information about an instance"""
    lines = [
        f"Instance: {instance.name}",
        f"  Total customers: {instance.num_customers}",
        f"  C1 (Delivery from depot): {instance.num_c1}",
        f"    - Immediate (r=0): {len(instance.c1_immediate)}",
        f"    - Early: {len(instance.c1_early)}",
        f"    - Late: {len(instance.c1_late)}",
        f"  C2 (Pickup-Delivery pairs): {instance.num_c2_pairs}",
    ]
    
    # Ready time statistics for C1
    if instance.c1_customers:
        ready_times = [c.ready_time for c in instance.c1_customers]
        lines.append(f"  C1 ready_time range: [{min(ready_times)}, {max(ready_times)}]")
    
    return "\n".join(lines)


if __name__ == "__main__":
    # Test loading
    import sys
    
    if len(sys.argv) > 1:
        filepath = sys.argv[1]
    else:
        filepath = "Instance/U_20_2.5_Num_1_pd.txt"
    
    try:
        instance = load_instance(filepath)
        analyze_instance(instance)
        print(get_instance_info(instance))
        
        print("\nC1 Customers:")
        for c in instance.c1_customers[:5]:
            print(f"  ID={c.id}, pos=({c.x:.2f}, {c.y:.2f}), ready={c.ready_time}, "
                  f"drone_score={c.drone_score:.2f}, suitable={c.is_drone_suitable}")
        
        print("\nC2 Requests:")
        for req in instance.c2_requests:
            print(f"  Pair {req.pair_id}: Pickup ID={req.pickup.id} -> Delivery ID={req.delivery.id}")
            
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
