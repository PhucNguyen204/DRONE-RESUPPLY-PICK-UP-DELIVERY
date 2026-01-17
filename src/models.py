"""
Data models for Drone-Truck Resupply Problem
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Set
from enum import Enum
import copy


class CustomerType(Enum):
    """Customer types"""
    DELIVERY = "D"      # C1: Delivery from depot
    PICKUP = "P"        # C2: Pickup point
    DELIVERY_LOC = "DL" # C2: Delivery location (for pickup)


class ItemSource(Enum):
    """How item is loaded onto truck"""
    DEPOT = "depot"           # Truck picks up from depot
    DRONE_RESUPPLY = "drone"  # Drone delivers to truck


@dataclass
class Customer:
    """Represents a customer/location"""
    id: int
    x: float
    y: float
    type: CustomerType
    ready_time: float  # r_i: time when item is ready at depot
    pair_id: int       # For C2: links pickup and delivery
    weight: float = 1.0  # Package weight (default = 1)
    
    # Analysis attributes (set during classification)
    drone_score: float = 0.0
    is_drone_suitable: bool = False
    
    @property
    def position(self) -> Tuple[float, float]:
        return (self.x, self.y)
    
    @property
    def is_c1(self) -> bool:
        """Is this a C1 customer (delivery from depot)?"""
        return self.type == CustomerType.DELIVERY
    
    @property
    def is_c2_pickup(self) -> bool:
        """Is this a C2 pickup point?"""
        return self.type == CustomerType.PICKUP
    
    @property
    def is_c2_delivery(self) -> bool:
        """Is this a C2 delivery location?"""
        return self.type == CustomerType.DELIVERY_LOC
    
    def __hash__(self):
        return hash(self.id)
    
    def __eq__(self, other):
        if isinstance(other, Customer):
            return self.id == other.id
        return False


@dataclass
class C2Request:
    """A C2 pickup-delivery pair"""
    pair_id: int
    pickup: Customer      # P type
    delivery: Customer    # DL type
    
    @property
    def distance(self) -> float:
        """Distance from pickup to delivery"""
        from src.utils import euclidean_distance
        return euclidean_distance(self.pickup.position, self.delivery.position)


@dataclass
class RouteStop:
    """A stop in a truck route"""
    customer: Customer
    arrival_time: float = 0.0
    departure_time: float = 0.0
    load_after: int = 0  # Truck load after this stop
    
    # For C1 items: how they get on truck
    item_source: Optional[ItemSource] = None
    
    # For resupply points
    is_resupply_point: bool = False
    resupply_items: List[int] = field(default_factory=list)  # Item IDs received from drone
    
    @property
    def wait_time(self) -> float:
        """Time waited at this stop (for ready_time or drone)"""
        return max(0, self.departure_time - self.arrival_time - self.service_time)
    
    @property
    def service_time(self) -> float:
        from src.config import TRUCK
        return TRUCK.service_time


@dataclass
class TruckTrip:
    """A single trip of a truck (depot -> customers -> depot)"""
    trip_id: int
    stops: List[RouteStop] = field(default_factory=list)
    departure_time: float = 0.0  # When truck leaves depot for this trip
    return_time: float = 0.0     # When truck returns to depot
    initial_load: int = 0        # Items loaded at depot start
    
    def add_stop(self, stop: RouteStop, position: Optional[int] = None):
        """Add a stop to the trip"""
        if position is None:
            self.stops.append(stop)
        else:
            self.stops.insert(position, stop)
    
    @property
    def customers(self) -> List[Customer]:
        """List of customers in this trip"""
        return [stop.customer for stop in self.stops]
    
    @property
    def customer_ids(self) -> List[int]:
        """List of customer IDs in order"""
        return [stop.customer.id for stop in self.stops]


@dataclass
class TruckRoute:
    """Complete route for a truck (may have multiple trips)"""
    truck_id: int
    trips: List[TruckTrip] = field(default_factory=list)
    
    def __post_init__(self):
        if not self.trips:
            # Start with one empty trip
            self.trips = [TruckTrip(trip_id=0)]
    
    @property
    def current_trip(self) -> TruckTrip:
        """Get the current (last) trip"""
        return self.trips[-1]
    
    def add_new_trip(self) -> TruckTrip:
        """Add a new trip"""
        new_trip = TruckTrip(trip_id=len(self.trips))
        self.trips.append(new_trip)
        return new_trip
    
    @property
    def all_stops(self) -> List[RouteStop]:
        """All stops across all trips"""
        result = []
        for trip in self.trips:
            result.extend(trip.stops)
        return result
    
    @property
    def all_customers(self) -> List[Customer]:
        """All customers across all trips"""
        return [stop.customer for stop in self.all_stops]
    
    @property
    def all_customer_ids(self) -> Set[int]:
        """Set of all customer IDs"""
        return {stop.customer.id for stop in self.all_stops}
    
    @property
    def completion_time(self) -> float:
        """Time when this truck finishes all trips"""
        if not self.trips:
            return 0.0
        return self.trips[-1].return_time
    
    @property
    def total_distance(self) -> float:
        """Total distance traveled"""
        from src.utils import calculate_route_distance
        total = 0.0
        for trip in self.trips:
            total += calculate_route_distance(trip)
        return total


@dataclass
class DroneTrip:
    """A single drone trip: depot -> meet truck -> depot"""
    trip_id: int
    drone_id: int
    
    # Items carried
    items: List[int] = field(default_factory=list)  # Customer IDs of items
    total_weight: float = 0.0
    
    # Target truck and meeting point
    target_truck_id: int = -1
    meeting_customer_id: int = -1  # Customer where drone meets truck
    meeting_position: Tuple[float, float] = (0.0, 0.0)
    
    # Timing
    departure_time: float = 0.0      # When drone leaves depot
    arrival_at_meeting: float = 0.0  # When drone arrives at meeting point
    handover_end_time: float = 0.0   # When handover completes
    return_to_depot: float = 0.0     # When drone returns to depot
    
    # Waiting times
    drone_wait_time: float = 0.0     # Drone waits for truck
    truck_wait_time: float = 0.0     # Truck waits for drone
    
    @property
    def total_flight_time(self) -> float:
        """Total time drone is away from depot"""
        return self.return_to_depot - self.departure_time
    
    @property
    def is_feasible(self) -> bool:
        """Check if trip respects endurance limit"""
        from src.config import DRONE
        return self.total_flight_time <= DRONE.flight_endurance


@dataclass
class DroneSchedule:
    """Complete schedule for a drone"""
    drone_id: int
    trips: List[DroneTrip] = field(default_factory=list)
    
    def add_trip(self, trip: DroneTrip):
        """Add a trip to this drone's schedule"""
        trip.trip_id = len(self.trips)
        self.trips.append(trip)
    
    @property
    def completion_time(self) -> float:
        """Time when this drone finishes all trips"""
        if not self.trips:
            return 0.0
        return self.trips[-1].return_to_depot
    
    @property
    def total_flight_time(self) -> float:
        """Total flight time for all trips"""
        return sum(trip.total_flight_time for trip in self.trips)


@dataclass
class Solution:
    """Complete solution to the problem"""
    truck_routes: List[TruckRoute] = field(default_factory=list)
    drone_schedules: List[DroneSchedule] = field(default_factory=list)
    
    # Item assignments
    c1_assignments: Dict[int, Dict] = field(default_factory=dict)
    # {customer_id: {'source': 'depot'/'drone', 'truck_id': x, 'drone_trip_id': y, 'meeting_point': z}}
    
    # Fitness components
    _makespan: float = 0.0
    _total_distance: float = 0.0
    _drone_violation: float = 0.0
    _capacity_violation: float = 0.0
    
    @property
    def makespan(self) -> float:
        """Maximum completion time across all vehicles"""
        truck_times = [route.completion_time for route in self.truck_routes]
        drone_times = [schedule.completion_time for schedule in self.drone_schedules]
        all_times = truck_times + drone_times
        return max(all_times) if all_times else 0.0
    
    @property
    def total_distance(self) -> float:
        """Total distance traveled by trucks"""
        return sum(route.total_distance for route in self.truck_routes)
    
    @property
    def num_drone_trips(self) -> int:
        """Total number of drone trips"""
        return sum(len(schedule.trips) for schedule in self.drone_schedules)
    
    @property
    def fitness(self) -> float:
        """Fitness function value (lower is better)"""
        from src.config import TABU
        return (self.makespan + 
                TABU.alpha1_initial * self._drone_violation + 
                TABU.alpha2_initial * self._capacity_violation)
    
    def copy(self) -> 'Solution':
        """Create a deep copy of this solution"""
        return copy.deepcopy(self)
    
    def get_truck_route(self, truck_id: int) -> Optional[TruckRoute]:
        """Get route for a specific truck"""
        for route in self.truck_routes:
            if route.truck_id == truck_id:
                return route
        return None
    
    def get_drone_schedule(self, drone_id: int) -> Optional[DroneSchedule]:
        """Get schedule for a specific drone"""
        for schedule in self.drone_schedules:
            if schedule.drone_id == drone_id:
                return schedule
        return None


@dataclass
class Instance:
    """Problem instance data"""
    name: str
    customers: List[Customer] = field(default_factory=list)
    
    # Separated customer sets
    c1_customers: List[Customer] = field(default_factory=list)  # Delivery from depot
    c2_requests: List[C2Request] = field(default_factory=list)  # Pickup-delivery pairs
    
    # Classification of C1
    c1_immediate: List[Customer] = field(default_factory=list)  # ready_time = 0
    c1_early: List[Customer] = field(default_factory=list)      # 0 < ready_time <= threshold
    c1_late: List[Customer] = field(default_factory=list)       # ready_time > threshold
    
    @property
    def num_customers(self) -> int:
        return len(self.customers)
    
    @property
    def num_c1(self) -> int:
        return len(self.c1_customers)
    
    @property
    def num_c2_pairs(self) -> int:
        return len(self.c2_requests)
    
    def get_customer_by_id(self, customer_id: int) -> Optional[Customer]:
        """Get customer by ID"""
        for c in self.customers:
            if c.id == customer_id:
                return c
        return None
    
    def get_c2_by_pair_id(self, pair_id: int) -> Optional[C2Request]:
        """Get C2 request by pair ID"""
        for req in self.c2_requests:
            if req.pair_id == pair_id:
                return req
        return None


@dataclass
class EvaluationResult:
    """Result of solution evaluation"""
    is_feasible: bool = True
    makespan: float = 0.0
    total_distance: float = 0.0
    num_drone_trips: int = 0
    
    # Violations
    drone_endurance_violation: float = 0.0
    truck_capacity_violation: float = 0.0
    c2_precedence_violations: int = 0
    
    # Statistics
    c1_by_drone_count: int = 0
    c1_by_depot_count: int = 0
    total_truck_wait_time: float = 0.0
    total_drone_wait_time: float = 0.0
    
    # Errors for debugging
    errors: List[str] = field(default_factory=list)
    
    def add_error(self, error: str):
        """Add an error message"""
        self.errors.append(error)
        self.is_feasible = False
