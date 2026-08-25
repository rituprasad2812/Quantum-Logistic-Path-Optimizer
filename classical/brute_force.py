# classical/brute_force.py
from itertools import permutations
import time
import numpy as np


class ClassicalTSPSolver:
    """Classical solvers for TSP as baseline comparison."""
    
    def __init__(self, distance_matrix):
        self.distance_matrix = np.array(distance_matrix)
        self.n = len(distance_matrix)
    
    def brute_force(self):
        """Solve TSP by checking all permutations. O(n!)"""
        start_time = time.time()
        
        cities = list(range(self.n))
        best_route = None
        best_distance = float('inf')
        
        # Fix first city to reduce permutations
        for perm in permutations(cities[1:]):
            route = [cities[0]] + list(perm)
            distance = self._calculate_distance(route)
            if distance < best_distance:
                best_distance = distance
                best_route = route
        
        elapsed = time.time() - start_time
        
        return {
            'route': best_route,
            'distance': best_distance,
            'time': elapsed,
            'method': 'Brute Force'
        }
    
    def greedy_nearest_neighbor(self, start=0):
        """Greedy nearest neighbor heuristic."""
        start_time = time.time()
        
        visited = [start]
        current = start
        
        while len(visited) < self.n:
            nearest = None
            nearest_dist = float('inf')
            for city in range(self.n):
                if city not in visited:
                    dist = self.distance_matrix[current][city]
                    if dist < nearest_dist:
                        nearest_dist = dist
                        nearest = city
            visited.append(nearest)
            current = nearest
        
        distance = self._calculate_distance(visited)
        elapsed = time.time() - start_time
        
        return {
            'route': visited,
            'distance': distance,
            'time': elapsed,
            'method': 'Greedy Nearest Neighbor'
        }
    
    def _calculate_distance(self, route):
        total = 0
        for i in range(len(route)):
            total += self.distance_matrix[route[i]][route[(i + 1) % len(route)]]
        return total