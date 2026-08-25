# utils/graph_utils.py
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from itertools import permutations


class LogisticsGraph:
    """Represents a logistics network as a weighted graph."""
    
    def __init__(self, num_cities=4, seed=42):
        self.num_cities = num_cities
        self.seed = seed
        self.graph = None
        self.distance_matrix = None
        self.city_names = [f"City_{i}" for i in range(num_cities)]
        self._generate_graph()
    
    def _generate_graph(self):
        """Generate a random complete weighted graph."""
        np.random.seed(self.seed)
        self.graph = nx.complete_graph(self.num_cities)
        self.distance_matrix = np.zeros((self.num_cities, self.num_cities))
        
        for i, j in self.graph.edges():
            weight = np.random.randint(10, 100)
            self.graph[i][j]['weight'] = weight
            self.distance_matrix[i][j] = weight
            self.distance_matrix[j][i] = weight
    
    def from_custom_matrix(self, matrix, city_names=None):
        """Load a custom distance matrix."""
        self.distance_matrix = np.array(matrix)
        self.num_cities = len(matrix)
        self.graph = nx.from_numpy_array(self.distance_matrix)
        if city_names:
            self.city_names = city_names
    
    def get_total_distance(self, route):
        """Calculate total distance for a given route."""
        total = 0
        for i in range(len(route)):
            total += self.distance_matrix[route[i]][route[(i + 1) % len(route)]]
        return total
    
    def visualize(self, route=None, title="Logistics Network"):
        """Visualize the graph and optionally highlight a route."""
        pos = nx.spring_layout(self.graph, seed=self.seed)
        plt.figure(figsize=(10, 8))
        
        # Draw all edges
        nx.draw_networkx_edges(self.graph, pos, alpha=0.3)
        
        # Highlight route
        if route:
            route_edges = [(route[i], route[(i + 1) % len(route)]) 
                          for i in range(len(route))]
            nx.draw_networkx_edges(self.graph, pos, edgelist=route_edges,
                                   edge_color='red', width=3)
        
        # Draw nodes and labels
        nx.draw_networkx_nodes(self.graph, pos, node_color='lightblue',
                               node_size=700, edgecolors='black')
        labels = {i: self.city_names[i] for i in range(self.num_cities)}
        nx.draw_networkx_labels(self.graph, pos, labels, font_size=10)
        
        # Edge weight labels
        edge_labels = nx.get_edge_attributes(self.graph, 'weight')
        nx.draw_networkx_edge_labels(self.graph, pos, edge_labels, font_size=8)
        
        plt.title(title)
        plt.axis('off')
        plt.tight_layout()
        plt.savefig(f"results/figures/{title.replace(' ', '_')}.png", dpi=150)
        plt.show()


# QUBO Formulation for TSP
class TSP_QUBO:
    """
    Formulate TSP as a Quadratic Unconstrained Binary Optimization (QUBO) problem.
    
    Binary variables: x_{i,p} = 1 if city i is visited at position p
    
    Objective: minimize sum of distances
    Constraints: 
        - Each city visited exactly once
        - Each position has exactly one city
    """
    
    def __init__(self, distance_matrix, penalty=1000):
        self.distance_matrix = np.array(distance_matrix)
        self.n = len(distance_matrix)
        self.penalty = penalty
    
    def get_qubo_matrix(self):
        """Construct the QUBO matrix Q."""
        n = self.n
        N = n * n  # Total binary variables
        Q = np.zeros((N, N))
        
        # --- Objective: Minimize total travel distance ---
        for i in range(n):
            for j in range(n):
                if i != j:
                    for p in range(n):
                        # x_{i,p} * x_{j,(p+1)%n} * d_{i,j}
                        idx1 = i * n + p
                        idx2 = j * n + (p + 1) % n
                        Q[idx1][idx2] += self.distance_matrix[i][j]
        
        # --- Constraint 1: Each city visited exactly once ---
        for i in range(n):
            for p in range(n):
                idx = i * n + p
                Q[idx][idx] -= self.penalty  # Linear term
                for q in range(p + 1, n):
                    idx2 = i * n + q
                    Q[idx][idx2] += 2 * self.penalty  # Quadratic penalty
        
        # --- Constraint 2: Each position has exactly one city ---
        for p in range(n):
            for i in range(n):
                idx = i * n + p
                Q[idx][idx] -= self.penalty
                for j in range(i + 1, n):
                    idx2 = j * n + p
                    Q[idx][idx2] += 2 * self.penalty
        
        # Add constant offset
        offset = 2 * n * self.penalty
        
        return Q, offset
    
    def decode_solution(self, binary_vector):
        """Decode binary solution vector to route."""
        n = self.n
        route = []
        for p in range(n):
            for i in range(n):
                if binary_vector[i * n + p] == 1:
                    route.append(i)
                    break
        return route
    
    def is_valid_solution(self, route):
        """Check if a route is a valid TSP solution."""
        return (len(route) == self.n and 
                len(set(route)) == self.n and 
                all(0 <= c < self.n for c in route))