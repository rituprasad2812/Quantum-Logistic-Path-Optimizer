# quantum_solvers/grover_cirq.py
import cirq
import numpy as np
import time
from itertools import permutations


class GroverTSPSolver:
    """
    Use Grover's algorithm (Cirq) to search for optimal TSP routes.
    For small instances, we encode all possible routes and use an oracle
    to mark routes below a distance threshold.
    """
    
    def __init__(self, distance_matrix):
        self.distance_matrix = np.array(distance_matrix)
        self.n = len(distance_matrix)
    
    def _get_all_routes(self):
        """Generate all possible routes (fix first city)."""
        cities = list(range(self.n))
        routes = []
        for perm in permutations(cities[1:]):
            route = [0] + list(perm)
            routes.append(route)
        return routes
    
    def _route_distance(self, route):
        total = 0
        for i in range(len(route)):
            total += self.distance_matrix[route[i]][route[(i + 1) % len(route)]]
        return total
    
    def solve(self, threshold_percentile=25):
        """
        Grover's search for routes below a distance threshold.
        
        This is a simplified/educational implementation:
        - Enumerate routes, compute distances
        - Use Grover's to search for good routes
        - Demonstrates quantum speedup concept
        """
        start_time = time.time()
        
        routes = self._get_all_routes()
        distances = [self._route_distance(r) for r in routes]
        
        # Set threshold (top 25% best routes)
        threshold = np.percentile(distances, threshold_percentile)
        num_solutions = sum(1 for d in distances if d <= threshold)
        
        N = len(routes)
        num_qubits = int(np.ceil(np.log2(N)))
        
        print(f"  Total routes: {N}")
        print(f"  Routes below threshold ({threshold}): {num_solutions}")
        print(f"  Qubits needed: {num_qubits}")
        
        # Build Grover's circuit
        qubits = cirq.LineQubit.range(num_qubits)
        circuit = self._build_grover_circuit(
            qubits, N, num_solutions, distances, threshold
        )
        
        # Simulate
        simulator = cirq.Simulator()
        result = simulator.simulate(circuit)
        
        # Measure
        measurement_circuit = circuit + cirq.measure(*qubits, key='result')
        samples = simulator.run(measurement_circuit, repetitions=1000)
        measurements = samples.measurements['result']
        
        # Analyze results
        best_route, best_distance = self._analyze_results(
            measurements, routes, distances
        )
        
        elapsed = time.time() - start_time
        
        return {
            'route': best_route,
            'distance': best_distance,
            'time': elapsed,
            'method': "Grover's Search (Cirq)",
            'circuit_depth': len(circuit),
            'num_qubits': num_qubits,
            'threshold': threshold
        }
    
    def _build_grover_circuit(self, qubits, N, M, distances, threshold):
        """Build Grover's circuit."""
        num_qubits = len(qubits)
        
        # Optimal iterations
        if M > 0:
            iterations = max(1, int(np.pi / 4 * np.sqrt(N / M)))
        else:
            iterations = 1
        
        print(f"  Grover iterations: {iterations}")
        
        circuit = cirq.Circuit()
        
        # Hadamard on all qubits - superposition
        circuit.append(cirq.H.on_each(*qubits))
        
        for _ in range(iterations):
            # Oracle: mark states corresponding to good routes
            circuit.append(self._oracle(qubits, distances, threshold, N))
            
            # Diffusion operator
            circuit.append(self._diffusion(qubits))
        
        return circuit
    
    def _oracle(self, qubits, distances, threshold, N):
        """
        Oracle marks computational basis states corresponding 
        to routes with distance <= threshold.
        """
        operations = []
        num_qubits = len(qubits)
        
        for idx in range(min(N, 2**num_qubits)):
            if idx < len(distances) and distances[idx] <= threshold:
                # Convert index to binary and apply phase flip
                binary = format(idx, f'0{num_qubits}b')
                
                # Apply X gates for 0s
                for i, bit in enumerate(binary):
                    if bit == '0':
                        operations.append(cirq.X(qubits[i]))
                
                # Multi-controlled Z
                if num_qubits == 1:
                    operations.append(cirq.Z(qubits[0]))
                elif num_qubits == 2:
                    operations.append(cirq.CZ(qubits[0], qubits[1]))
                else:
                    # Decompose multi-controlled Z
                    operations.append(
                        cirq.Z(qubits[-1]).controlled_by(*qubits[:-1])
                    )
                
                # Undo X gates
                for i, bit in enumerate(binary):
                    if bit == '0':
                        operations.append(cirq.X(qubits[i]))
        
        return operations
    
    def _diffusion(self, qubits):
        """Grover diffusion operator (inversion about mean)."""
        operations = []
        
        # H on all
        operations.extend([cirq.H(q) for q in qubits])
        # X on all
        operations.extend([cirq.X(q) for q in qubits])
        
        # Multi-controlled Z
        if len(qubits) == 1:
            operations.append(cirq.Z(qubits[0]))
        elif len(qubits) == 2:
            operations.append(cirq.CZ(qubits[0], qubits[1]))
        else:
            operations.append(
                cirq.Z(qubits[-1]).controlled_by(*qubits[:-1])
            )
        
        # X on all
        operations.extend([cirq.X(q) for q in qubits])
        # H on all
        operations.extend([cirq.H(q) for q in qubits])
        
        return operations
    
    def _analyze_results(self, measurements, routes, distances):
        """Find the best route from measurement results."""
        from collections import Counter
        
        # Count measurement outcomes
        counts = Counter()
        for measurement in measurements:
            idx = int(''.join(str(b) for b in measurement), 2)
            counts[idx] += 1
        
        # Find best valid route
        best_route = None
        best_distance = float('inf')
        
        for idx, count in counts.most_common():
            if idx < len(routes):
                dist = distances[idx]
                if dist < best_distance:
                    best_distance = dist
                    best_route = routes[idx]
        
        return best_route, best_distance
    
    def visualize_circuit(self):
        """Print and save the Grover circuit."""
        routes = self._get_all_routes()
        distances = [self._route_distance(r) for r in routes]
        N = len(routes)
        num_qubits = int(np.ceil(np.log2(N)))
        qubits = cirq.LineQubit.range(num_qubits)
        
        threshold = np.percentile(distances, 25)
        M = sum(1 for d in distances if d <= threshold)
        
        circuit = self._build_grover_circuit(qubits, N, M, distances, threshold)
        print(circuit)
        return circuit