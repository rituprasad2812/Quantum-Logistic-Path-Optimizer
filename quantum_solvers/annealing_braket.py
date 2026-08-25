# quantum_solvers/annealing_braket.py
"""
Quantum Annealing Solver using Amazon Braket (with Simulated Annealing fallback)
=================================================================================
- Tries to use Amazon Braket D-Wave QPU if credentials are available
- Falls back to Simulated Annealing if Braket is not available
"""

import numpy as np
import time
import random


class BraketAnnealingSolver:
    """
    Quantum Annealing approach using Amazon Braket.
    Uses D-Wave simulator/QPU for QUBO optimization.

    NOTE: For local simulation without AWS credentials,
    we use a simulated annealing fallback automatically.
    """

    def __init__(self, distance_matrix):
        self.distance_matrix = np.array(distance_matrix, dtype=float)
        self.n = len(distance_matrix)

    # ------------------------------------------------------------------ #
    #  QUBO FORMULATION
    # ------------------------------------------------------------------ #

    def _build_qubo_dict(self, penalty=200):
        """
        Build QUBO as a dictionary for Braket/D-Wave.
        Keys are (i, j) tuples, values are coefficients.
        """
        n = self.n
        Q = {}

        # --- Distance objective ---
        for i in range(n):
            for j in range(n):
                if i != j:
                    for p in range(n):
                        p_next = (p + 1) % n
                        var_a = i * n + p
                        var_b = j * n + p_next

                        # Ensure upper triangular
                        if var_a <= var_b:
                            key = (var_a, var_b)
                        else:
                            key = (var_b, var_a)

                        Q[key] = Q.get(key, 0) + self.distance_matrix[i][j]

        # --- Row constraints: each city visited exactly once ---
        for i in range(n):
            for p in range(n):
                # Linear term (diagonal)
                key = (i * n + p, i * n + p)
                Q[key] = Q.get(key, 0) - penalty

                # Quadratic penalty between positions
                for q in range(p + 1, n):
                    key = (i * n + p, i * n + q)
                    Q[key] = Q.get(key, 0) + 2 * penalty

        # --- Column constraints: each position has exactly one city ---
        for p in range(n):
            for i in range(n):
                # Linear term (diagonal)
                key = (i * n + p, i * n + p)
                Q[key] = Q.get(key, 0) - penalty

                # Quadratic penalty between cities
                for j in range(i + 1, n):
                    key = (i * n + p, j * n + p)
                    Q[key] = Q.get(key, 0) + 2 * penalty

        return Q

    # ------------------------------------------------------------------ #
    #  AMAZON BRAKET SOLVER
    # ------------------------------------------------------------------ #

    def solve_with_braket(self):
        """
        Solve using Amazon Braket D-Wave QPU.
        Requires valid AWS credentials and Braket setup.
        Falls back to simulated annealing automatically.
        """
        try:
            print("  Attempting to connect to Amazon Braket...")
            from braket.ocean_plugin import BraketDWaveSampler
            from braket.aws import AwsDevice
            from dimod import BinaryQuadraticModel
            from dwave.system import EmbeddingComposite

            Q = self._build_qubo_dict()
            bqm = BinaryQuadraticModel.from_qubo(Q)

            # D-Wave Advantage via Braket
            device_arn = (
                "arn:aws:braket:::device/qpu/d-wave/Advantage_system4"
            )
            device  = AwsDevice(device_arn)
            sampler = BraketDWaveSampler(device)
            sampler = EmbeddingComposite(sampler)

            start_time = time.time()
            response   = sampler.sample(bqm, num_reads=1000)
            elapsed    = time.time() - start_time

            best   = response.first.sample
            route  = self._decode_dict_solution(best)
            valid  = self._is_valid_route(route)
            dist   = self._calculate_distance(route) if valid else float('inf')

            print(f"  Braket QPU completed in {elapsed:.2f}s")

            return {
                'route'    : route if valid else None,
                'distance' : dist,
                'time'     : elapsed,
                'method'   : 'Quantum Annealing (Braket D-Wave)',
                'valid'    : valid
            }

        except ImportError:
            print("  Braket SDK not installed.")
            print("  Falling back to Simulated Annealing...")
            return self.solve_simulated_annealing()

        except Exception as e:
            print(f"  Braket connection failed: {e}")
            print("  Falling back to Simulated Annealing...")
            return self.solve_simulated_annealing()

    # ------------------------------------------------------------------ #
    #  SIMULATED ANNEALING (Fallback)
    # ------------------------------------------------------------------ #

    def solve_simulated_annealing(self,
                                   num_reads=1000,
                                   num_sweeps=1000,
                                   initial_temp=100.0,
                                   cooling_rate=0.995):
        """
        Classical Simulated Annealing — analog of quantum annealing.
        Used as a fallback when Braket/D-Wave is not available.

        Parameters
        ----------
        num_reads    : number of independent annealing runs
        num_sweeps   : number of sweeps per run
        initial_temp : starting temperature
        cooling_rate : temperature decay per sweep
        """
        print(f"  Running Simulated Annealing...")
        print(f"  Reads: {num_reads} | Sweeps: {num_sweeps}")

        start_time = time.time()

        n        = self.n
        num_vars = n * n
        Q        = self._build_qubo_dict()

        best_solution = None
        best_energy   = float('inf')
        valid_count   = 0

        for read in range(num_reads):
            # --- Smart Initialization ---
            # Start with a valid permutation assignment
            x   = [0] * num_vars
            perm = list(np.random.permutation(n))
            for position, city in enumerate(perm):
                x[city * n + position] = 1

            current_energy = self._evaluate_qubo(x, Q)
            temperature    = initial_temp

            # --- Annealing Loop ---
            for sweep in range(num_sweeps):
                # Choose a random move
                move_type = random.random()

                if move_type < 0.5:
                    # Flip a single random bit
                    bit         = random.randint(0, num_vars - 1)
                    x[bit]      = 1 - x[bit]
                    new_energy  = self._evaluate_qubo(x, Q)
                    delta       = new_energy - current_energy

                    # Metropolis acceptance criterion
                    if (delta < 0 or
                            random.random() < np.exp(
                                -delta / max(temperature, 1e-10)
                            )):
                        current_energy = new_energy
                    else:
                        x[bit] = 1 - x[bit]  # Revert

                else:
                    # Swap two positions (smarter move for TSP)
                    city_a = random.randint(0, n - 1)
                    city_b = random.randint(0, n - 1)
                    pos_a  = random.randint(0, n - 1)
                    pos_b  = random.randint(0, n - 1)

                    if city_a != city_b and pos_a != pos_b:
                        # Swap assignments
                        x[city_a * n + pos_a], x[city_b * n + pos_b] = (
                            x[city_b * n + pos_b],
                            x[city_a * n + pos_a]
                        )

                        new_energy = self._evaluate_qubo(x, Q)
                        delta      = new_energy - current_energy

                        if (delta < 0 or
                                random.random() < np.exp(
                                    -delta / max(temperature, 1e-10)
                                )):
                            current_energy = new_energy
                        else:
                            # Revert swap
                            x[city_a * n + pos_a], x[city_b * n + pos_b] = (
                                x[city_b * n + pos_b],
                                x[city_a * n + pos_a]
                            )

                temperature *= cooling_rate

            # --- Track best solution ---
            if current_energy < best_energy:
                best_energy   = current_energy
                best_solution = x.copy()

            # Check validity
            route = self._decode_solution(x)
            if self._is_valid_route(route):
                valid_count += 1

        elapsed = time.time() - start_time

        # --- Decode best solution ---
        route = self._decode_solution(best_solution) if best_solution else []
        valid = self._is_valid_route(route)
        dist  = self._calculate_distance(route) if valid else float('inf')

        print(f"  Valid solutions found: {valid_count}/{num_reads}")
        print(f"  Best energy: {best_energy:.2f}")

        return {
            'route'    : route if valid else None,
            'distance' : dist,
            'time'     : elapsed,
            'method'   : 'Simulated Annealing (Braket fallback)',
            'energy'   : best_energy,
            'valid'    : valid,
            'valid_count': valid_count
        }

    # ------------------------------------------------------------------ #
    #  HELPER METHODS
    # ------------------------------------------------------------------ #

    def _evaluate_qubo(self, x, Q):
        """Evaluate the QUBO energy for a given binary vector."""
        energy = 0.0
        for (i, j), w in Q.items():
            if i == j:
                energy += w * x[i]
            else:
                energy += w * x[i] * x[j]
        return energy

    def _decode_solution(self, x):
        """
        Decode binary vector to a route.
        x[city * n + position] = 1 means city is at that position.
        """
        n     = self.n
        route = []

        for position in range(n):
            for city in range(n):
                if x[city * n + position] == 1:
                    route.append(city)
                    break

        return route

    def _decode_dict_solution(self, sample):
        """Decode D-Wave dict sample to route."""
        n     = self.n
        route = []

        for position in range(n):
            for city in range(n):
                if sample.get(city * n + position, 0) == 1:
                    route.append(city)
                    break

        return route

    def _is_valid_route(self, route):
        """Check if route visits all cities exactly once."""
        n = self.n
        return (
            len(route) == n and
            len(set(route)) == n and
            all(0 <= c < n for c in route)
        )

    def _calculate_distance(self, route):
        """Calculate total route distance."""
        total = 0
        n     = len(route)
        for i in range(n):
            total += self.distance_matrix[route[i]][route[(i + 1) % n]]
        return total

    def _print_distance_matrix(self):
        """Print the distance matrix nicely."""
        print("  Distance Matrix:")
        for i, row in enumerate(self.distance_matrix):
            print(f"    City {i}: {[f'{v:.0f}' for v in row]}")