# main.py
"""
Quantum Path Optimization for Logistics
=========================================
Interactive Edition:
  - Click on the map to place cities
  - Press ENTER or click "Run Optimization" to solve
  - All quantum solvers run automatically
  - Results displayed as graphs

Tools used: Qiskit, PennyLane, Cirq, QuTiP, Amazon Braket
"""

import os
import sys
import numpy as np
import time
import json
import warnings
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.widgets import Button
import networkx as nx

warnings.filterwarnings('ignore')

# Create output directories
os.makedirs("results/figures", exist_ok=True)
os.makedirs("results/data", exist_ok=True)


# ================================================================== #
#  PHASE 1 — INTERACTIVE CITY PLACEMENT
# ================================================================== #

class InteractiveCityPlacer:
    """
    Interactive map where you click to place cities.
    After placing cities, press ENTER or click RUN to proceed
    to quantum optimization.
    """

    def __init__(self):
        self.cities         = []
        self.city_names     = []
        self.city_count     = 0
        self.finished       = False
        self.distance_matrix = None

        # Colors for cities
        self.colors = [
            '#E74C3C', '#3498DB', '#2ECC71', '#F39C12',
            '#9B59B6', '#1ABC9C', '#E67E22', '#34495E',
            '#FF6B6B', '#4ECDC4'
        ]

        # Setup figure
        self.fig, self.ax = plt.subplots(figsize=(12, 9))
        self.fig.patch.set_facecolor('#1a1a2e')
        self.ax.set_facecolor('#16213e')

        # Axis setup
        self.ax.set_xlim(0, 100)
        self.ax.set_ylim(0, 100)
        self.ax.set_aspect('equal')
        self.ax.grid(True, alpha=0.2, color='white', linestyle='--')
        self.ax.tick_params(colors='white')
        for spine in self.ax.spines.values():
            spine.set_edgecolor('white')

        # Title
        self.fig.suptitle(
            '🚚 Quantum Logistics Path Optimizer',
            fontsize=20, color='white', fontweight='bold', y=0.98
        )
        self.ax.set_title(
            '🖱️ Left Click = Add City  |  Right Click = Remove  |  '
            'ENTER = Run Optimization',
            fontsize=10, color='#aaaaaa', pad=10
        )
        self.ax.set_xlabel('X Coordinate (km)', color='white', fontsize=11)
        self.ax.set_ylabel('Y Coordinate (km)', color='white', fontsize=11)

        # Info text
        self.info_text = self.ax.text(
            1, 97,
            '📍 Click anywhere to place your first city!\n'
            '   (Minimum 3 cities, Maximum 6 cities)',
            fontsize=11, color='#00ff88',
            verticalalignment='top',
            bbox=dict(
                boxstyle='round', facecolor='#0f3460',
                alpha=0.8, edgecolor='#00ff88'
            )
        )

        # Distance display
        self.dist_text = self.ax.text(
            99, 97, '',
            fontsize=9, color='#ffaa00',
            verticalalignment='top', horizontalalignment='right',
            bbox=dict(
                boxstyle='round', facecolor='#0f3460',
                alpha=0.7, edgecolor='#ffaa00'
            )
        )

        # Buttons
        self._add_buttons()

        # Connect events
        self.fig.canvas.mpl_connect('button_press_event', self._on_click)
        self.fig.canvas.mpl_connect('key_press_event', self._on_key)

        # Drawing storage
        self.city_dots       = []
        self.city_labels     = []
        self.connection_lines = []

        plt.tight_layout(rect=[0, 0.08, 1, 0.96])

    def _add_buttons(self):
        """Add control buttons."""
        ax_run    = plt.axes([0.25, 0.01, 0.25, 0.05])
        ax_remove = plt.axes([0.55, 0.01, 0.20, 0.05])
        ax_reset  = plt.axes([0.78, 0.01, 0.15, 0.05])

        self.btn_run = Button(
            ax_run, '⚡ RUN OPTIMIZATION (Enter)',
            color='#27ae60', hovercolor='#2ecc71'
        )
        self.btn_remove = Button(
            ax_remove, '❌ Remove Last',
            color='#8e44ad', hovercolor='#9b59b6'
        )
        self.btn_reset = Button(
            ax_reset, '🔄 Reset',
            color='#c0392b', hovercolor='#e74c3c'
        )

        for btn in [self.btn_run, self.btn_remove, self.btn_reset]:
            btn.label.set_color('white')
            btn.label.set_fontsize(10)
            btn.label.set_fontweight('bold')

        self.btn_run.on_clicked(self._finish)
        self.btn_remove.on_clicked(self._remove_last)
        self.btn_reset.on_clicked(self._reset)

    # ------------------------------------------------------------------ #
    #  EVENT HANDLERS
    # ------------------------------------------------------------------ #

    def _on_click(self, event):
        """Handle mouse clicks on canvas."""
        if event.inaxes != self.ax:
            return
        if event.xdata is None or event.ydata is None:
            return

        if event.button == 1:
            self._add_city(event.xdata, event.ydata)
        elif event.button == 3:
            self._remove_last(None)

    def _on_key(self, event):
        """Handle keyboard input."""
        if event.key == 'enter':
            self._finish(None)
        elif event.key == 'r':
            self._reset(None)
        elif event.key == 'backspace':
            self._remove_last(None)

    # ------------------------------------------------------------------ #
    #  CITY MANAGEMENT
    # ------------------------------------------------------------------ #

    def _add_city(self, x, y):
        """Place a new city on the map."""
        if len(self.cities) >= 6:
            self._update_info(
                '⚠️ Maximum 6 cities! Remove one or press ENTER to run.',
                '#ff4444'
            )
            return

        idx   = len(self.cities)
        name  = f"City_{idx}"
        color = self.colors[idx % len(self.colors)]

        self.cities.append((x, y))
        self.city_names.append(name)

        # Draw city marker
        dot, = self.ax.plot(
            x, y, 'o',
            color=color, markersize=20,
            markeredgecolor='white', markeredgewidth=2.5,
            zorder=5
        )

        # City label
        label = self.ax.text(
            x, y + 4.5, f"📍 {name}",
            fontsize=9, color='white', ha='center',
            fontweight='bold', zorder=6,
            bbox=dict(
                boxstyle='round,pad=0.3',
                facecolor=color, alpha=0.85,
                edgecolor='white'
            )
        )

        # City number on the dot
        num_label = self.ax.text(
            x, y, str(idx),
            fontsize=10, color='white', ha='center', va='center',
            fontweight='bold', zorder=7
        )

        self.city_dots.append(dot)
        self.city_labels.append(label)
        self.city_labels.append(num_label)

        # Update connections and matrix
        self._draw_connections()
        self._update_distance_matrix()

        n = len(self.cities)
        msg = f'✅ {name} placed at ({x:.1f}, {y:.1f})  |  Total: {n}\n'
        if n < 3:
            msg += f'   Add {3 - n} more cities to enable optimization'
        else:
            msg += '   Press ENTER or click RUN to start optimization!'

        self._update_info(msg, '#00ff88')
        self._update_distance_display()
        self.fig.canvas.draw()
        print(f"  ➕ {name} added at ({x:.1f}, {y:.1f})")

    def _remove_last(self, event):
        """Remove the last city."""
        if not self.cities:
            self._update_info('⚠️ No cities to remove!', '#ff4444')
            return

        removed = self.city_names[-1]
        self.cities.pop()
        self.city_names.pop()

        # Remove dot
        self.city_dots[-1].remove()
        self.city_dots.pop()

        # Remove labels (name + number)
        self.city_labels[-1].remove()
        self.city_labels.pop()
        self.city_labels[-1].remove()
        self.city_labels.pop()

        self._draw_connections()
        self._update_distance_matrix()
        self._update_info(
            f'🗑️ {removed} removed  |  Remaining: {len(self.cities)}',
            '#ffaa00'
        )
        self._update_distance_display()
        self.fig.canvas.draw()
        print(f"  ➖ {removed} removed")

    def _reset(self, event):
        """Clear everything."""
        for dot in self.city_dots:
            dot.remove()
        for label in self.city_labels:
            label.remove()
        for line in self.connection_lines:
            line.remove()

        self.cities.clear()
        self.city_names.clear()
        self.city_dots.clear()
        self.city_labels.clear()
        self.connection_lines.clear()
        self.distance_matrix = None
        self.city_count = 0

        self._update_info(
            '🔄 Map reset! Click to place cities.', '#00ff88'
        )
        self.dist_text.set_text('')
        self.fig.canvas.draw()
        print("  🔄 Map reset")

    # ------------------------------------------------------------------ #
    #  CONNECTIONS & DISTANCES
    # ------------------------------------------------------------------ #

    def _draw_connections(self):
        """Draw distance lines between all cities."""
        for line in self.connection_lines:
            line.remove()
        self.connection_lines.clear()

        n = len(self.cities)
        if n < 2:
            return

        for i in range(n):
            for j in range(i + 1, n):
                x1, y1 = self.cities[i]
                x2, y2 = self.cities[j]
                dist   = self._euclidean(self.cities[i], self.cities[j])

                line, = self.ax.plot(
                    [x1, x2], [y1, y2], '-',
                    color='#aaaaaa', alpha=0.3,
                    linewidth=1, zorder=2
                )
                self.connection_lines.append(line)

                mid_x = (x1 + x2) / 2
                mid_y = (y1 + y2) / 2
                label = self.ax.text(
                    mid_x, mid_y, f'{dist:.0f}',
                    fontsize=7, color='#cccccc',
                    ha='center', va='center', zorder=4,
                    bbox=dict(
                        facecolor='#1a1a2e', alpha=0.6,
                        edgecolor='none', boxstyle='round,pad=0.1'
                    )
                )
                self.connection_lines.append(label)

    def _euclidean(self, a, b):
        return np.sqrt((a[0] - b[0])**2 + (a[1] - b[1])**2)

    def _update_distance_matrix(self):
        n = len(self.cities)
        self.distance_matrix = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                if i != j:
                    self.distance_matrix[i][j] = self._euclidean(
                        self.cities[i], self.cities[j]
                    )

    # ------------------------------------------------------------------ #
    #  DISPLAY HELPERS
    # ------------------------------------------------------------------ #

    def _update_info(self, msg, color='#00ff88'):
        self.info_text.set_text(msg)
        self.info_text.set_color(color)
        self.info_text.get_bbox_patch().set_edgecolor(color)

    def _update_distance_display(self):
        n = len(self.cities)
        if n < 2:
            self.dist_text.set_text('')
            return

        avg = np.mean([
            self.distance_matrix[i][j]
            for i in range(n) for j in range(i + 1, n)
        ])
        self.dist_text.set_text(
            f'Cities: {n}  |  Avg Dist: {avg:.1f}'
        )

    # ------------------------------------------------------------------ #
    #  FINISH — closes map and returns data
    # ------------------------------------------------------------------ #

    def _finish(self, event):
        """Close the map and proceed to optimization."""
        if len(self.cities) < 3:
            self._update_info(
                f'⚠️ Need at least 3 cities! '
                f'Currently: {len(self.cities)}',
                '#ff4444'
            )
            self.fig.canvas.draw()
            return

        self.finished = True

        # Save map screenshot
        self.fig.savefig(
            'results/figures/city_placement.png',
            dpi=150, bbox_inches='tight',
            facecolor=self.fig.get_facecolor()
        )

        plt.close(self.fig)
        print("\n  ✅ City placement complete! Starting optimization...\n")

    def get_data(self):
        """Return the city data for optimization."""
        return {
            'cities'         : self.cities,
            'city_names'     : self.city_names,
            'distance_matrix': self.distance_matrix,
            'num_cities'     : len(self.cities)
        }

    def run(self):
        """Show the interactive map and wait for user."""
        print("=" * 60)
        print("   QUANTUM LOGISTICS PATH OPTIMIZER")
        print("   Interactive City Placement")
        print("=" * 60)
        print("  🖱️  Left Click  → Place a city")
        print("  🖱️  Right Click → Remove last city")
        print("  ⌨️  ENTER       → Start optimization")
        print("  ⌨️  R           → Reset")
        print("  ⌨️  Backspace   → Remove last")
        print("=" * 60)
        plt.show()


# ================================================================== #
#  PHASE 2 — RUN ALL QUANTUM SOLVERS
# ================================================================== #

def run_optimization(city_data):
    """Run all quantum and classical solvers."""

    cities          = city_data['cities']
    city_names      = city_data['city_names']
    distance_matrix = city_data['distance_matrix']
    n               = city_data['num_cities']

    print("=" * 60)
    print("   QUANTUM PATH OPTIMIZATION FOR LOGISTICS")
    print("   Interdisciplinary Quantum Computing Project")
    print("=" * 60)

    # ===== STEP 1: Display Network =====
    print(f"\n[1] Logistics Network: {n} cities")
    print(f"  Cities: {city_names}")
    print(f"  Distance Matrix:")
    print(np.round(distance_matrix, 1))

    # Visualize network
    from utils.graph_utils import LogisticsGraph
    graph = LogisticsGraph(num_cities=n)
    graph.from_custom_matrix(
        distance_matrix.tolist(), city_names
    )
    graph.visualize(title="Logistics Network")

    results = {}

    # ===== STEP 2: Classical Brute Force =====
    print("\n[2] Classical Brute Force Solution...")
    from classical.brute_force import ClassicalTSPSolver
    classical = ClassicalTSPSolver(distance_matrix.tolist())

    bf = classical.brute_force()
    route_named = [city_names[i] for i in bf['route']]
    print(f"  Best Route: {bf['route']} → {route_named}")
    print(f"  Distance:   {bf['distance']:.1f}")
    print(f"  Time:       {bf['time']:.4f}s")
    results['Brute Force'] = bf

    greedy = classical.greedy_nearest_neighbor()
    print(f"\n  Greedy Route: {greedy['route']}")
    print(f"  Distance:     {greedy['distance']:.1f}")
    results['Greedy'] = greedy

    # ===== STEP 3: QAOA (Qiskit) =====
    print("\n[3] QAOA Solution (Qiskit)...")
    try:
        from quantum_solvers.qaoa_qiskit import QAOATSPSolver
        qaoa = QAOATSPSolver(distance_matrix.tolist())
        qaoa_result = qaoa.solve(reps=1, max_iter=100)
        print(f"  Route:    {qaoa_result['route']}")
        print(f"  Distance: {qaoa_result['distance']}")
        print(f"  Time:     {qaoa_result['time']:.4f}s")
        results['QAOA'] = qaoa_result
    except Exception as e:
        print(f"  QAOA failed: {e}")

    # ===== STEP 4: VQE (PennyLane) =====
    print("\n[4] VQE Solution (PennyLane)...")
    if n <= 10:
        try:
            from quantum_solvers.vqe_pennylane import VQETSPSolver
            vqe = VQETSPSolver(distance_matrix.tolist())
            vqe_result = vqe.solve(
                num_layers=2, max_iter=100, step_size=0.05
            )
            print(f"  Route:    {vqe_result['route']}")
            print(f"  Distance: {vqe_result['distance']}")
            print(f"  Time:     {vqe_result['time']:.4f}s")
            results['VQE'] = vqe_result

            # Plot convergence
            if 'energy_history' in vqe_result:
                from utils.visualization import ResultVisualizer
                ResultVisualizer.plot_convergence(
                    vqe_result['energy_history'],
                    title="VQE Energy Convergence"
                )
        except Exception as e:
            print(f"  VQE failed: {e}")
    else:
        print(f"  Skipping VQE: {n} cities too large "
              f"(needs {n*n} qubits)")

    # ===== STEP 5: Grover's Search (Cirq) =====
    print("\n[5] Grover's Search (Cirq)...")
    try:
        from quantum_solvers.grover_cirq import GroverTSPSolver
        grover = GroverTSPSolver(distance_matrix.tolist())
        grover_result = grover.solve()
        print(f"  Route:    {grover_result['route']}")
        print(f"  Distance: {grover_result['distance']}")
        print(f"  Time:     {grover_result['time']:.4f}s")
        results["Grover's"] = grover_result
    except Exception as e:
        print(f"  Grover's failed: {e}")

    # ===== STEP 6: Quantum Annealing (Braket) =====
    print("\n[6] Quantum Annealing (Braket/Simulated)...")
    try:
        from quantum_solvers.annealing_braket import BraketAnnealingSolver
        annealing = BraketAnnealingSolver(distance_matrix.tolist())
        ann_result = annealing.solve_simulated_annealing(
            num_reads=500, num_sweeps=500
        )
        print(f"  Route:    {ann_result['route']}")
        print(f"  Distance: {ann_result['distance']}")
        print(f"  Time:     {ann_result['time']:.4f}s")
        results['Annealing'] = ann_result
    except Exception as e:
        print(f"  Annealing failed: {e}")

    # ===== STEP 7: QuTiP Simulation =====
    print("\n[7] Quantum Annealing Simulation (QuTiP)...")
    try:
        from simulation.dynamics_qutip import QuantumAnnealingSimulator
        small = distance_matrix[:2, :2].tolist() if n > 2 else distance_matrix.tolist()
        sim = QuantumAnnealingSimulator(small)
        sim_result = sim.simulate_annealing(T=10.0, num_steps=100)
        print("  QuTiP simulation complete.")
    except Exception as e:
        print(f"  QuTiP simulation failed: {e}")

    # ===== STEP 8: Comparison =====
    print("\n[8] Generating comparison visualizations...")
    from utils.visualization import ResultVisualizer

    valid_results = {
        k: v for k, v in results.items()
        if v.get('distance', float('inf')) < float('inf')
    }

    if valid_results:
        ResultVisualizer.compare_methods(valid_results)
        ResultVisualizer.plot_route_comparison(graph, valid_results)

    # ===== STEP 9: Draw Best Route on Original Map =====
    print("\n[9] Drawing optimal route on map...")
    draw_final_map(city_data, results)

    # ===== STEP 10: Summary =====
    print("\n" + "=" * 70)
    print("   RESULTS SUMMARY")
    print("=" * 70)
    print(f"{'Method':<25} {'Route':<25} {'Distance':<12} {'Time (s)':<10}")
    print("-" * 70)

    for method, result in results.items():
        route_str = str(result.get('route', 'N/A'))[:23]
        dist      = result.get('distance', float('inf'))
        t         = result.get('time', 0)
        print(f"{method:<25} {route_str:<25} {dist:<12.1f} {t:<10.4f}")

    optimal = bf['distance']
    print("-" * 70)
    print(f"Optimal Distance: {optimal:.1f}")
    print(f"Optimal Route:    {bf['route']} → "
          f"{[city_names[i] for i in bf['route']]}")

    # Save results
    save = {}
    for method, res in results.items():
        save[method] = {
            'route'   : res.get('route'),
            'distance': float(res.get('distance', 0)),
            'time'    : float(res.get('time', 0)),
        }

    save['city_data'] = {
        'names'          : city_names,
        'coordinates'    : [(float(c[0]), float(c[1])) for c in cities],
        'distance_matrix': distance_matrix.tolist()
    }

    with open('results/data/results.json', 'w') as f:
        json.dump(save, f, indent=2, default=str)

    print("\nResults saved to results/data/results.json")
    print("Figures saved to results/figures/")
    print("\n✅ Project Complete!")


# ================================================================== #
#  PHASE 3 — DRAW FINAL MAP WITH OPTIMAL ROUTE
# ================================================================== #

def draw_final_map(city_data, results):
    """Draw the city map with the optimal route highlighted."""

    cities     = city_data['cities']
    city_names = city_data['city_names']
    n          = len(cities)

    # Find best result
    best_method   = None
    best_distance = float('inf')
    best_route    = None

    for method, res in results.items():
        dist = res.get('distance', float('inf'))
        if dist < best_distance and res.get('route') is not None:
            best_distance = dist
            best_route    = res['route']
            best_method   = method

    if best_route is None:
        print("  No valid route found to draw.")
        return

    # Create figure
    fig, ax = plt.subplots(figsize=(12, 9))
    fig.patch.set_facecolor('#1a1a2e')
    ax.set_facecolor('#16213e')

    ax.set_xlim(-5, 105)
    ax.set_ylim(-5, 105)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.15, color='white', linestyle='--')
    ax.tick_params(colors='white')
    for spine in ax.spines.values():
        spine.set_edgecolor('white')

    fig.suptitle(
        f'🏆 Optimal Route — {best_method} (Distance: {best_distance:.1f})',
        fontsize=16, color='#00ff88', fontweight='bold'
    )

    colors = [
        '#E74C3C', '#3498DB', '#2ECC71', '#F39C12',
        '#9B59B6', '#1ABC9C', '#E67E22', '#34495E'
    ]

    # Draw all connections (faded)
    for i in range(n):
        for j in range(i + 1, n):
            ax.plot(
                [cities[i][0], cities[j][0]],
                [cities[i][1], cities[j][1]],
                '-', color='#444444', alpha=0.2, linewidth=0.5
            )

    # Draw optimal route (bright green with arrows)
    for i in range(len(best_route)):
        a = best_route[i]
        b = best_route[(i + 1) % len(best_route)]

        ax.annotate(
            '',
            xy=(cities[b][0], cities[b][1]),
            xytext=(cities[a][0], cities[a][1]),
            arrowprops=dict(
                arrowstyle='->', color='#00ff00',
                lw=3, connectionstyle='arc3,rad=0.05'
            ),
            zorder=3
        )

        # Step number on path
        mid_x = (cities[a][0] + cities[b][0]) / 2
        mid_y = (cities[a][1] + cities[b][1]) / 2
        ax.text(
            mid_x, mid_y, f'Step {i+1}',
            fontsize=8, color='#00ff00', ha='center',
            fontweight='bold', zorder=5,
            bbox=dict(
                facecolor='#0f3460', alpha=0.7,
                edgecolor='#00ff00', boxstyle='round,pad=0.2'
            )
        )

    # Draw cities
    for i in range(n):
        x, y  = cities[i]
        color = colors[i % len(colors)]

        # City dot
        ax.plot(
            x, y, 'o', color=color,
            markersize=22, markeredgecolor='white',
            markeredgewidth=2.5, zorder=6
        )

        # City number on dot
        ax.text(
            x, y, str(i), fontsize=11,
            color='white', ha='center', va='center',
            fontweight='bold', zorder=7
        )

        # City name label
        ax.text(
            x, y + 5, f'📍 {city_names[i]}',
            fontsize=9, color='white', ha='center',
            fontweight='bold', zorder=6,
            bbox=dict(
                boxstyle='round,pad=0.3', facecolor=color,
                alpha=0.85, edgecolor='white'
            )
        )

    # Route info box
    route_str = ' → '.join(
        [city_names[i] for i in best_route]
    ) + f' → {city_names[best_route[0]]}'

    info_text = (
        f'🏆 Method:   {best_method}\n'
        f'📏 Distance: {best_distance:.1f}\n'
        f'🛣️ Route:    {route_str}'
    )

    ax.text(
        50, -2, info_text,
        fontsize=10, color='white', ha='center',
        va='top', fontweight='bold',
        bbox=dict(
            boxstyle='round,pad=0.5', facecolor='#0f3460',
            alpha=0.9, edgecolor='#00ff88', linewidth=2
        ),
        zorder=10
    )

    plt.tight_layout()
    fig.savefig(
        'results/figures/optimal_route_map.png',
        dpi=150, bbox_inches='tight',
        facecolor=fig.get_facecolor()
    )
    plt.show()


# ================================================================== #
#  MAIN — ENTRY POINT
# ================================================================== #

if __name__ == "__main__":
    print("\n🚀 Starting Quantum Logistics Path Optimizer...\n")

    # PHASE 1: Interactive city placement
    placer = InteractiveCityPlacer()
    placer.run()

    # Check if user placed cities
    city_data = placer.get_data()

    if city_data['num_cities'] < 3:
        print("\n⚠️ Not enough cities placed!")
        print("  You need at least 3 cities.")
        print("  Run again: python main.py")
        sys.exit(1)

    # PHASE 2: Run optimization
    run_optimization(city_data)