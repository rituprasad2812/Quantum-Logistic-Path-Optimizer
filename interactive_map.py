# interactive_map.py
"""
Interactive Logistics Map
==========================
- Left Click  : Add a city
- Right Click : Remove the last city
- Press ENTER : Run quantum optimization with your cities
- Press R     : Reset the map
- Press S     : Save your map
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.widgets import Button
import numpy as np
import json
import os


class InteractiveLogisticsMap:
    def __init__(self):
        self.cities = []          # List of (x, y) coordinates
        self.city_names = []      # List of city names
        self.city_count = 0

        # Colors for cities
        self.colors = [
            '#E74C3C', '#3498DB', '#2ECC71', '#F39C12',
            '#9B59B6', '#1ABC9C', '#E67E22', '#34495E',
            '#FF6B6B', '#4ECDC4'
        ]

        # Setup the figure
        self.fig, self.ax = plt.subplots(figsize=(12, 9))
        self.fig.patch.set_facecolor('#1a1a2e')
        self.ax.set_facecolor('#16213e')

        # Set axis limits
        self.ax.set_xlim(0, 100)
        self.ax.set_ylim(0, 100)
        self.ax.set_aspect('equal')

        # Grid
        self.ax.grid(True, alpha=0.2, color='white', linestyle='--')
        self.ax.tick_params(colors='white')
        for spine in self.ax.spines.values():
            spine.set_edgecolor('white')

        # Title and instructions
        self.fig.suptitle(
            'Interactive Logistics Map',
            fontsize=18, color='white', fontweight='bold', y=0.98
        )
        self.ax.set_title(
            '🖱️ Left Click = Add City  |  Right Click = Remove City  |  '
            'Press ENTER = Optimize  |  Press R = Reset',
            fontsize=10, color='#aaaaaa', pad=10
        )
        self.ax.set_xlabel('X Coordinate', color='white', fontsize=11)
        self.ax.set_ylabel('Y Coordinate', color='white', fontsize=11)

        # Info text box
        self.info_text = self.ax.text(
            1, 97,
            'Click anywhere to place your first city!',
            fontsize=11, color='#00ff88',
            verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='#0f3460', alpha=0.8,
                     edgecolor='#00ff88')
        )

        # Distance info text
        self.dist_text = self.ax.text(
            50, 97, '',
            fontsize=9, color='#ffaa00',
            verticalalignment='top', horizontalalignment='center',
            bbox=dict(boxstyle='round', facecolor='#0f3460', alpha=0.7,
                     edgecolor='#ffaa00')
        )

        # Add buttons at the bottom
        self._add_buttons()

        # Connect events
        self.fig.canvas.mpl_connect('button_press_event', self._on_click)
        self.fig.canvas.mpl_connect('key_press_event', self._on_key_press)

        # Storage
        self.city_dots = []
        self.city_labels = []
        self.connection_lines = []
        self.distance_matrix = []

        plt.tight_layout(rect=[0, 0.08, 1, 0.96])
        print("=" * 55)
        print("  INTERACTIVE LOGISTICS MAP")
        print("=" * 55)
        print("  Left Click  → Add a city")
        print("  Right Click → Remove last city")
        print("  ENTER       → Run optimization")
        print("  R           → Reset everything")
        print("  S           → Save city layout")
        print("=" * 55)

    def _add_buttons(self):
        """Add interactive buttons at the bottom."""

        # Button positions [left, bottom, width, height]
        ax_reset  = plt.axes([0.10, 0.01, 0.15, 0.05])
        ax_run    = plt.axes([0.30, 0.01, 0.20, 0.05])
        ax_save   = plt.axes([0.55, 0.01, 0.15, 0.05])
        ax_remove = plt.axes([0.75, 0.01, 0.15, 0.05])

        self.btn_reset  = Button(ax_reset,  '🔄 Reset',
                                  color='#c0392b', hovercolor='#e74c3c')
        self.btn_run    = Button(ax_run,    '⚡ Run Optimization',
                                  color='#27ae60', hovercolor='#2ecc71')
        self.btn_save   = Button(ax_save,   '💾 Save Map',
                                  color='#2980b9', hovercolor='#3498db')
        self.btn_remove = Button(ax_remove, '❌ Remove Last',
                                  color='#8e44ad', hovercolor='#9b59b6')

        # Style button text
        for btn in [self.btn_reset, self.btn_run,
                    self.btn_save, self.btn_remove]:
            btn.label.set_color('white')
            btn.label.set_fontsize(10)
            btn.label.set_fontweight('bold')

        # Connect buttons
        self.btn_reset.on_clicked(self._reset)
        self.btn_run.on_clicked(self._run_optimization)
        self.btn_save.on_clicked(self._save_map)
        self.btn_remove.on_clicked(self._remove_last_city)

    # ------------------------------------------------------------------ #
    #  EVENT HANDLERS
    # ------------------------------------------------------------------ #

    def _on_click(self, event):
        """Handle mouse click on the canvas."""
        # Ignore clicks on buttons
        if event.inaxes != self.ax:
            return
        if event.xdata is None or event.ydata is None:
            return

        if event.button == 1:          # Left click → add city
            self._add_city(event.xdata, event.ydata)
        elif event.button == 3:        # Right click → remove last city
            self._remove_last_city(None)

    def _on_key_press(self, event):
        """Handle keyboard shortcuts."""
        if event.key == 'enter':
            self._run_optimization(None)
        elif event.key == 'r':
            self._reset(None)
        elif event.key == 's':
            self._save_map(None)
        elif event.key == 'backspace':
            self._remove_last_city(None)

    # ------------------------------------------------------------------ #
    #  CITY MANAGEMENT
    # ------------------------------------------------------------------ #

    def _add_city(self, x, y):
        """Add a new city at (x, y)."""
        if len(self.cities) >= 10:
            self._update_info(
                '⚠️ Maximum 10 cities reached! Remove one first.',
                color='#ff4444'
            )
            return

        self.city_count += 1
        city_idx  = len(self.cities)
        city_name = f"City_{city_idx}"
        color     = self.colors[city_idx % len(self.colors)]

        self.cities.append((x, y))
        self.city_names.append(city_name)

        # Draw city dot
        dot, = self.ax.plot(
            x, y, 'o',
            color=color,
            markersize=18,
            markeredgecolor='white',
            markeredgewidth=2,
            zorder=5,
            picker=True
        )

        # City label
        label = self.ax.text(
            x, y + 4,
            f"📍 {city_name}",
            fontsize=9,
            color='white',
            ha='center',
            fontweight='bold',
            zorder=6,
            bbox=dict(
                boxstyle='round,pad=0.3',
                facecolor=color,
                alpha=0.85,
                edgecolor='white'
            )
        )

        self.city_dots.append(dot)
        self.city_labels.append(label)

        # Draw connections to all existing cities
        self._draw_connections()

        # Update distance matrix
        self._update_distance_matrix()

        # Update info
        n = len(self.cities)
        self._update_info(
            f'✅ {city_name} added at ({x:.1f}, {y:.1f})  '
            f'|  Total cities: {n}',
            color='#00ff88'
        )
        self._update_distance_display()

        self.fig.canvas.draw()
        print(f"  ➕ {city_name} added at ({x:.1f}, {y:.1f})")

    def _remove_last_city(self, event):
        """Remove the most recently added city."""
        if not self.cities:
            self._update_info('⚠️ No cities to remove!', color='#ff4444')
            return

        removed_name = self.city_names[-1]

        # Remove from lists
        self.cities.pop()
        self.city_names.pop()

        # Remove dot and label from plot
        self.city_dots[-1].remove()
        self.city_labels[-1].remove()
        self.city_dots.pop()
        self.city_labels.pop()

        # Redraw connections
        self._draw_connections()
        self._update_distance_matrix()
        self._update_info(
            f'🗑️ {removed_name} removed  |  '
            f'Cities remaining: {len(self.cities)}',
            color='#ffaa00'
        )
        self._update_distance_display()

        self.fig.canvas.draw()
        print(f"  ➖ {removed_name} removed")

    def _reset(self, event):
        """Clear all cities."""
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
        self.distance_matrix = []
        self.city_count = 0

        self._update_info(
            '🔄 Map reset! Click to add new cities.',
            color='#00ff88'
        )
        self.dist_text.set_text('')
        self.fig.canvas.draw()
        print("  🔄 Map reset.")

    # ------------------------------------------------------------------ #
    #  CONNECTIONS & DISTANCE MATRIX
    # ------------------------------------------------------------------ #

    def _draw_connections(self):
        """Draw lines between all cities."""
        # Remove old lines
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

                dist = self._euclidean(self.cities[i], self.cities[j])

                # Draw line
                line, = self.ax.plot(
                    [x1, x2], [y1, y2],
                    '-', color='#aaaaaa',
                    alpha=0.4, linewidth=1.2, zorder=2
                )
                self.connection_lines.append(line)

                # Distance label on line
                mid_x = (x1 + x2) / 2
                mid_y = (y1 + y2) / 2
                dist_label = self.ax.text(
                    mid_x, mid_y,
                    f'{dist:.0f}',
                    fontsize=7, color='#cccccc',
                    ha='center', va='center', zorder=4,
                    bbox=dict(
                        facecolor='#1a1a2e',
                        alpha=0.6,
                        edgecolor='none',
                        boxstyle='round,pad=0.1'
                    )
                )
                self.connection_lines.append(dist_label)

    def _euclidean(self, city_a, city_b):
        """Calculate Euclidean distance between two cities."""
        return np.sqrt(
            (city_a[0] - city_b[0])**2 +
            (city_a[1] - city_b[1])**2
        )

    def _update_distance_matrix(self):
        """Rebuild the distance matrix from current cities."""
        n = len(self.cities)
        self.distance_matrix = np.zeros((n, n))

        for i in range(n):
            for j in range(n):
                if i != j:
                    self.distance_matrix[i][j] = self._euclidean(
                        self.cities[i], self.cities[j]
                    )

    # ------------------------------------------------------------------ #
    #  INFO DISPLAY
    # ------------------------------------------------------------------ #

    def _update_info(self, message, color='#00ff88'):
        """Update the info text box."""
        self.info_text.set_text(message)
        self.info_text.set_color(color)
        self.info_text.get_bbox_patch().set_edgecolor(color)

    def _update_distance_display(self):
        """Show a summary of the distance matrix."""
        n = len(self.cities)
        if n < 2:
            self.dist_text.set_text('')
            return

        total_pairs = n * (n - 1) // 2
        avg_dist = np.mean([
            self.distance_matrix[i][j]
            for i in range(n) for j in range(i+1, n)
        ])

        self.dist_text.set_text(
            f'Cities: {n}  |  Pairs: {total_pairs}  |  '
            f'Avg Distance: {avg_dist:.1f}'
        )

    # ------------------------------------------------------------------ #
    #  SAVE
    # ------------------------------------------------------------------ #

    def _save_map(self, event):
        """Save city coordinates and distance matrix to files."""
        if not self.cities:
            self._update_info('⚠️ No cities to save!', color='#ff4444')
            return

        os.makedirs('results/data', exist_ok=True)
        os.makedirs('results/figures', exist_ok=True)

        # Save JSON
        data = {
            'cities': [
                {
                    'name': self.city_names[i],
                    'x': float(self.cities[i][0]),
                    'y': float(self.cities[i][1])
                }
                for i in range(len(self.cities))
            ],
            'distance_matrix': self.distance_matrix.tolist(),
            'num_cities': len(self.cities)
        }

        with open('results/data/custom_map.json', 'w') as f:
            json.dump(data, f, indent=2)

        # Save figure
        self.fig.savefig(
            'results/figures/interactive_map.png',
            dpi=150, bbox_inches='tight',
            facecolor=self.fig.get_facecolor()
        )

        self._update_info(
            '💾 Map saved to results/data/custom_map.json',
            color='#00ff88'
        )
        print("  💾 Map saved!")
        print(f"  Distance Matrix:\n{np.round(self.distance_matrix, 1)}")

    # ------------------------------------------------------------------ #
    #  OPTIMIZATION
    # ------------------------------------------------------------------ #

    def _run_optimization(self, event):
        """Run optimization with the current city layout."""
        n = len(self.cities)

        if n < 3:
            self._update_info(
                '⚠️ Add at least 3 cities to run optimization!',
                color='#ff4444'
            )
            print("  ⚠️ Need at least 3 cities!")
            return

        if n > 5:
            self._update_info(
                f'⚠️ {n} cities is large for quantum simulation. '
                f'Using classical solver. Best: 3-5 cities for quantum.',
                color='#ffaa00'
            )

        # Save first
        self._save_map(None)

        self._update_info(
            f'⚡ Running optimization for {n} cities... '
            f'Check terminal!',
            color='#ffaa00'
        )
        self.fig.canvas.draw()

        print("\n" + "=" * 55)
        print(f"  RUNNING OPTIMIZATION FOR {n} CITIES")
        print("=" * 55)
        print(f"  City Coordinates:")
        for i, (name, coords) in enumerate(
                zip(self.city_names, self.cities)):
            print(f"    {name}: ({coords[0]:.1f}, {coords[1]:.1f})")

        print(f"\n  Distance Matrix:")
        print(np.round(self.distance_matrix, 1))

        # Run the actual optimizer
        self._run_solvers()

    def _run_solvers(self):
        """Run all solvers with the current distance matrix."""
        from classical.brute_force import ClassicalTSPSolver

        dm = self.distance_matrix.tolist()
        n  = len(self.cities)

        results = {}

        # --- Classical ---
        print("\n  [1] Classical Brute Force...")
        try:
            solver = ClassicalTSPSolver(dm)
            result = solver.brute_force()
            results['Brute Force'] = result
            route_named = [self.city_names[r] for r in result['route']]
            print(f"      Route:    {route_named}")
            print(f"      Distance: {result['distance']:.1f}")
        except Exception as e:
            print(f"      Error: {e}")

        # --- QAOA ---
        if n <= 5:
            print("\n  [2] QAOA (Qiskit)...")
            try:
                from quantum_solvers.qaoa_qiskit import QAOATSPSolver
                solver = QAOATSPSolver(dm)
                result = solver.solve(reps=1, max_iter=100)
                results['QAOA'] = result
                print(f"      Distance: {result['distance']:.1f}")
            except Exception as e:
                print(f"      Error: {e}")

        # --- VQE ---
        if n <= 4:
            print("\n  [3] VQE (PennyLane)...")
            try:
                from quantum_solvers.vqe_pennylane import VQETSPSolver
                solver = VQETSPSolver(dm)
                result = solver.solve(num_layers=1, max_iter=80)
                results['VQE'] = result
                print(f"      Distance: {result['distance']:.1f}")
            except Exception as e:
                print(f"      Error: {e}")

        # --- Grover ---
        if n <= 5:
            print("\n  [4] Grover's Search (Cirq)...")
            try:
                from quantum_solvers.grover_cirq import GroverTSPSolver
                solver = GroverTSPSolver(dm)
                result = solver.solve()
                results["Grover's"] = result
                print(f"      Distance: {result['distance']:.1f}")
            except Exception as e:
                print(f"      Error: {e}")

        # --- Annealing ---
        print("\n  [5] Simulated Annealing (Braket)...")
        try:
            from quantum_solvers.annealing_braket import BraketAnnealingSolver
            solver = BraketAnnealingSolver(dm)
            result = solver.solve_simulated_annealing(
                num_reads=300, num_sweeps=500
            )
            results['Annealing'] = result
            print(f"      Distance: {result['distance']:.1f}")
        except Exception as e:
            print(f"      Error: {e}")

        # --- Print Summary ---
        print("\n" + "=" * 55)
        print("  RESULTS SUMMARY")
        print("=" * 55)
        print(f"  {'Method':<20} {'Distance':<12} {'Time':>8}")
        print("  " + "-" * 42)
        for method, res in results.items():
            d = res.get('distance', float('inf'))
            t = res.get('time', 0)
            print(f"  {method:<20} {d:<12.1f} {t:>7.3f}s")

        # Draw optimal route on map
        if results:
            best_method = min(
                results,
                key=lambda m: results[m].get('distance', float('inf'))
            )
            best_result = results[best_method]
            if best_result.get('route'):
                self._draw_optimal_route(
                    best_result['route'],
                    best_method,
                    best_result['distance']
                )

        # Save results
        os.makedirs('results/data', exist_ok=True)
        save = {}
        for method, res in results.items():
            save[method] = {
                'route': res.get('route'),
                'distance': float(res.get('distance', 0)),
                'time': float(res.get('time', 0))
            }
        with open('results/data/optimization_results.json', 'w') as f:
            json.dump(save, f, indent=2, default=str)

        print("  Results saved to results/data/optimization_results.json")

        self._update_info(
            f'✅ Optimization complete! '
            f'Best route drawn in green.',
            color='#00ff88'
        )
        self.fig.canvas.draw()

    def _draw_optimal_route(self, route, method, distance):
        """Draw the optimal route on the map in bright green."""
        print(f"\n  ✅ Drawing optimal route from {method}")

        for i in range(len(route)):
            city_a = self.cities[route[i]]
            city_b = self.cities[route[(i + 1) % len(route)]]

            line, = self.ax.plot(
                [city_a[0], city_b[0]],
                [city_a[1], city_b[1]],
                '-', color='#00ff00',
                linewidth=3.5,
                alpha=0.9,
                zorder=3
            )
            self.connection_lines.append(line)

            # Arrow to show direction
            self.ax.annotate(
                '',
                xy=(city_b[0], city_b[1]),
                xytext=(city_a[0], city_a[1]),
                arrowprops=dict(
                    arrowstyle='->',
                    color='#00ff00',
                    lw=2
                ),
                zorder=4
            )

        # Add legend
        self.ax.text(
            99, 2,
            f'🏆 Best: {method}\n   Distance: {distance:.1f}',
            fontsize=10, color='#00ff00',
            ha='right', va='bottom',
            bbox=dict(
                boxstyle='round',
                facecolor='#0f3460',
                alpha=0.9,
                edgecolor='#00ff00'
            ),
            zorder=7
        )

    def show(self):
        """Display the interactive map."""
        plt.show()


# ------------------------------------------------------------------ #
#  RUN
# ------------------------------------------------------------------ #
if __name__ == "__main__":
    print("\n🚀 Starting Interactive Logistics Map...")
    map_app = InteractiveLogisticsMap()
    map_app.show()