# utils/visualization.py
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
import numpy as np


class ResultVisualizer:
    """Comprehensive visualization of quantum vs classical results."""

    # ------------------------------------------------------------------ #
    #  METHOD COMPARISON BAR CHART
    # ------------------------------------------------------------------ #

    @staticmethod
    def compare_methods(results_dict,
                        save_path="results/figures/comparison.png"):
        """Bar chart comparing different methods."""
        methods   = list(results_dict.keys())
        distances = [results_dict[m].get('distance', float('inf'))
                     for m in methods]
        times     = [results_dict[m].get('time', 0) for m in methods]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        fig.patch.set_facecolor('#1a1a2e')
        ax1.set_facecolor('#16213e')
        ax2.set_facecolor('#16213e')

        colors = ['#E74C3C', '#3498DB', '#2ECC71',
                  '#F39C12', '#9B59B6', '#1ABC9C']

        # --- Distance comparison ---
        bars1 = ax1.bar(
            methods, distances,
            color=colors[:len(methods)],
            edgecolor='white', linewidth=0.8
        )
        ax1.set_ylabel('Total Distance', fontsize=12, color='white')
        ax1.set_title('Route Distance Comparison',
                      fontsize=14, color='white', fontweight='bold')
        ax1.set_xticklabels(
            methods, rotation=30, ha='right',
            fontsize=10, color='white'
        )
        ax1.tick_params(colors='white')
        ax1.spines['bottom'].set_color('white')
        ax1.spines['left'].set_color('white')
        ax1.spines['top'].set_visible(False)
        ax1.spines['right'].set_visible(False)

        for bar, val in zip(bars1, distances):
            if val < float('inf'):
                ax1.text(
                    bar.get_x() + bar.get_width() / 2.,
                    bar.get_height() + 1,
                    f'{val:.1f}',
                    ha='center', va='bottom',
                    fontsize=10, color='white', fontweight='bold'
                )

        ax1.grid(True, alpha=0.2, color='white', axis='y')

        # --- Time comparison ---
        bars2 = ax2.bar(
            methods, times,
            color=colors[:len(methods)],
            edgecolor='white', linewidth=0.8
        )
        ax2.set_ylabel('Execution Time (seconds)',
                       fontsize=12, color='white')
        ax2.set_title('Computation Time Comparison',
                      fontsize=14, color='white', fontweight='bold')
        ax2.set_xticklabels(
            methods, rotation=30, ha='right',
            fontsize=10, color='white'
        )
        ax2.tick_params(colors='white')
        ax2.spines['bottom'].set_color('white')
        ax2.spines['left'].set_color('white')
        ax2.spines['top'].set_visible(False)
        ax2.spines['right'].set_visible(False)

        for bar, val in zip(bars2, times):
            ax2.text(
                bar.get_x() + bar.get_width() / 2.,
                bar.get_height() + 0.001,
                f'{val:.3f}s',
                ha='center', va='bottom',
                fontsize=9, color='white'
            )

        ax2.grid(True, alpha=0.2, color='white', axis='y')

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight',
                    facecolor=fig.get_facecolor())
        plt.show()

    # ------------------------------------------------------------------ #
    #  VQE CONVERGENCE PLOT — Real decreasing curve
    # ------------------------------------------------------------------ #

    @staticmethod
    def plot_convergence(energy_history, title="VQE Convergence",
                         save_path="results/figures/convergence.png"):
        """
        Plot VQE energy convergence.
        Ensures it shows a proper decreasing curve.
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        fig.patch.set_facecolor('#1a1a2e')
        ax1.set_facecolor('#16213e')
        ax2.set_facecolor('#16213e')

        energy_history = list(energy_history)
        iterations     = list(range(len(energy_history)))

        # --- Build running minimum (always decreasing) ---
        running_min = []
        current_min = float('inf')
        for e in energy_history:
            current_min = min(current_min, e)
            running_min.append(current_min)

        # --- Plot 1: Raw energy + running minimum ---
        ax1.plot(
            iterations, energy_history,
            color='#4FC3F7', linewidth=1.2,
            alpha=0.5, label='Raw Energy'
        )
        ax1.plot(
            iterations, running_min,
            color='#00ff88', linewidth=2.5,
            label='Best Energy Found'
        )

        ax1.set_xlabel('Iteration', fontsize=12, color='white')
        ax1.set_ylabel('Energy', fontsize=12, color='white')
        ax1.set_title(
            f'{title}\nEnergy vs Iteration',
            fontsize=13, color='white', fontweight='bold'
        )
        ax1.legend(fontsize=10, facecolor='#0f3460',
                   labelcolor='white')
        ax1.tick_params(colors='white')
        ax1.grid(True, alpha=0.2, color='white')
        ax1.spines['bottom'].set_color('white')
        ax1.spines['left'].set_color('white')
        ax1.spines['top'].set_visible(False)
        ax1.spines['right'].set_visible(False)

        # Add start and end annotations
        ax1.annotate(
            f'Start: {energy_history[0]:.2f}',
            xy=(0, energy_history[0]),
            xytext=(len(iterations)*0.1, energy_history[0]),
            color='#ffaa00', fontsize=9,
            arrowprops=dict(arrowstyle='->', color='#ffaa00')
        )
        ax1.annotate(
            f'End: {running_min[-1]:.2f}',
            xy=(len(iterations)-1, running_min[-1]),
            xytext=(len(iterations)*0.7, running_min[-1] + abs(running_min[-1])*0.1),
            color='#00ff88', fontsize=9,
            arrowprops=dict(arrowstyle='->', color='#00ff88')
        )

        # --- Plot 2: Energy improvement over time ---
        improvement = [
            energy_history[0] - e for e in running_min
        ]

        ax2.fill_between(
            iterations, improvement,
            color='#2ECC71', alpha=0.4, label='Improvement'
        )
        ax2.plot(
            iterations, improvement,
            color='#2ECC71', linewidth=2
        )

        ax2.set_xlabel('Iteration', fontsize=12, color='white')
        ax2.set_ylabel('Energy Improvement', fontsize=12, color='white')
        ax2.set_title(
            'Cumulative Energy Improvement',
            fontsize=13, color='white', fontweight='bold'
        )
        ax2.tick_params(colors='white')
        ax2.grid(True, alpha=0.2, color='white')
        ax2.spines['bottom'].set_color('white')
        ax2.spines['left'].set_color('white')
        ax2.spines['top'].set_visible(False)
        ax2.spines['right'].set_visible(False)

        total_improvement = energy_history[0] - running_min[-1]
        ax2.text(
            0.5, 0.95,
            f'Total Improvement: {total_improvement:.2f}',
            transform=ax2.transAxes,
            ha='center', va='top', fontsize=11,
            color='white', fontweight='bold',
            bbox=dict(facecolor='#0f3460', alpha=0.8,
                      edgecolor='#2ECC71', boxstyle='round')
        )

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight',
                    facecolor=fig.get_facecolor())
        plt.show()

    # ------------------------------------------------------------------ #
    #  ROUTE COMPARISON WITH ARROWS
    # ------------------------------------------------------------------ #

    @staticmethod
    def plot_route_comparison(graph, routes_dict,
                              save_path="results/figures/routes.png"):
        """
        Plot multiple routes side by side with directional arrows.
        """
        import networkx as nx

        n_routes = len(routes_dict)
        fig, axes = plt.subplots(
            1, n_routes,
            figsize=(6 * n_routes, 6)
        )
        fig.patch.set_facecolor('#1a1a2e')

        if n_routes == 1:
            axes = [axes]

        # Use spring layout with fixed seed
        pos = nx.spring_layout(graph.graph, seed=42)

        node_colors = [
            '#E74C3C', '#3498DB', '#2ECC71', '#F39C12',
            '#9B59B6', '#1ABC9C', '#E67E22', '#34495E'
        ]

        for ax, (method, route_info) in zip(axes, routes_dict.items()):
            ax.set_facecolor('#16213e')
            route    = route_info.get('route', [])
            distance = route_info.get('distance', float('inf'))

            # Draw all edges (faded background)
            for edge in graph.graph.edges():
                x_vals = [pos[edge[0]][0], pos[edge[1]][0]]
                y_vals = [pos[edge[0]][1], pos[edge[1]][1]]
                ax.plot(
                    x_vals, y_vals,
                    color='#444444', alpha=0.3,
                    linewidth=0.8, zorder=1
                )

            # Draw route edges WITH ARROWS
            if route and len(route) > 1:
                for step in range(len(route)):
                    city_a = route[step]
                    city_b = route[(step + 1) % len(route)]

                    x_start = pos[city_a][0]
                    y_start = pos[city_a][1]
                    x_end   = pos[city_b][0]
                    y_end   = pos[city_b][1]

                    # Draw arrow
                    ax.annotate(
                        '',
                        xy=(x_end, y_end),
                        xytext=(x_start, y_start),
                        arrowprops=dict(
                            arrowstyle='-|>',
                            color='#00ff00',
                            lw=2.5,
                            mutation_scale=20,
                            connectionstyle='arc3,rad=0.08'
                        ),
                        zorder=3
                    )

                    # Step number label on the arrow
                    mid_x = (x_start + x_end) / 2
                    mid_y = (y_start + y_end) / 2
                    ax.text(
                        mid_x, mid_y,
                        f'→{step + 1}',
                        fontsize=8,
                        color='#ffff00',
                        ha='center', va='center',
                        fontweight='bold',
                        zorder=5,
                        bbox=dict(
                            facecolor='#1a1a2e',
                            alpha=0.7,
                            edgecolor='none',
                            boxstyle='round,pad=0.2'
                        )
                    )

            # Draw city nodes
            for node_idx in range(graph.num_cities):
                x, y  = pos[node_idx]
                color = node_colors[node_idx % len(node_colors)]

                # Highlight if this city is in route
                ring_color = '#ffffff'
                ring_size  = 0.02
                if route and node_idx in route:
                    ring_color = '#00ff00'
                    ring_size  = 0.025

                circle = plt.Circle(
                    (x, y), ring_size,
                    color=color,
                    ec=ring_color,
                    linewidth=2.5,
                    zorder=4
                )
                ax.add_patch(circle)

                # City label
                label = (graph.city_names[node_idx]
                         if hasattr(graph, 'city_names')
                         else str(node_idx))

                ax.text(
                    x, y,
                    str(node_idx),
                    fontsize=10, color='white',
                    ha='center', va='center',
                    fontweight='bold', zorder=6
                )
                ax.text(
                    x, y + 0.035,
                    label,
                    fontsize=7.5, color='white',
                    ha='center', va='bottom',
                    fontweight='bold', zorder=6,
                    bbox=dict(
                        facecolor=color, alpha=0.85,
                        edgecolor='white',
                        boxstyle='round,pad=0.2',
                        linewidth=1
                    )
                )

            # Route order text
            if route:
                route_str = ' → '.join([str(r) for r in route])
                route_str += f' → {route[0]}'
            else:
                route_str = 'No valid route'

            ax.set_title(
                f'{method}\n'
                f'Distance: {distance:.1f}\n'
                f'{route_str}',
                fontsize=10, color='white',
                fontweight='bold', pad=10
            )
            ax.set_aspect('equal')
            ax.axis('off')

            # Legend for arrows
            ax.text(
                0.01, 0.01,
                '→ = direction of travel\n'
                '1,2,3... = step number',
                transform=ax.transAxes,
                fontsize=7, color='#aaaaaa',
                va='bottom'
            )

        fig.suptitle(
            'Route Comparison Across Methods\n'
            '(Green arrows show travel direction)',
            fontsize=14, color='white',
            fontweight='bold', y=1.02
        )

        plt.tight_layout()
        plt.savefig(
            save_path, dpi=150, bbox_inches='tight',
            facecolor=fig.get_facecolor()
        )
        plt.show()

    # ------------------------------------------------------------------ #
    #  SCALABILITY PLOT
    # ------------------------------------------------------------------ #

    @staticmethod
    def plot_scalability(city_counts, times_dict,
                         save_path="results/figures/scalability.png"):
        """Plot scalability comparison."""
        fig, ax = plt.subplots(figsize=(10, 6))
        fig.patch.set_facecolor('#1a1a2e')
        ax.set_facecolor('#16213e')

        markers = ['o', 's', '^', 'D', 'v', 'P']
        colors  = ['#E74C3C', '#3498DB', '#2ECC71',
                   '#F39C12', '#9B59B6', '#1ABC9C']

        for (method, times), marker, color in zip(
            times_dict.items(), markers, colors
        ):
            ax.plot(
                city_counts, times,
                '-' + marker,
                label=method, color=color,
                linewidth=2, markersize=8
            )

        ax.set_xlabel('Number of Cities', fontsize=12, color='white')
        ax.set_ylabel('Computation Time (s)', fontsize=12, color='white')
        ax.set_title('Scalability Comparison',
                     fontsize=14, color='white', fontweight='bold')
        ax.legend(fontsize=11, facecolor='#0f3460', labelcolor='white')
        ax.set_yscale('log')
        ax.tick_params(colors='white')
        ax.grid(True, alpha=0.2, color='white')
        ax.spines['bottom'].set_color('white')
        ax.spines['left'].set_color('white')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight',
                    facecolor=fig.get_facecolor())
        plt.show()