"""
Test pro Particle Swarm Optimization (PSO) s vizualizací.
"""
import sys
import os

# Nastavení cesty pro import z kořene projektu
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import matplotlib
matplotlib.use('TkAgg')  # Explicitní backend pro zobrazení oken

from main import particle_swarm_optimization, ackley, sphere, rastrigin, rosenbrock, get_default_bounds


def test_pso_ackley_with_visualization():
    """
    Spustí Particle Swarm Optimization na Ackley funkci s heatmap vizualizací.
    """
    print("=" * 60)
    print("PARTICLE SWARM OPTIMIZATION - Ackley funkce (2D)")
    print("=" * 60)
    
    # Použijeme užší bounds pro lepší vizualizaci
    bounds_viz = [(-10.0, 10.0), (-10.0, 10.0)]
    
    best_x, best_f = particle_swarm_optimization(
        objective=ackley,
        bounds=bounds_viz,
        num_particles=15,
        w=0.7,
        c1=2.0,
        c2=2.0,
        max_iter=50,
        seed=42,
        visualize=True,
        num_points=200,
    )
    
    print(f"\nVýsledek:")
    print(f"  Nejlepší bod: x = {best_x}")
    print(f"  Hodnota funkce: f(x) = {best_f:.8f}")
    print(f"  Globální optimum: (0, 0), f = 0")
    print()


def test_pso_sphere():
    """
    Rychlý test PSO na Sphere bez vizualizace.
    """
    print("=" * 60)
    print("PARTICLE SWARM OPTIMIZATION - Sphere funkce (test)")
    print("=" * 60)
    
    bounds = [(-5.0, 5.0), (-5.0, 5.0)]
    
    best_x, best_f = particle_swarm_optimization(
        objective=sphere,
        bounds=bounds,
        num_particles=15,
        w=0.7,
        c1=2.0,
        c2=2.0,
        max_iter=50,
        seed=123,
        visualize=False,
    )
    
    print(f"Výsledek: x = {best_x}, f(x) = {best_f:.8f}")
    
    # Kontrola: pro Sphere by mělo být blízko nuly
    assert best_f < 0.01, f"PSO na Sphere selhalo: f = {best_f} > 0.01"
    print("✓ Test prošel!")
    print()


def test_pso_rastrigin_with_viz():
    """
    PSO na Rastrigin s vizualizací.
    """
    print("=" * 60)
    print("PARTICLE SWARM OPTIMIZATION - Rastrigin funkce (2D)")
    print("=" * 60)
    
    bounds = [(-5.12, 5.12), (-5.12, 5.12)]
    
    best_x, best_f = particle_swarm_optimization(
        objective=rastrigin,
        bounds=bounds,
        num_particles=15,
        w=0.8,
        c1=2.0,
        c2=2.0,
        max_iter=50,
        seed=999,
        visualize=True,
        num_points=180,
    )
    
    print(f"\nVýsledek:")
    print(f"  Nejlepší bod: x = {best_x}")
    print(f"  Hodnota funkce: f(x) = {best_f:.8f}")
    print(f"  Globální optimum: (0, 0), f = 0")
    print()


def test_pso_rosenbrock_with_viz():
    """
    PSO na Rosenbrock s vizualizací.
    """
    print("=" * 60)
    print("PARTICLE SWARM OPTIMIZATION - Rosenbrock funkce (2D)")
    print("=" * 60)
    
    bounds = [(-5.0, 10.0), (-5.0, 10.0)]
    
    best_x, best_f = particle_swarm_optimization(
        objective=rosenbrock,
        bounds=bounds,
        num_particles=15,
        w=0.6,
        c1=2.0,
        c2=2.0,
        max_iter=50,
        seed=555,
        visualize=True,
        num_points=200,
    )
    
    print(f"\nVýsledek:")
    print(f"  Nejlepší bod: x = {best_x}")
    print(f"  Hodnota funkce: f(x) = {best_f:.8f}")
    print(f"  Globální optimum: (1, 1), f = 0")
    print()


def test_pso_comparison():
    """
    Porovnání PSO s různými parametry na Sphere funkci.
    """
    print("=" * 60)
    print("PARTICLE SWARM OPTIMIZATION - Porovnání parametrů")
    print("=" * 60)
    
    bounds = [(-5.0, 5.0), (-5.0, 5.0)]
    configs = [
        {"num_particles": 20, "w": 0.5, "c1": 1.5, "c2": 1.5, "max_iter": 30},
        {"num_particles": 30, "w": 0.7, "c1": 1.5, "c2": 1.5, "max_iter": 30},
        {"num_particles": 30, "w": 0.9, "c1": 2.0, "c2": 2.0, "max_iter": 30},
    ]
    
    for i, config in enumerate(configs, 1):
        print(f"\nKonfigurace {i}: particles={config['num_particles']}, w={config['w']}, c1={config['c1']}, c2={config['c2']}, iter={config['max_iter']}")
        
        best_x, best_f = particle_swarm_optimization(
            objective=sphere,
            bounds=bounds,
            seed=42,
            visualize=False,
            **config
        )
        
        print(f"  Výsledek: x = [{best_x[0]:.6f}, {best_x[1]:.6f}], f(x) = {best_f:.8f}")
    
    print("\n✓ Porovnání dokončeno!")
    print()


if __name__ == "__main__":
    # Hlavní vizualizace na Rastrigin
    test_pso_rastrigin_with_viz()
    
    # Rychlý test bez vizualizace
    test_pso_sphere()
    
    # Další vizualizace na Rastrigin (volitelně - odkomentujte pro spuštění)
    # test_pso_rastrigin_with_viz()
    
    # Vizualizace na Rosenbrock (volitelně - odkomentujte pro spuštění)
    # test_pso_rosenbrock_with_viz()
    
    # Porovnání různých konfigurací
    test_pso_comparison()
    
    print("=" * 60)
    print("VŠECHNY TESTY DOKONČENY")
    print("=" * 60)
