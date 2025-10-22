# BIA – Cvičení 6 (Biologicky inspirované algoritmy)

Tento repozitář obsahuje řešení 6. cvičení z předmětu Biologicky inspirované algoritmy.
Cílem je implementace algoritmu Particle Swarm Optimization with inertia weight a vygenerování figury s heatmapou výsledné funkce.

https://michaelmachu.eu/data/pdf/bia/Exercise6.pdf

## Obsah

- `main.py` – modulové implementace funkcí a algoritmů:
  - **Testovací funkce (minimizační)**: Sphere, Schwefel, Rosenbrock, Rastrigin, Griewank, Levy, Michalewicz, Zakharov, Ackley
  - **Particle Swarm Optimization**: `particle_swarm_optimization(objective, bounds, num_particles=15, w=0.7, c1=2.0, c2=2.0, max_iter=50, seed=None, visualize=False, num_points=200)`
- `tests/` – testovací skripty pro PSO s vizualizací a animací

## Jak spustit testy (Windows / PowerShell)

```powershell
# Particle Swarm Optimization - vizualizace
python tests\pso_test.py
```

## Particle Swarm Optimization – stručně

- **Rojový algoritmus** inspirovaný chováním hejn ptáků nebo ryb (typicky 15–30 částic).
- Začíná s náhodným rojem částic uniformně rozloženým v zadaných mezích.
- Každá částice má **pozici** a **rychlost** a pamatuje si své osobní nejlepší řešení (**pbest**).
- Celý roj sdílí znalost globálně nejlepšího řešení (**gbest**).
- V každé iteraci pro každou částici:
  1. **Vyhodnocení**: Spočítá fitness v aktuální pozici
  2. **Aktualizace pbest**: Pokud je aktuální pozice lepší než osobní nejlepší, aktualizuje pbest
  3. **Aktualizace gbest**: Pokud je některý pbest lepší než gbest, aktualizuje gbest
  4. **Aktualizace rychlosti**: `v = w*v + c1*r1*(pbest-x) + c2*r2*(gbest-x)`
     - **Setrvačnost** (w\*v): Částice pokračuje svým směrem
     - **Kognitívní složka** (c1): Tíhne k osobnímu nejlepšímu
     - **Sociální složka** (c2): Tíhne ke globálnímu nejlepšímu
  5. **Aktualizace pozice**: `x = x + v`
- Algoritmus končí po `max_iter` iteracích.
- **TENTÝŽ roj částic** existuje po celou dobu – mění se jen jejich pozice a rychlost.
- Výhoda: Jednoduchá implementace, rychlá konvergence, vhodné pro spojité optimalizační problémy.

## Parametry Particle Swarm Optimization

- **num_particles** (15) – Počet částic v roji
- **w** (0.7) – Inertia weight / setrvačná váha (typicky 0.4–0.9)
  - Vyšší w → větší explorace (průzkum)
  - Nižší w → větší exploitation (využití známých řešení)
- **c1** (2.0) – Cognitive parameter / kognitívní koeficient (vliv osobního nejlepšího)
- **c2** (2.0) – Social parameter / sociální koeficient (vliv globálního nejlepšího)
- **max_iter** (50) – Maximální počet iterací

## Poznámky

- Všechny implementované funkce jsou chápány jako minimalizační (menší je lepší). Pro maximalizaci lze předat `objective=lambda x: -g(x)`.
- Vizualizace je k dispozici pouze pro 2D funkce (2 parametry).
- Oba algoritmy umožňují nastavení `seed` pro reprodukovatelnost výsledků.
