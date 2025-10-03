import vrplib
import math
import matplotlib.pyplot as plt
import re
import random
import numpy as np
import copy
import time

# ==============================================================================
# 1. FUNZIONI DI CARICAMENTO DATI E UTILITY
# ==============================================================================

def load_file(file_path):
    """Carica l'istanza CVRP dal file .vrp."""
    try:
        instance = vrplib.read_instance(file_path)
    except FileNotFoundError:
        print(f"Errore: File non trovato al percorso {file_path}")
        return None, None, None, None, None
        
    coords = instance['node_coord']
    demands = instance['demand']
    capacity = instance['capacity']
    depot = instance['depot']
    
    # Estrazione del numero minimo di veicoli (Min no of trucks) dal commento se disponibile
    n_trk = 1
    if 'comment' in instance and isinstance(instance['comment'], str):
        match = re.search(r'Min no of trucks:\s*(\d+)', instance['comment'])
        n_trk = int(match.group(1)) if match else 1

    # Conversione in tipi Python standard per coerenza
    coords = [tuple(map(float, c)) for c in coords.tolist()] if hasattr(coords, 'tolist') else coords
    demands = [int(d) for d in demands.tolist()] if hasattr(demands, 'tolist') else demands
    capacity = int(capacity) if hasattr(capacity, 'item') else capacity
    
    if isinstance(depot, (list, np.ndarray)):
        depot = int(depot[0])
    else:
        depot = int(depot)

    return coords, demands, capacity, depot, n_trk

def calcola_matrice_distanze(coords):
    """Restituisce la matrice delle distanze euclidee tra tutti i punti."""
    n = len(coords)
    matrice = [[0.0 for _ in range(n)] for _ in range(n)]
    for i in range(n):
        for j in range(n):
            xi, yi = coords[i]
            xj, yj = coords[j]
            matrice[i][j] = math.hypot(xi - xj, yi - yj)
    return matrice

# ==============================================================================
# 2. FUNZIONI DI BASE GA (Fitness, Inizializzazione)
# ==============================================================================

# Definiamo il contatore globale delle FE per la gestione nel ciclo principale
FE_COUNT = 0
MATRICE_DISTANZE = None
DEMANDS = None
CAPACITY = None
DEPOT = 0

def fitness(rotte, matrice_distanze, depot=0):
    """Calcola la lunghezza totale del percorso (fitness da minimizzare)."""
    global FE_COUNT
    FE_COUNT += 1
    
    totale = 0.0
    for rotta in rotte:
        if not rotta:
            continue
        # Il percorso è: Depot -> Cliente1 -> ... -> ClienteN -> Depot
        percorso = [depot] + rotta + [depot]
        for i in range(len(percorso) - 1):
            totale += matrice_distanze[percorso[i]][percorso[i+1]]
    return totale

def crea_individuo_random(demands, n_trk, capacity, max_retry=100):
    """Crea una soluzione iniziale feasible (rispetta la capacità)."""
    clienti = list(range(1, len(demands)))
    for _ in range(max_retry):
        random.shuffle(clienti)
        
        rotte = [[] for _ in range(n_trk)]
        carichi = [0] * n_trk
        idx_trk = 0
        inseriti = set()
        
        for cliente in clienti:
            domanda = demands[cliente]
            
            # Cerca il primo veicolo disponibile (ciclo circolare)
            start_idx = idx_trk
            while True:
                if carichi[idx_trk] + domanda <= capacity:
                    rotte[idx_trk].append(cliente)
                    carichi[idx_trk] += domanda
                    inseriti.add(cliente)
                    idx_trk = (idx_trk + 1) % n_trk
                    break
                
                idx_trk = (idx_trk + 1) % n_trk
                if idx_trk == start_idx:
                    # Non c'è spazio in nessun veicolo, soluzione non valida
                    break
            
            if cliente not in inseriti:
                break # Passa al prossimo tentativo (shuffle)
        
        if len(inseriti) == len(clienti):
            return rotte
            
    # In caso di fallimento nella creazione di una soluzione valida
    # Si può optare per restituire una soluzione non valida con penalità,
    # ma per il CVRP è meglio assicurare la feasibility iniziale.
    return None 

def crea_popolazione_random(demands, n_trk, capacity, size):
    """Crea la popolazione iniziale composta da soluzioni random feasible."""
    pop = []
    while len(pop) < size:
        ind = crea_individuo_random(demands, n_trk, capacity)
        if ind is not None:
            pop.append(ind)
    return pop

# ==============================================================================
# 3. OPERATORI GENETICI (Crossover, Mutazione)
# ==============================================================================

def crossover_route_based(parent1, parent2, capacity, demands):
    """Crossover Route-Based: mantiene rotte di P1, completa con clienti di P2."""
    n_trk = len(parent1)
    
    # 1. Scegli un sottoinsieme di rotte da parent1
    chosen_routes_indices = set(random.sample(range(n_trk), k=max(1, n_trk // 2)))
    child = [list(parent1[i]) if i in chosen_routes_indices else [] for i in range(n_trk)]

    loads = [sum(demands[c] for c in r) for r in child]
    assigned = set(c for r in child for c in r)

    # 2. Raccogli i clienti mancanti (non assegnati) mantenendo l'ordine di P2
    missing_clients_ordered = []
    for r_idx in range(n_trk):
        for c in parent2[r_idx]:
            if c not in assigned:
                missing_clients_ordered.append(c)

    # 3. Inserisci i clienti mancanti (mantentendo l'ordine)
    for c in missing_clients_ordered:
        demanda = demands[c]
        inserted = False
        
        # Prova ad inserire il cliente nella prima rotta che ha spazio
        # Ordina per carico per favorire le rotte meno cariche
        for r_idx in sorted(range(n_trk), key=lambda i: loads[i]):
            if loads[r_idx] + demanda <= capacity:
                child[r_idx].append(c)
                loads[r_idx] += demanda
                assigned.add(c)
                inserted = True
                break
        
        # Se non è stato possibile inserire un cliente (non dovrebbe succedere 
        # se l'istanza è risolvibile con n_trk), si potrebbe generare una 
        # soluzione non feasible (che sarà penalizzata, ma in questo caso 
        # ignoriamo il caso estremo).
        
    return child

def mutate(individuo, demands, capacity, prob_mutation=0.2, prob_inter_route=0.5):
    """Mutazione che alterna Inter-Route Swap e Intra-Route Reverse."""
    ind = copy.deepcopy(individuo)
    if random.random() > prob_mutation:
        return ind 

    trk_idx = [i for i, r in enumerate(ind) if r]
    if len(trk_idx) < 1:
        return ind

    if random.random() < prob_inter_route and len(trk_idx) >= 2:
        # MUTAZIONE INTER-ROUTE (Swap)
        camion1, camion2 = random.sample(trk_idx, 2)
        c1 = random.choice(ind[camion1])
        c2 = random.choice(ind[camion2])
        
        carico1 = sum(demands[c] for c in ind[camion1])
        carico2 = sum(demands[c] for c in ind[camion2])
        new_carico1 = carico1 - demands[c1] + demands[c2]
        new_carico2 = carico2 - demands[c2] + demands[c1]
        
        if new_carico1 <= capacity and new_carico2 <= capacity:
            ind[camion1][ind[camion1].index(c1)] = c2
            ind[camion2][ind[camion2].index(c2)] = c1
            
    else:
        # MUTAZIONE INTRA-ROUTE (Reverse/Inversion)
        camion = random.choice(trk_idx)
        rotta = ind[camion]
        if len(rotta) >= 2:
            i, j = sorted(random.sample(range(len(rotta)), 2))
            ind[camion] = rotta[:i] + rotta[i:j+1][::-1] + rotta[j+1:]
            
    return ind

# ==============================================================================
# 4. RICERCA LOCALE (Local Search - HGA)
# ==============================================================================

def two_opt_intra(route, matrice_distanze, depot):
    """Ricerca Locale 2-opt per minimizzare la distanza all'interno di una singola rotta."""
    if len(route) < 2: return route
    
    current_route = [depot] + route + [depot]
    
    def calculate_tour_distance(tour):
        return sum(matrice_distanze[tour[i]][tour[i+1]] for i in range(len(tour) - 1))
        
    best_dist = calculate_tour_distance(current_route)
    improved = True
    
    while improved:
        improved = False
        
        # Lavoriamo sulla rotta esclusi i due depot
        clients = current_route[1:-1]
        
        for i in range(len(clients) - 1):
            for j in range(i + 1, len(clients)):
                
                # Applica 2-opt sulla rotta dei clienti
                new_clients = clients[:i+1] + clients[i+1:j+1][::-1] + clients[j+1:]
                new_route = [depot] + new_clients + [depot]
                new_dist = calculate_tour_distance(new_route)
                
                if new_dist < best_dist:
                    current_route = new_route
                    clients = new_clients
                    best_dist = new_dist
                    improved = True
        
        # Se non c'è stato miglioramento, esci dal ciclo
        if not improved:
            break
            
    return current_route[1:-1] # Ritorna la rotta senza i depot

def inter_route_relocate(solution, demands, capacity, matrice_distanze, depot):
    """Operatore Inter-Route: sposta un cliente da una rotta all'altra."""
    best_solution = copy.deepcopy(solution)
    best_fitness = fitness(best_solution, matrice_distanze, depot)

    n_trk = len(solution)
    improved = False

    for i in range(n_trk): # rotta A (sorgente)
        if not solution[i]: continue
        for j in range(n_trk): # rotta B (destinazione)
            if i == j: continue

            rotta_A = best_solution[i]
            rotta_B = best_solution[j]

            for c_idx in range(len(rotta_A)): # cliente da spostare
                c = rotta_A[c_idx]
                demand_c = demands[c]
                
                # Carichi correnti
                load_A = sum(demands[k] for k in rotta_A)
                load_B = sum(demands[k] for k in rotta_B)

                # Verifica se lo spostamento è feasible per B
                if load_B + demand_c <= capacity:
                    # Tenta l'inserimento in ogni posizione in R_B
                    for insert_idx in range(len(rotta_B) + 1):
                        new_rotta_A = rotta_A[:c_idx] + rotta_A[c_idx+1:]
                        new_rotta_B = rotta_B[:insert_idx] + [c] + rotta_B[insert_idx:]
                        
                        temp_solution = copy.deepcopy(best_solution)
                        temp_solution[i] = new_rotta_A
                        temp_solution[j] = new_rotta_B
                        
                        new_fitness = fitness(temp_solution, matrice_distanze, depot)

                        if new_fitness < best_fitness:
                            best_solution = temp_solution
                            best_fitness = new_fitness
                            improved = True
                            
    return best_solution, improved

def inter_route_exchange(solution, demands, capacity, matrice_distanze, depot):
    """Operatore Inter-Route: scambia due clienti tra due rotte diverse."""
    best_solution = copy.deepcopy(solution)
    best_fitness = fitness(best_solution, matrice_distanze, depot)

    n_trk = len(solution)
    improved = False
    
    for i in range(n_trk): # rotta A
        if not solution[i]: continue
        for j in range(i + 1, n_trk): # rotta B (solo j > i per evitare ripetizioni)
            if not solution[j]: continue

            rotta_A = best_solution[i]
            rotta_B = best_solution[j]

            for cA_idx in range(len(rotta_A)):
                cA = rotta_A[cA_idx]
                
                for cB_idx in range(len(rotta_B)):
                    cB = rotta_B[cB_idx]
                    
                    load_A = sum(demands[k] for k in rotta_A)
                    load_B = sum(demands[k] for k in rotta_B)
                    
                    # Nuovi carichi dopo lo scambio
                    new_load_A = load_A - demands[cA] + demands[cB]
                    new_load_B = load_B - demands[cB] + demands[cA]
                    
                    # Verifica feasibility
                    if new_load_A <= capacity and new_load_B <= capacity:
                        
                        # Esegui lo scambio
                        new_rotta_A = rotta_A[:]
                        new_rotta_B = rotta_B[:]
                        new_rotta_A[cA_idx] = cB
                        new_rotta_B[cB_idx] = cA
                        
                        temp_solution = copy.deepcopy(best_solution)
                        temp_solution[i] = new_rotta_A
                        temp_solution[j] = new_rotta_B
                        
                        new_fitness = fitness(temp_solution, matrice_distanze, depot)

                        if new_fitness < best_fitness:
                            best_solution = temp_solution
                            best_fitness = new_fitness
                            improved = True

    return best_solution, improved


def local_search_solution(solution, demands, capacity, matrice_distanze, depot):
    """Applica in sequenza 2-opt (Intra) e Relocate/Exchange (Inter) finché c'è miglioramento."""
    current_solution = copy.deepcopy(solution)
    
    # Non contiamo le FE interne alla Local Search per non falsare il conteggio del GA.
    # Assumiamo che il costo di Local Search sia incluso nel conteggio FE del figlio.

    improved = True
    while improved:
        improved = False

        # 1. Intra-Route Optimization (2-opt)
        temp_solution = [two_opt_intra(rotta, matrice_distanze, depot) 
                         if len(rotta) >= 3 else rotta for rotta in current_solution]
        
        if fitness(temp_solution, matrice_distanze, depot, check_fe=False) < fitness(current_solution, matrice_distanze, depot, check_fe=False):
             current_solution = temp_solution
             improved = True
             
        # 2. Inter-Route Relocate
        temp_solution, is_relocated = inter_route_relocate(current_solution, demands, capacity, matrice_distanze, depot)
        if is_relocated:
             current_solution = temp_solution
             improved = True

        # 3. Inter-Route Exchange
        temp_solution, is_exchanged = inter_route_exchange(current_solution, demands, capacity, matrice_distanze, depot)
        if is_exchanged:
             current_solution = temp_solution
             improved = True

    return current_solution

# Sovrascrivi temporaneamente la fitness per la Local Search per non contare le FE interne
def fitness(rotte, matrice_distanze, depot=0, check_fe=True):
    """Calcola la lunghezza totale del percorso, con opzione per non contare FE."""
    global FE_COUNT
    if check_fe:
        FE_COUNT += 1
    
    totale = 0.0
    for rotta in rotte:
        if not rotta: continue
        percorso = [depot] + rotta + [depot]
        for i in range(len(percorso) - 1):
            totale += matrice_distanze[percorso[i]][percorso[i+1]]
    return totale

# ==============================================================================
# 5. ESECUZIONE HGA
# ==============================================================================

def run_hga_single(file_path, pop_size=100, max_fe=350000):
    """Funzione principale per eseguire una singola run dell'HGA."""
    global FE_COUNT, MATRICE_DISTANZE, DEMANDS, CAPACITY, DEPOT
    FE_COUNT = 0 # Resetta il contatore per ogni run

    # 1. Caricamento Dati
    coords, demands, capacity, depot, n_trk = load_file(file_path)
    if coords is None: return None, None, None
    
    MATRICE_DISTANZE = calcola_matrice_distanze(coords)
    DEMANDS = demands
    CAPACITY = capacity
    DEPOT = depot

    # 2. Creazione Popolazione Iniziale
    popolazione = crea_popolazione_random(demands, n_trk, capacity, pop_size)
    if not popolazione:
        print("Errore: Impossibile creare popolazione iniziale valida.")
        return None, None, None

    # 3. Inizializzazione Log (Prima valutazione)
    fitness_pop = [fitness(ind, MATRICE_DISTANZE, DEPOT) for ind in popolazione]
    
    best_overall_fitness = min(fitness_pop)
    best_fe_found = FE_COUNT
    convergence_history = []

    print(f"--- Run HGA Iniziata ({max_fe} FE) ---")
    
    # 4. Ciclo Genetico (Criterio di Arresto: FE)
    while FE_COUNT < max_fe:
        
        # Registra il miglior fitness corrente
        current_min_fit = min(fitness_pop)
        convergence_history.append((FE_COUNT, current_min_fit))

        if current_min_fit < best_overall_fitness:
            best_overall_fitness = current_min_fit
            best_fe_found = FE_COUNT

        # Selezione dei 2 migliori (Elitismo)
        sorted_indices = sorted(range(len(fitness_pop)), key=lambda i: fitness_pop[i])
        genitore1 = popolazione[sorted_indices[0]]
        genitore2 = popolazione[sorted_indices[1]]

        # Crossover
        child = crossover_route_based(genitore1, genitore2, CAPACITY, DEMANDS)
        
        # Mutazione
        child = mutate(child, DEMANDS, CAPACITY, prob_mutation=0.2)
        
        # RICERCA LOCALE (Passaggio Hibrido Cruciale)
        child = local_search_solution(child, DEMANDS, CAPACITY, MATRICE_DISTANZE, DEPOT)
        
        # Valutazione del Figlio (Aggiunge 1 a FE_COUNT)
        child_fitness = fitness(child, MATRICE_DISTANZE, DEPOT)
        
        # Sostituzione (Sostituisci il peggiore se il figlio è migliore)
        if child_fitness < fitness_pop[sorted_indices[-1]]:
            popolazione[sorted_indices[-1]] = child
            fitness_pop[sorted_indices[-1]] = child_fitness
        
        # Stampa di avanzamento (opzionale)
        if FE_COUNT % (pop_size * 50) < pop_size:
            print(f"FE: {FE_COUNT}/{max_fe} | Best Fitness: {best_overall_fitness:.2f}")

    print(f"--- Run Terminata a {FE_COUNT} FE. Miglior Fitness Trovato: {best_overall_fitness:.2f} ---")
    
    return best_overall_fitness, best_fe_found, convergence_history

# ==============================================================================
# 6. ESECUZIONE DEL PROGETTO (5 Runs)
# ==============================================================================


import matplotlib.pyplot as plt

def assert_soluzione_valida(solution, n_nodes, depot=0):
    clienti = set(range(n_nodes)) - {depot}
    assegnati = [c for r in solution for c in r]
    assert all(1 <= c < n_nodes for c in assegnati), "Indice cliente fuori range"
    assert depot not in assegnati, "Il deposito non deve comparire nelle rotte"
    assert len(assegnati) == len(set(assegnati)), "Clienti duplicati in rotte"
    assert set(assegnati) == clienti, "Alcuni clienti non assegnati o mancanti"


def plot_solution(coords, solution, demands=None, capacity=None, depot=0, matrice_distanze=None, title="Soluzione CVRP"):
    """
    coords: lista di tuple (x, y) per indice nodo (0 = depot per default).
    solution: lista di rotte, es. [[5,7,2],[1,3],...].
    demands: lista delle domande per nodo (stesso indexing di coords).
    capacity: capacità veicolo (opzionale, solo per annotazioni).
    depot: indice del deposito.
    matrice_distanze: matrice distanze per calcolare lunghezze di rotta (opzionale).
    """
    # Colori differenziati per rotta
    color_cycle = plt.cm.get_cmap('tab20', max(1, len(solution)))

    # Scatter di tutti i clienti e del deposito
    xs = [x for x, y in coords]
    ys = [y for x, y in coords]

    plt.figure(figsize=(8, 7))
    # Clienti (tutti tranne depot)
    plt.scatter([xs[i] for i in range(len(coords)) if i != depot],
                [ys[i] for i in range(len(coords)) if i != depot],
                c="gray", s=30, label="Clienti", zorder=2)
    # Deposito
    plt.scatter(xs[depot], ys[depot], c="red", s=120, marker="*", label="Depot", zorder=3)

    # Disegno delle rotte
    for r_idx, route in enumerate(solution):
        if not route:
            continue
        c = color_cycle(r_idx)

        # Sequenza completa con depot at start/end
        full_path = [depot] + route + [depot]

        # Linee tra i punti della rotta
        path_x = [xs[i] for i in full_path]
        path_y = [ys[i] for i in full_path]
        plt.plot(path_x, path_y, color=c, linewidth=2, alpha=0.9, label=f"Rotta {r_idx+1}", zorder=1)

        # Evidenzia i clienti della rotta con colore coerente
        plt.scatter([xs[i] for i in route], [ys[i] for i in route], color=c, s=40, edgecolor='black', zorder=4)

        # Annotazioni opzionali: carico e costo rotta
        if demands is not None:
            load = sum(demands[i] for i in route)
        else:
            load = None

        if matrice_distanze is not None:
            dist = sum(matrice_distanze[full_path[i]][full_path[i+1]] for i in range(len(full_path)-1))
        else:
            dist = None

        # Posizione label: punto medio approssimato della rotta
        mid_idx = len(full_path)//2
        label_x = xs[full_path[mid_idx]]
        label_y = ys[full_path[mid_idx]]

        label_parts = [f"R{r_idx+1}"]
        if load is not None:
            if capacity is not None:
                label_parts.append(f"Load {load}/{capacity}")
            else:
                label_parts.append(f"Load {load}")
        if dist is not None:
            label_parts.append(f"Cost {dist:.1f}")
        plt.text(label_x, label_y, "\n".join(label_parts), fontsize=8, color=c, ha="center", va="center",
                 bbox=dict(facecolor="white", edgecolor=c, boxstyle="round,pad=0.2", alpha=0.8), zorder=5)

    plt.title(title)
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.legend(loc="best", fontsize=8)
    plt.grid(True, linestyle="--", alpha=0.3)
    plt.tight_layout()
    plt.show()

def clarke_wright_savings(demands, capacity, matrice_distanze, n_trk, depot=0):
    """
    Implementa l'euristica Clarke and Wright Savings (CWS) per generare una soluzione.
    """
    n_clienti = len(demands) - 1
    clienti = list(range(1, n_clienti + 1))
    
    # 1. Calcolo dei Risparmi (Savings)
    # Saving S_ij = Dist(0, i) + Dist(0, j) - Dist(i, j)
    savings = []
    for i in clienti:
        for j in clienti:
            if i < j: # Calcola solo S_ij per i < j
                s_ij = matrice_distanze[depot][i] + matrice_distanze[depot][j] - matrice_distanze[i][j]
                # Memorizziamo: (risparmio, i, j)
                savings.append((s_ij, i, j))
                
    # Ordina i risparmi in modo decrescente
    savings.sort(key=lambda x: x[0], reverse=True)
    
    # 2. Inizializzazione: Ogni cliente ha una rotta propria
    # routes_map: Mappa Cliente -> Indice_Rotta
    routes = [[c] for c in clienti]
    routes_map = {}
    for i, route in enumerate(routes):
        # Inizialmente, route è una lista con un solo elemento (il cliente)
        client_node = route[0] 
        routes_map[client_node] = i
        
    current_loads = [demands[c] for c in clienti]

    
    # 3. Processo di Unione (Merging)
    for saving, i, j in savings:
        route_i_idx = routes_map[i]
        route_j_idx = routes_map[j]
        
        # Le rotte sono già unite o stiamo unendo una rotta con se stessa
        if route_i_idx == route_j_idx:
            continue
            
        route_i = routes[route_i_idx]
        route_j = routes[route_j_idx]
        
        # Verifica Feasibility: Capacità
        new_load = current_loads[route_i_idx] + current_loads[route_j_idx]
        if new_load > capacity:
            continue
            
        # Verifica Feasibility: Posizione
        # CWS permette l'unione solo se i due nodi i e j sono terminali delle rispettive rotte.
        
        # Condizione 1: i deve essere il punto finale della sua rotta E j il punto iniziale
        can_merge_ij = (route_i[-1] == i and route_j[0] == j)
        # Condizione 2: j deve essere il punto finale della sua rotta E i il punto iniziale
        can_merge_ji = (route_j[-1] == j and route_i[0] == i)

        if can_merge_ij:
            # Unione: Route_i + Route_j
            new_route = route_i + route_j
            
        elif can_merge_ji:
            # Unione: Route_j + Route_i
            new_route = route_j + route_i
            
        else:
            continue # Impossibile unire in modo feasible CWS
            
        # Esegue l'unione
        
        # Aggiorna la mappa dei clienti
        for c in new_route:
            routes_map[c] = route_i_idx
            
        # Aggiorna la lista delle rotte
        routes[route_i_idx] = new_route
        routes[route_j_idx] = [] # Marca la rotta j come vuota/unita
        
        # Aggiorna il carico
        current_loads[route_i_idx] = new_load
        current_loads[route_j_idx] = 0 # Carico azzerato
            
    # Rimuovi le rotte vuote
    final_routes = [r for r in routes if r]

    # Se il numero di rotte è maggiore di n_trk, CWS fallisce e restituisce None
    # ma in un HGA lo accettiamo come soluzione costosa ma valida.
    
    return final_routes

def crea_popolazione_ibrida(demands, n_trk, capacity, size, split_ratio=0.5):
    """
    Crea la popolazione ibrida: 50% euristica CWS, 50% random.
    """
    pop = []
    cws_size = int(size * split_ratio)
    
    # Dati globali per le euristiche (devono essere disponibili)
    global MATRICE_DISTANZE, DEPOT 

    # --- 1. Generazione CWS (Euristica) ---
    print(f"Generazione di {cws_size} individui CWS...")
    
    # L'euristica CWS genera una singola soluzione di base di alta qualità.
    # Per ottenere *cws_size* soluzioni, possiamo applicare una leggera mutazione
    # alla soluzione di base o generare la soluzione base e N-1 mutazioni.
    
    base_cws_solution = clarke_wright_savings(demands, capacity, MATRICE_DISTANZE, n_trk, DEPOT)
    if base_cws_solution:
        pop.append(base_cws_solution)
        # Genera le restanti (cws_size - 1) con mutazione leggera sulla base CWS
        for _ in range(cws_size - 1):
             # Usa l'operatore di mutazione con una probabilità bassa (es. 0.3)
             mutated_cws = mutate(base_cws_solution, demands, capacity, prob_mutation=0.3)
             # Nota: l'operatore mutate DEVE preservare la feasibility
             pop.append(mutated_cws)
    else:
        # Se CWS fallisce, genera random (caso estremo)
        cws_size = 0
    
    # --- 2. Generazione Random ---
    random_size = size - len(pop)
    print(f"Generazione di {random_size} individui Random...")
    
    while len(pop) < size:
        ind = crea_individuo_random(demands, n_trk, capacity)
        if ind is not None:
            pop.append(ind)
            
    print(f"Popolazione ibrida creata: {len(pop)} individui ({len(pop) - random_size} CWS, {random_size} Random).")
    return pop

if __name__ == '__main__':
    # Configurazione
    POP_SIZE = 100
    MAX_FE = 350000
    NUM_RUNS = 5

    # Seleziona istanza
    file_to_run = r"test\Set_A\A-n45-k7.vrp"
    # Funzione di utilità per lanciare una singola run con plot a 35k
    def run_hga_single_with_plot_35k(file_path, pop_size=100, max_fe=350000, fe_plot_target=35000):
        global FE_COUNT, MATRICE_DISTANZE, DEMANDS, CAPACITY, DEPOT
        FE_COUNT = 0

        # 1) Caricamento dati
        coords, demands, capacity, depot, n_trk = load_file(file_path)
        if coords is None:
            return None, None, None

        MATRICE_DISTANZE = calcola_matrice_distanze(coords)
        DEMANDS = demands
        CAPACITY = capacity
        DEPOT = depot

        # 2) Popolazione iniziale
        popolazione = crea_popolazione_random(demands, n_trk, capacity, pop_size)
        popolazione = crea_popolazione_ibrida(demands,n_trk,capacity,pop_size,0.5)
        if not popolazione:
            print("Errore: Impossibile creare popolazione iniziale valida.")
            return None, None, None

        # 3) Inizializzazione valutazioni
        fitness_pop = [fitness(ind, MATRICE_DISTANZE, DEPOT) for ind in popolazione]

        # Best tracking
        best_overall_fitness = min(fitness_pop)
        best_fe_found = FE_COUNT
        convergence_history = []

        # Best corrente per plotting
        best_idx = int(np.argmin(fitness_pop))
        best_sol = copy.deepcopy(popolazione[best_idx])

        # Flag per fare il plot una sola volta quando si supera la soglia
        plotted_35k = False

        print(f"--- Run HGA Iniziata ({max_fe} FE) ---")
        while FE_COUNT < max_fe:
            # Log convergenza
            current_min_fit = min(fitness_pop)
            convergence_history.append((FE_COUNT, current_min_fit))

            if current_min_fit < best_overall_fitness:
                best_overall_fitness = current_min_fit
                best_fe_found = FE_COUNT

            # Selezione elitista (due migliori)
            sorted_indices = sorted(range(len(fitness_pop)), key=lambda i: fitness_pop[i])
            genitore1 = popolazione[sorted_indices[0]]
            genitore2 = popolazione[sorted_indices[1]]

            # Crossover
            child = crossover_route_based(genitore1, genitore2, CAPACITY, DEMANDS)

            # Mutazione
            child = mutate(child, DEMANDS, CAPACITY, prob_mutation=0.2)

            # Local Search
            child = local_search_solution(child, DEMANDS, CAPACITY, MATRICE_DISTANZE, DEPOT)

            # Valutazione figlio
            child_fitness = fitness(child, MATRICE_DISTANZE, DEPOT)

            # Sostituzione del peggiore
            worst_idx = sorted_indices[-1]
            if child_fitness < fitness_pop[worst_idx]:
                popolazione[worst_idx] = child
                fitness_pop[worst_idx] = child_fitness

            # Aggiorna best corrente per eventuale plot
            curr_best_idx = int(np.argmin(fitness_pop))
            # Confronto senza contare FE extra
            if fitness_pop[curr_best_idx] < fitness(best_sol, MATRICE_DISTANZE, DEPOT, check_fe=False):
                best_sol = copy.deepcopy(popolazione[curr_best_idx])

            # Plot a soglia FE (una sola volta)
            if (not plotted_35k) and (FE_COUNT >= fe_plot_target):
                assert_soluzione_valida(best_sol, n_nodes=len(coords), depot=DEPOT)
                plot_solution(coords, best_sol, demands=DEMANDS, capacity=CAPACITY,depot=DEPOT, matrice_distanze=MATRICE_DISTANZE,title=f"Migliore a {fe_plot_target} FE (fit={fitness(best_sol, MATRICE_DISTANZE, DEPOT, check_fe=False):.1f})")
                plotted_35k = True

            # Stampa di avanzamento
            if FE_COUNT % (pop_size * 50) < pop_size:
                print(f"FE: {FE_COUNT}/{max_fe} | Best Fitness: {best_overall_fitness:.2f}")

        print(f"--- Run Terminata a {FE_COUNT} FE. Miglior Fitness Trovato: {best_overall_fitness:.2f} ---")
        return best_overall_fitness, best_fe_found, convergence_history

    # Esecuzione multi-run con raccolta risultati
    all_runs_best_fitness = []
    all_runs_convergence = []

    print(f"Esecuzione {NUM_RUNS} run per l'istanza: {file_to_run}")
    for r in range(1, NUM_RUNS + 1):
        print(f"\n***** INIZIO RUN {r}/{NUM_RUNS} *****")
        best_fit, fe_found, history = run_hga_single_with_plot_35k(file_to_run, POP_SIZE, MAX_FE, fe_plot_target=35000)
        if best_fit is not None:
            all_runs_best_fitness.append(best_fit)
            all_runs_convergence.append(history)
            print(f"RISULTATO RUN {r}: {best_fit:.2f} (Trovato a FE: {fe_found})")
        else:
            print(f"Run {r} fallita.")

    if all_runs_best_fitness:
        results = np.array(all_runs_best_fitness)
        print("\n=============================================")
        print("     RISULTATI AGGREGATI PER LA RELAZIONE")
        print("=============================================")
        print(f"Best: {np.min(results):.2f}")
        print(f"Mean: {np.mean(results):.2f}")
        print(f"Standard Deviation: {np.std(results):.2f}")
        print(f"Worst: {np.max(results):.2f}")
        print("=============================================")
