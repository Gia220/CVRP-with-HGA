import vrplib
import math
import matplotlib.pyplot as plt
import re
import random
import numpy as np
import copy
import time
from typing import List



FE_COUNT = 0
MATRICE_DISTANZE = None
DEMANDS = None
CAPACITY = None
DEPOT = 0
GREEN = "\033[32m"; RED = "\033[31m"; YELLOW = "\033[33m"; BOLD = "\033[1m"; RESET = "\033[0m"              #COLORI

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
    best_value = None
    opt_value = None

    if 'comment' in instance and isinstance(instance['comment'], str):

        m_trk  = re.search(r'Min no of trucks:\s*(\d+)', instance['comment'])
        # 2. Se non trovato, cerca il formato alternativo "No of trucks:"
        if not m_trk:
            m_trk = re.search(r'No of trucks:\s*(\d+)', instance['comment'])

        n_trk = int(m_trk.group(1)) if m_trk else 1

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
    n = len(coords)
    M = [[0]*n for _ in range(n)]
    for i in range(n):
        xi, yi = coords[i]
        for j in range(n):
            xj, yj = coords[j]
            dij = math.hypot(xi - xj, yi - yj)
            M[i][j] = int(dij + 0.5)  # EUC_2D arrotondata
    return M


def fitness(rotte, matrice_distanze, depot=0,  check_fe=True):
    """Calcola la lunghezza totale del percorso, con opzione per non contare FE."""

    global FE_COUNT
    if check_fe:
        FE_COUNT += 1
    
    totale = 0.0
    for rotta in rotte:
        if not rotta: continue
        percorso = [0] + rotta + [0]
        for i in range(len(percorso) - 1):
            totale += matrice_distanze[percorso[i]][percorso[i+1]]
    return totale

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
                s_ij = matrice_distanze[depot][i] + matrice_distanze[depot][j] - matrice_distanze[i][j]                 #deposito rotta deposito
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
        # Prende gli indici attuali delle rotte in cui si trovano i e j
        route_i_idx = routes_map[i]
        route_j_idx = routes_map[j]
        
        # Le rotte sono già state unite o stiamo unendo la stessa rotta
        if route_i_idx == route_j_idx or routes[route_i_idx] == [] or routes[route_j_idx] == []:
            continue
            
        route_i = routes[route_i_idx]
        route_j = routes[route_j_idx]
        
        # Verifica Feasibility: Capacità
        new_load = current_loads[route_i_idx] + current_loads[route_j_idx]
        if new_load > capacity:
            continue
            
        # Verifica Feasibility: Posizione (i e j devono essere terminali)
        # Caso 1: Unione R_i + R_j (i è il finale di R_i, j è l'inizio di R_j)
        can_merge_ij = (route_i[-1] == i and route_j[0] == j)
        
        # Caso 2: Unione R_j + R_i (j è il finale di R_j, i è l'inizio di R_i)
        can_merge_ji = (route_j[-1] == j and route_i[0] == i)

        if can_merge_ij:
            # Unione R_i + R_j
            target_idx = route_i_idx # La rotta i assorbe
            removed_idx = route_j_idx # La rotta j viene rimossa
            new_route = route_i + route_j
            absorbed_clients = route_j # I clienti da riassegnare

        elif can_merge_ji:
            # Unione R_j + R_i
            # Per mantenere l'indice più basso come "master" (route_i_idx),
            # è necessario scambiare i ruoli se il target è route_j_idx
            # Per semplicità, manteniamo route_j_idx come target solo per questa operazione.
            target_idx = route_j_idx # La rotta j assorbe
            removed_idx = route_i_idx # La rotta i viene rimossa
            new_route = route_j + route_i
            absorbed_clients = route_i # I clienti da riassegnare
            
        else:
            continue # Impossibile unire in modo feasible CWS
            
        # --- Esegue l'unione e l'aggiornamento dei puntatori ---
        
        # 1. Aggiorna la rotta vincente (target) e azzera la rotta perdente (removed)
        routes[target_idx] = new_route
        routes[removed_idx] = []
        
        # 2. Aggiorna i carichi
        current_loads[target_idx] = new_load
        current_loads[removed_idx] = 0
        
        # 3. Aggiorna la mappa dei clienti (cruciale)
        # Tutti i clienti nella rotta assorbita (absorbed_clients) devono puntare al target_idx
        for c in absorbed_clients:
            routes_map[c] = target_idx
            
    # Rimuovi le rotte vuote
    final_routes = [r for r in routes if r]
    
    return final_routes

def crea_individuo_random(demands, n_trk, capacity, max_retry=5000):
    """
    Genera una soluzione iniziale “feasible” con esattamente n_trk rotte, 
    assegnando tutti i clienti ai veicoli senza violare la capacità, usando una strategia best-fit e riprovando fino a max_retry volte
    """
    clienti = list(range(1, len(demands)))              #lista di inidici di clienti
    
    for _ in range(max_retry):
        random.shuffle(clienti)                         #mescola i clienti
        
        rotte = [[] for _ in range(n_trk)]              #n_trk liste vuote (che conterranno le rotte dei trk)
        carichi = [0] * n_trk                           #liste conenente il carico dei trk
        all_allocated = True                                
        
        for cliente in clienti:
            domanda = demands[cliente]
            target_idx = -1
            
            # Strategia 1: Cerca il veicolo Best-Fit (quello con meno spazio residuo)
            min_residual = capacity + 1
            
            # Vogliamo trovare l'indice del camion (idx) che:
            # 1. Ha spazio sufficiente (carichi[idx] + domanda <= capacity)
            # 2. Ha lo spazio residuo (capacity - (carichi[idx] + domanda)) minimo
            
            for idx in range(n_trk):
                new_load = carichi[idx] + domanda
                if new_load <= capacity:
                    residual = capacity - new_load
                    
                    if residual < min_residual:
                        min_residual = residual
                        target_idx = idx                    #indice del trk con pii spazio residuo
            
            # Assegnazione
            if target_idx != -1:
                rotte[target_idx].append(cliente)           
                carichi[target_idx] += domanda
            else:
                # Fallimento: Il cliente non può essere allocato in N_TRK.
                all_allocated = False
                break 
        
        if all_allocated:
            # Trovata una soluzione completa e Feasible in n_trk veicoli
            return rotte
            
    print(f"ATTENZIONE: Fallita la generazione random Feasible in {n_trk} veicoli dopo {max_retry} tentativi.")
    return None

def crea_popolazione_ibrida(demands, n_trk, capacity, size, split_ratio=0.5):
    """
    Crea la popolazione ibrida: 50% euristica CWS, 50% random.
    """
    pop = []
    cws_size = 0# int(size * split_ratio)
    
    # Dati globali per le euristiche (devono essere disponibili)
    global MATRICE_DISTANZE, DEPOT 

    # --- 1. Generazione CWS (Euristica) ---
    #print(f"Generazione di {cws_size} individui CWS...")
    
    # L'euristica CWS genera una singola soluzione di base di alta qualità.
    # Per ottenere *cws_size* soluzioni, possiamo applicare una leggera mutazione
    # alla soluzione di base o generare la soluzione base e N-1 mutazioni.
    
    base_cws_solution = clarke_wright_savings(demands, capacity, MATRICE_DISTANZE, n_trk, DEPOT)

    if base_cws_solution:
        base_cws_solution = normalize_routes_count(base_cws_solution, n_trk)                    #normalizzo
        base_cws_solution = repair_capacity(base_cws_solution, demands, capacity,MATRICE_DISTANZE,)               #riparo la capacità
        pop.append(base_cws_solution)
        for _ in range(cws_size - 1):
            mutated_cws = mutate(base_cws_solution, demands, capacity, prob_mutation=0.2)
            mutated_cws = repair_capacity(mutated_cws, demands, capacity,MATRICE_DISTANZE)
            pop.append(mutated_cws)
    else:
        # Se CWS fallisce, genera random (caso estremo)
        cws_size = 0
    
    # --- 2. Generazione Random ---
    random_size = size - len(pop)
    #print(f"Generazione di {random_size} individui Random...")
    
    while len(pop) < size:
        ind = crea_individuo_random(demands, n_trk, capacity)
        if ind is not None:
            pop.append(ind)
            
    print(f"Popolazione ibrida creata: {len(pop)} individui ({len(pop) - random_size} CWS, {random_size} Random).")
    return pop

def crea_popolazione_random(demands, n_trk, capacity, size):
    pop = []
    while len(pop) < size:
        ind = crea_individuo_random(demands, n_trk, capacity)
        if ind is not None:
            pop.append(ind)
    return pop

def normalize_routes_count(routes, n_trk):

    routes = [r for r in routes if r]           #crea una nuova lista contenente solo gli elementi non vuoti di routes

    if len(routes) > n_trk:                     #se sto usando piu trk

        base = routes[:n_trk]
        for extra in routes[n_trk:]:
            for c in extra:
                # inserisci nella rotta con carico minimo
                idx = min(range(n_trk), key=lambda i: sum(DEMANDS[x] for x in base[i]))
                base[idx].append(c)
        routes = base
    return routes
def tour_delta_insert_cost(route, pos, c, D, depot):
    prev = depot if pos == 0 else route[pos - 1]
    nxt = depot if pos == len(route) else route[pos]
    return D[prev][c] + D[c][nxt] - D[prev][nxt]

def repair_capacity(sol: List[List[int]], demands, capacity, D, depot=0,
                           heavy_tries=2, max_pass=4):
    """
    Ripara overflow di capacità con strategia ibrida:
    - Pre-check heavy-first: 1–2 mosse pesanti se esiste residuo sufficiente e buon delta.
    - Poi light-first: relocate clienti leggeri con inserimento a delta minimo.
    - Swap 1–1 salvagente quando un cliente non entra in nessuna rotta.
    - max_pass limita giri per evitare loop lunghi.
    Nota: mantiene n_trk fisso; restituisce comunque la soluzione anche se rare infeasibilità restano.
    """
    n_trk = len(sol)
    loads = [sum(demands[c] for c in r) for r in sol]

    for _ in range(max_pass):
        improved_global = False
        # Indici rotte overflow ordinati per eccesso desc
        over_idxs = [i for i in range(n_trk) if loads[i] > capacity]
        over_idxs.sort(key=lambda i: loads[i] - capacity, reverse=True)
        if not over_idxs:
            return sol  # già feasible

        for oi in over_idxs:
            excess = loads[oi] - capacity
            if excess <= 0:
                continue

            R = sol[oi]
            if not R:
                continue

            # 0) Pre-check heavy-first: se E grande e c'è residuo capiente
            if heavy_tries > 0:
                # cliente pesante candidato
                L_heavy = sorted(R, key=lambda c: demands[c], reverse=True)
                # rotte target ordinate per residuo desc
                targets = sorted(
                    [tj for tj in range(n_trk) if tj != oi],
                    key=lambda j: (capacity - loads[j]),
                    reverse=True
                )
                tries = 0
                for c in L_heavy:
                    if tries >= heavy_tries or loads[oi] <= capacity:
                        break
                    dc = demands[c]
                    # serve almeno una rotta con residuo >= dc
                    feasible_targets = [j for j in targets if loads[j] + dc <= capacity]
                    if not feasible_targets:
                        continue
                    # scegli target + posizione con delta minimo
                    best_t, best_pos, best_delta = None, None, math.inf
                    for j in feasible_targets:
                        route = sol[j]
                        for pos in range(len(route) + 1):
                            delta = tour_delta_insert_cost(route, pos, c, D, depot)
                            if delta < best_delta:
                                best_delta = delta
                                best_t, best_pos = j, pos
                    if best_t is not None:
                        # applica mossa pesante
                        R.remove(c)
                        sol[best_t].insert(best_pos, c)
                        loads[oi] -= dc
                        loads[best_t] += dc
                        excess -= dc
                        tries += 1
                        improved_global = True

            if loads[oi] <= capacity:
                continue  # questa rotta è stata riparata dalle mosse pesanti

            # 1) Light-first: prova clienti leggeri in ordine crescente
            L_light = sorted(list(R), key=lambda c: demands[c])  # copia ordinata
            for c in L_light:
                if loads[oi] <= capacity:
                    break
                dc = demands[c]
                # target ordinate per residuo desc
                targets = sorted(
                    [tj for tj in range(n_trk) if tj != oi and loads[tj] + dc <= capacity],
                    key=lambda j: (capacity - loads[j]),
                    reverse=True
                )
                best_t, best_pos, best_delta = None, None, math.inf
                for j in targets:
                    route = sol[j]
                    for pos in range(len(route) + 1):
                        delta = tour_delta_insert_cost(route, pos, c, D, depot)
                        if delta < best_delta:
                            best_delta = delta
                            best_t, best_pos = j, pos
                if best_t is not None:
                    # esegui relocate leggero
                    R.remove(c)
                    sol[best_t].insert(best_pos, c)
                    loads[oi] -= dc
                    loads[best_t] += dc
                    improved_global = True

            if loads[oi] <= capacity:
                continue

            # 2) Swap 1–1 salvagente se ancora overflow
            swapped = False
            # clienti di R dalla domanda crescente per provare a liberare col minimo scambio utile
            for idx_c, c in enumerate(list(R)):
                if loads[oi] <= capacity:
                    break
                dc = demands[c]
                for tj in range(n_trk):
                    if tj == oi or not sol[tj]:
                        continue
                    for idx_d, d in enumerate(sol[tj]):
                        dd = demands[d]
                        new_load_oi = loads[oi] - dc + dd
                        new_load_tj = loads[tj] - dd + dc
                        if new_load_oi <= capacity and new_load_tj <= capacity:
                            # opzionale: calcolo delta costo locale per valutare migliore scambio
                            # qui, per semplicità, accettiamo il primo scambio feasible
                            R[idx_c], sol[tj][idx_d] = d, c
                            loads[oi] = new_load_oi
                            loads[tj] = new_load_tj
                            improved_global = True
                            swapped = True
                            break
                    if swapped:
                        break

        if not improved_global:
            break  # nessuna mossa applicata in questo passaggio

    return sol  # potrebbe ancora avere overflow in casi rari; valutare fallback Split se serve
def crossover_route_based(parent1, parent2, capacity, demands):
    """
    Crossover Route-Based che garantisce la completezza (tutti i clienti sono assegnati).
    """
    
    n_trk = len(parent1)
    
    # 1. Selezione delle rotte da P1
    chosen_routes_indices = set(random.sample(range(n_trk), k=max(1, n_trk // 2)))
    child = [list(parent1[i]) if i in chosen_routes_indices else [] for i in range(n_trk)]

    loads = [sum(demands[c] for c in r) for r in child]
    assigned = set(c for r in child for c in r)

    # 2. Raccogli i clienti mancanti (mantentendo l'ordine di P2)
    missing_clients_ordered = []
    for r in parent2:
        for c in r:
            if c not in assigned:
                missing_clients_ordered.append(c)

    # 3. Inserimento forzato dei clienti mancanti
    
    # Ordine in base al carico per favorire le rotte meno cariche
    sorted_indices = sorted(range(n_trk), key=lambda i: loads[i]) 
    
    for c in missing_clients_ordered:
        demanda = demands[c]
        target_idx = -1
        
        # Cerca un'inserzione feasible (non viola la capacità)
        for r_idx in sorted_indices:
            if loads[r_idx] + demanda <= capacity:
                target_idx = r_idx
                break
        
        # Se non trovata una rotta feasible, usa la rotta meno carica
        if target_idx == -1:
            # FORZA L'ASSEGNAZIONE: Questo rende la soluzione completa 
            # (rispettando l'assert), anche se infeasible per capacità.
            target_idx = sorted_indices[0] 
            
        # Esegue l'inserimento
        child[target_idx].append(c)
        loads[target_idx] += demanda
        
    return child

def mutate(individuo, demands, capacity, prob_mutation=0.2, prob_inter_route=0.5):
    """Mutazione che alterna Inter-Route Swap e Intra-Route Reverse."""
    ind = copy.deepcopy(individuo)

    if random.random() > prob_mutation:         #modifico con probabilità prob_mutation
        return ind 

    trk_idx = [i for i, r in enumerate(ind) if r]           #rotte non vuote
    if len(trk_idx) < 1:
        return ind

    if random.random() < prob_inter_route and len(trk_idx) >= 2:            #se ci sono almeno 2 rotte non vuote e con probabilità prob_inter_route
        # MUTAZIONE INTER-ROUTE (Swap)
        camion1, camion2 = random.sample(trk_idx, 2)                        #2 percorsi rand
        c1 = random.choice(ind[camion1])                                    #una tappa del camion 1
        c2 = random.choice(ind[camion2])                                    #una tappa del camion 2
        

        #controllo se rispetta la capienza max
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

            #inverte un pezzo della rotta
            i, j = sorted(random.sample(range(len(rotta)), 2))
            ind[camion] = rotta[:i] + rotta[i:j+1][::-1] + rotta[j+1:]
            
    return ind

def local_search_solution(solution, demands, capacity, matrice_distanze, depot):
    """Applica in sequenza 2-opt (Intra) e Relocate/Exchange (Inter) finché c'è miglioramento."""
    current_solution = copy.deepcopy(solution)
    

    improved = True
    while improved:
        improved = False

        # 1. Intra-Route Optimization (2-opt)
        temp_solution = [two_opt_intra(rotta, matrice_distanze, depot) 
                         if len(rotta) >= 3 else rotta for rotta in current_solution]
        
        if fitness(temp_solution, matrice_distanze, depot, False) < fitness(current_solution, matrice_distanze, depot, False):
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


def assert_soluzione_valida(solution, demands, capacity, n_nodes, depot=0):
    clienti = set(range(n_nodes)) - {depot}
    assegnati = [c for r in solution for c in r]
    assert all(1 <= c < n_nodes for c in assegnati), "Indice cliente fuori range"
    assert depot not in assegnati, "Il deposito non deve comparire nelle rotte"
    assert len(assegnati) == len(set(assegnati)), "Clienti duplicati in rotte"
    assert set(assegnati) == clienti, "Alcuni clienti non assegnati o mancanti"
    assert all(sum(demands[c] for c in r) <= capacity for r in solution), "Capacità violata"

def HGA(file_path, pop_size, max_fe=350000, fe_plot_target=35000):
        global FE_COUNT, MATRICE_DISTANZE, DEMANDS, CAPACITY, DEPOT
        FE_COUNT = 0
        convergence_history = []

        # 1) Caricamento dati
        coords, demands, capacity, depot, n_trk = load_file(file_path)
        if coords is None:
            return None, None, None

        MATRICE_DISTANZE = calcola_matrice_distanze(coords)
        DEMANDS = demands
        CAPACITY = capacity
        DEPOT = depot

        # 2) Popolazione iniziale
        #popolazione = crea_popolazione_random(demands, n_trk, capacity, pop_size)
        popolazione = crea_popolazione_ibrida(demands,n_trk,capacity,pop_size,0.5)
        if not popolazione:
            print("Errore: Impossibile creare popolazione iniziale valida.")
            return None, None, None

        # 3) Inizializzazione valutazioni
        fitness_pop = [fitness(ind, MATRICE_DISTANZE, DEPOT) for ind in popolazione]

        # Best tracking
        best_overall_fitness = min(fitness_pop)
        best_fe_found = FE_COUNT

        # Best corrente per plotting
        best_idx = int(np.argmin(fitness_pop))
        best_sol = copy.deepcopy(popolazione[best_idx])

        # Flag per fare il plot una sola volta quando si supera la soglia
        plotted_35k = False

        print(f"--- Run HGA Iniziata ({max_fe} FE) ---")
        while FE_COUNT < max_fe:
            # Log convergenza
            current_min_fit = min(fitness_pop)
            current_mean_fit = sum(fitness_pop) / len(fitness_pop)
            current_worst_fit = max(fitness_pop)
            convergence_history.append((FE_COUNT,current_min_fit,current_mean_fit, current_worst_fit))

            if current_min_fit < best_overall_fitness:
                best_overall_fitness = current_min_fit
                best_fe_found = FE_COUNT

            # Selezione elitista (estraggo 2 dai k migliori )
            sorted_indices = sorted(range(len(fitness_pop)), key=lambda i: fitness_pop[i])
            k = 10
            i, j = random.sample(range(k + 1), 2)
            genitore1 = popolazione[sorted_indices[i]]
            genitore2 = popolazione[sorted_indices[j]]

            # Crossover
            child = crossover_route_based(genitore1, genitore2, CAPACITY, DEMANDS)

            # Mutazione
            child = mutate(child, DEMANDS, CAPACITY, prob_mutation=0.2)

            # Local Search
            child = local_search_solution(child, DEMANDS, CAPACITY, MATRICE_DISTANZE, DEPOT)
            child = repair_capacity(child,demands,capacity,MATRICE_DISTANZE)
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
            if fitness_pop[curr_best_idx] < fitness(best_sol, MATRICE_DISTANZE, DEPOT):
                best_sol = copy.deepcopy(popolazione[curr_best_idx])

            # Plot a soglia FE (una sola volta)
            if (not plotted_35k) and (FE_COUNT >= fe_plot_target):
                assert_soluzione_valida(best_sol,demands, capacity, n_nodes=len(coords), depot=DEPOT)
                plotted_35k = True

            # Stampa di avanzamento
            #if FE_COUNT % (pop_size * 200) < pop_size:
            #    print(f"FE: {FE_COUNT}/{max_fe} | Best Fitness: {best_overall_fitness:.2f}")

        print(f"--- Run Terminata a {FE_COUNT} FE. Miglior Fitness Trovato: {best_overall_fitness:.2f} ---")
        return best_overall_fitness, best_fe_found, best_sol, coords, convergence_history

def format_satisfiability(solution, demands, capacity, n_nodes, depot=0, name=""):
    ok = True
    issues = []

    expected = set(range(n_nodes)) - {depot}
    seen = [c for r in solution for c in r]
    if depot in seen:
        ok = False
        issues.append("Il deposito compare dentro le rotte.")
    if not all(1 <= c < n_nodes for c in seen):
        ok = False
        issues.append("Trovati indici cliente fuori range.")
    if len(seen) != len(set(seen)):
        ok = False
        dup = [c for c in set(seen) if seen.count(c) > 1]
        issues.append(f"Clienti duplicati: {sorted(dup)}.")
    missing = expected - set(seen)
    extra = set(seen) - expected
    if missing:
        ok = False
        issues.append(f"Clienti mancanti: {sorted(missing)}.")
    if extra:
        ok = False
        issues.append(f"Clienti extra/sconosciuti: {sorted(extra)}.")

    cap_viol = []
    for idx, r in enumerate(solution):
        load = sum(demands[c] for c in r)
        if load > capacity:
            ok = False
            cap_viol.append(f"rotta {idx}: load={load} > Q={capacity}")

    if ok:
        return f"{GREEN} Feasure: OK {RESET} — tutti i clienti serviti una volta e capacità rispettata su {len(solution)} rotte.\n"
    else:
        details = "".join(f"  - {m}\n" for m in issues)
        if cap_viol:
            details += "  - Capacità violata in: " + ", ".join(cap_viol) + "\n"
        return f"{RED} Feasure: FAIL {RESET}\n{details}"

def plot_solution(solution, coords, depot_idx, title="Soluzione VRP"):
    

    plt.figure(figsize=(12, 8))
    ax = plt.gca()

    # Disegna i nodi dei clienti
    client_coords_x = [coords[i][0] for i in range(len(coords)) if i != depot_idx]
    client_coords_y = [coords[i][1] for i in range(len(coords)) if i != depot_idx]
    ax.scatter(client_coords_x, client_coords_y, c='blue', label='Clienti')

    # Disegna il deposito
    ax.scatter(coords[depot_idx][0], coords[depot_idx][1], c='red', s=150, marker='s', label='Deposito')

    # Assegna un colore a ogni rotta e la disegna
    colors = plt.cm.get_cmap('gist_rainbow', len(solution))
    for i, route in enumerate(solution):
        if not route: continue
        
        # Costruisci il percorso completo (deposito -> clienti -> deposito)
        full_route = [depot_idx] + route + [depot_idx]
        route_coords_x = [coords[node][0] for node in full_route]
        route_coords_y = [coords[node][1] for node in full_route]
        
        # Disegna le linee del percorso
        ax.plot(route_coords_x, route_coords_y, color=colors(i), marker='o', linestyle='-', label=f'Veicolo {i+1}')

    # Aggiungi etichette numeriche ai nodi
    for i, (x, y) in enumerate(coords):
        ax.text(x, y + 0.5, str(i), fontsize=9, ha='center')

    plt.title(title)
    plt.xlabel("Coordinata X")
    plt.ylabel("Coordinata Y")
    plt.legend()
    plt.grid(True)
    
   


if __name__ == '__main__':
    instances = [
        r"test\Set_A\A-n45-k7.vrp",
        r"test\Set_A\A-n80-k10.vrp",
        r"test\Set_B\B-n56-k7.vrp",
        r"test\Set_B\B-n78-k10.vrp",
        r"test\Set_P\P-n20-k2.vrp",
        r"test\Set_P\P-n101-k4.vrp",
    ]

    opt_value = [1146,1763,707,1221,216,681]


    
    all_runs_best_fitness_for_file = []
    best_value_for_file = []
    best_sol_for_file = []
    fe_found_for_file = []
    feasure_for_file = []
    all_coords_file = []

    for i in range(len(instances)):
        POP_SIZE = 100
        MAX_FE = 350000
        NUM_RUNS = 5

        file_to_run = instances[i]

        all_runs_best_fitness = []

        convergence_history_for_run = []

        overall_best_fitness_for_instance = float('inf')
        overall_best_solution_for_instance = None

        print(f"Esecuzione {NUM_RUNS} run per l'istanza: {file_to_run}")
        for r in range(1, NUM_RUNS + 1):
            print(f"\n***** INIZIO RUN {r}/{NUM_RUNS} *****")

            best_fit, fe_found, best_sol_run, coords , convergence_history = HGA(file_to_run, POP_SIZE, MAX_FE, fe_plot_target=35000)
            best_sol_for_file.append(best_sol_run)
            #print("h ",convergence_history)
            convergence_history_for_run.append(convergence_history)                                         #5 convergenze history 

            if best_fit is not None:
                all_runs_best_fitness.append(best_fit)
                if best_fit < overall_best_fitness_for_instance:
                    overall_best_fitness_for_instance = best_fit
                    overall_best_solution_for_instance = best_sol_run

                print(f"RISULTATO RUN {r}: {best_fit:.2f} (Trovato a FE: {fe_found})")
            else:
                print(f"Run {r} fallita.")
            fe_found_for_file.append(fe_found)

        all_runs_best_fitness_for_file.append(all_runs_best_fitness)
        all_coords_file.append(coords)
        #print(all_runs_best_fitness_for_file)
        if all_runs_best_fitness:
            results = np.array(all_runs_best_fitness)
            print("\n=============================================")
            print("     RISULTATI file ",i)
            print("=============================================")
            #print(np.min(results),BEST_VALUE, BEST_VALUE)
            print(f"Best: {np.min(results):.2f}")
            print(f"Differenza dal valore ottimo : {(np.min(results)-opt_value[i]) * 100 / opt_value[i]:.2f}%")


            print(f"Mean: {np.mean(results):.2f}")
            print(f"Standard Deviation: {np.std(results):.2f}")
            print(f"Worst: {np.max(results):.2f}  ")
            feasure_for_file.append(format_satisfiability(best_sol_run,DEMANDS,CAPACITY, len(DEMANDS)))
            print("=============================================")



            #print(convergence_history_for_run[0])
            x_value = []
            y_value_min = []
            y_value_mean = []
            y_value_worst = []
    
            for coppia in convergence_history_for_run[np.argmin(results)]:
                x_value.append(coppia[0])
                y_value_min.append(coppia[1])
                y_value_mean.append(coppia[2])
                y_value_worst.append(coppia[3])

            plt.figure(figsize=(12, 8))
            #plt.ylim(bottom=0)
            plt.plot(x_value,y_value_min, "-g",label = "Best")
            plt.plot(x_value,y_value_mean, "-r",label = "Mean")
            #plt.plot(x_value,y_value_worst, "-b", label = "Worst")
            plt.xlabel("FE count")
            plt.ylabel("Fitness value")
            plt.title(file_to_run)
            plt.legend()

 
            """
            if overall_best_solution_for_instance:
                titolo_plot = f"Miglior Soluzione per {file_to_run.split('/')[-1]} | Costo: {np.min(results):.2f}"
                plot_solution(overall_best_solution_for_instance, coords, DEPOT, title=titolo_plot)
            """



        if overall_best_solution_for_instance:
            feasure_for_file.append(
                format_satisfiability(
                    overall_best_solution_for_instance, 
                    DEMANDS, 
                    CAPACITY, 
                    len(DEMANDS)
                )
            )
        else:
            feasure_for_file.append("Nessuna soluzione valida trovata.")

    print("\n\n=============================================")
    print("     RISULTATI FINALI ")
    print("=============================================")
    
    for  i in range(len(all_runs_best_fitness_for_file)):

        all_runs_best_fitness = all_runs_best_fitness_for_file[i]
        best_sol = best_sol_for_file[i]
        feasure = feasure_for_file[i]
        coords = all_coords_file

        if all_runs_best_fitness:
            results = np.array(all_runs_best_fitness)
            print("\n=============================================")
            print("     RISULTATI file ",i)
            print("=============================================")
            print(f"Best: {np.min(results):.2f}/{opt_value[i]}")
            print(f"Differenza dal valore ottimo : {(np.min(results)-opt_value[i]) * 100 / opt_value[i]:.2f}%")

            print(f"Mean: {np.mean(results):.2f}")
            print(f"Standard Deviation: {np.std(results):.2f}")
            print(f"Worst: {np.max(results):.2f}  ")
            print(f"FE mean:{fe_found_for_file} {np.mean(fe_found_for_file)}")
            print(feasure)
            
            print("=============================================")



    for  i in range(len(all_runs_best_fitness_for_file)):
        all_runs_best_fitness = all_runs_best_fitness_for_file[i]

        results = np.array(all_runs_best_fitness)
        print(f"Differenza dal valore ottimo : {(np.min(results)-opt_value[i]) * 100 / opt_value[i]:.2f}%")
    plt.show() 