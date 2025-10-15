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
GREEN = "\033[32m"; RED = "\033[31m"; YELLOW = "\033[33m"; BOLD = "\033[1m"; RESET = "\033[0m" 

# Aggiungi questa funzione per il plotting
def plot_solution(coords, solution, depot_idx, demands, capacity, title="CVRP Solution"):
    """
    Disegna il grafo del CVRP con le rotte.
    """
    plt.figure(figsize=(10, 8))

    # Estrai le coordinate x e y
    x_coords = [c[0] for c in coords]
    y_coords = [c[1] for c in coords]

    # Disegna tutti i nodi
    plt.scatter(x_coords, y_coords, c='blue', s=50, zorder=2) # Tutti i clienti
    
    # Evidenzia il deposito
    plt.scatter(x_coords[depot_idx], y_coords[depot_idx], c='red', s=200, marker='s', zorder=3, label='Depot')
    
    # Annota i clienti con i loro ID (opzionale, utile per piccole istanze)
    for i, (x, y) in enumerate(coords):
        if i == depot_idx:
            plt.annotate(f"D ({i+1})", (x, y), textcoords="offset points", xytext=(5,5), ha='center', color='red', fontsize=10, fontweight='bold')
        else:
            plt.annotate(f"{i+1}", (x, y), textcoords="offset points", xytext=(5,5), ha='center', color='blue', fontsize=8)


    # Disegna le rotte
    for k, route in enumerate(solution):
        if not route: continue
        
        # Costruisci il percorso completo includendo il deposito
        full_route_nodes = [depot_idx] + route + [depot_idx]
        
        # Estrai le coordinate per questa rotta
        route_x = [coords[node][0] for node in full_route_nodes]
        route_y = [coords[node][1] for node in full_route_nodes]
        
        # Scegli un colore casuale per la rotta
        color = plt.cm.get_cmap('tab10', len(solution))(k) # Usa una colormap per colori distinti
        
        # Disegna la linea della rotta
        plt.plot(route_x, route_y, color=color, linewidth=1.5, linestyle='-', marker='o', markersize=4, label=f'Route {k+1}')
        
        # Calcola e stampa il carico della rotta (opzionale)
        current_load = sum(demands[c] for c in route)
        # print(f"Route {k+1} load: {current_load}/{capacity}") # Debugging
        
    plt.title(title)
    plt.xlabel("X Coordinate")
    plt.ylabel("Y Coordinate")
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    plt.axis('equal') # Mantiene le proporzioni per un aspetto corretto
    plt.show()

# --- Il resto del tuo codice ---

def load_file(file_path):
    """Carica l'istanza CVRP dal file .vrp."""
    try:
        instance = vrplib.read_instance(file_path)
    except FileNotFoundError:
        print(f"Errore: File non trovato al percorso {file_path}")
        return None, None, None, None, None, None, None # Aggiunto None per i nuovi ritorni

    coords = instance['node_coord']
    demands = instance['demand']
    capacity = instance['capacity']
    depot = instance['depot']

    # Estrazione del numero minimo di veicoli (Min no of trucks) dal commento se disponibile
    n_trk = 1
    best_value = None
    opt_value = None

    if 'comment' in instance and isinstance(instance['comment'], str):
        m_trk = re.search(r'Min no of trucks:\s*(\d+)', instance['comment'])
        if not m_trk:
            m_trk = re.search(r'No of trucks:\s*(\d+)', instance['comment'])

        m_best = re.search(r'Best value:\s*(\d+)', instance['comment'])
        m_opt = re.search(r'Optimal value:\s*(\d+)', instance['comment'])

        n_trk = int(m_trk.group(1)) if m_trk else 1
        if m_best:
            best_value = int(m_best.group(1))
        if m_opt:
            opt_value = int(m_opt.group(1))

    # Conversione in tipi Python standard per coerenza
    coords = [tuple(map(float, c)) for c in coords.tolist()] if hasattr(coords, 'tolist') else coords
    demands = [int(d) for d in demands.tolist()] if hasattr(demands, 'tolist') else demands
    capacity = int(capacity) if hasattr(capacity, 'item') else capacity
    
    # *** CORREZIONE PER L'INDICE DEL DEPOSITO ***
    if isinstance(depot, (list, np.ndarray)):
        depot = int(depot[0]) - 1 # Converti da 1-based a 0-based
    else:
        depot = int(depot) - 1 # Converti da 1-based a 0-based
    # ******************************************

    return coords, demands, capacity, depot, n_trk, best_value, opt_value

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


def fitness(rotte, matrice_distanze, depot=0, check_fe=True):
    """Calcola la lunghezza totale del percorso, con opzione per non contare FE."""

    global FE_COUNT
    if check_fe:
        FE_COUNT += 1
    
    totale = 0.0
    for rotta in rotte:
        if not rotta: continue
        # Il percorso inizia e finisce al deposito
        percorso = [depot] + rotta + [depot]
        for i in range(len(percorso) - 1):
            totale += matrice_distanze[percorso[i]][percorso[i+1]]
    return totale

def clarke_wright_savings(demands, capacity, matrice_distanze, n_trk, depot=0):
    """
    Implementa l'euristica Clarke and Wright Savings (CWS) per generare una soluzione.
    """
    # I clienti sono da 1 a n_clienti. Se depot è 0, allora i clienti sono range(1, len(demands))
    clienti = list(range(len(demands))) 
    clienti.pop(depot) # Rimuove il deposito dalla lista dei clienti servibili
    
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
        client_node = route[0] 
        routes_map[client_node] = i
        
    current_loads = [demands[c] for c in clienti] # Inizializza con i carichi dei singoli clienti
    
    # 3. Processo di Unione (Merging)
    for saving, i, j in savings:
        # Prende gli indici attuali delle rotte in cui si trovano i e j
        route_i_idx = routes_map.get(i)
        route_j_idx = routes_map.get(j)
        
        # Se uno dei clienti è già stato "fuso" e la sua rotta è vuota, salta
        if route_i_idx is None or route_j_idx is None or \
           not routes[route_i_idx] or not routes[route_j_idx] or \
           route_i_idx == route_j_idx:
            continue
            
        route_i = routes[route_i_idx]
        route_j = routes[route_j_idx]
        
        # Verifica Feasibility: Capacità
        new_load = sum(demands[c] for c in route_i) + sum(demands[c] for c in route_j)
        if new_load > capacity:
            continue
            
        # Verifica Feasibility: Posizione (i e j devono essere terminali)
        # Caso 1: Unione R_i + R_j (i è il finale di R_i, j è l'inizio di R_j)
        can_merge_ij = (route_i[-1] == i and route_j[0] == j)
        
        # Caso 2: Unione R_j + R_i (j è il finale di R_j, i è l'inizio di R_i)
        can_merge_ji = (route_j[-1] == j and route_i[0] == i)

        if can_merge_ij:
            target_idx = route_i_idx 
            removed_idx = route_j_idx
            new_route = route_i + route_j
            absorbed_clients = route_j

        elif can_merge_ji:
            target_idx = route_j_idx 
            removed_idx = route_i_idx 
            new_route = route_j + route_i
            absorbed_clients = route_i
            
        else:
            continue # Impossibile unire in modo feasible CWS
            
        # --- Esegue l'unione e l'aggiornamento dei puntatori ---
        routes[target_idx] = new_route
        routes[removed_idx] = [] # Marca la rotta come "unita"
        
        # Aggiorna la mappa dei clienti
        for c_absorbed in absorbed_clients:
            routes_map[c_absorbed] = target_idx
            
    # Rimuovi le rotte vuote
    final_routes = [r for r in routes if r]
    
    return final_routes

def crea_individuo_random(demands, n_trk, capacity, max_retry=5000):
    """
    Genera una soluzione iniziale “feasible” con esattamente n_trk rotte, 
    assegnando tutti i clienti ai veicoli senza violare la capacità, usando una strategia best-fit e riprovando fino a max_retry volte
    """
    clienti = list(range(len(demands))) 
    clienti.pop(DEPOT) # Esclude il deposito dalla lista dei clienti da assegnare
    
    for _ in range(max_retry):
        random.shuffle(clienti)
        
        rotte = [[] for _ in range(n_trk)]
        carichi = [0] * n_trk
        all_allocated = True
        
        for cliente in clientes:
            domanda = demands[cliente]
            target_idx = -1
            
            min_residual = capacity + 1
            
            for idx in range(n_trk):
                new_load = carichi[idx] + domanda
                if new_load <= capacity:
                    residual = capacity - new_load
                    if residual < min_residual:
                        min_residual = residual
                        target_idx = idx
            
            if target_idx != -1:
                rotte[target_idx].append(cliente)
                carichi[target_idx] += domanda
            else:
                all_allocated = False
                break
        
        if all_allocated:
            return rotte
            
    print(f"ATTENZIONE: Fallita la generazione random Feasible in {n_trk} veicoli dopo {max_retry} tentativi.")
    return None

def crea_popolazione_ibrida(demands, n_trk, capacity, size, split_ratio=0.5):
    """
    Crea la popolazione ibrida: 50% euristica CWS, 50% random.
    """
    pop = []
    cws_size = int(size * split_ratio)
    
    global MATRICE_DISTANZE, DEPOT 

    base_cws_solution = clarke_wright_savings(demands, capacity, MATRICE_DISTANZE, n_trk, DEPOT)
    if base_cws_solution:
        # Assicurati che CWS generi n_trk rotte (o meno, che poi vengono riempite)
        base_cws_solution = normalize_routes_count(base_cws_solution, n_trk)
        # Il repair è cruciale dopo il CWS e la normalizzazione
        base_cws_solution = repair_capacity(base_cws_solution, demands, capacity, MATRICE_DISTANZE, DEPOT)
        pop.append(base_cws_solution)
        for _ in range(cws_size - 1):
            mutated_cws = mutate(base_cws_solution, demands, capacity, prob_mutation=0.2)
            mutated_cws = repair_capacity(mutated_cws, demands, capacity, MATRICE_DISTANZE, DEPOT)
            pop.append(mutated_cws)
    else:
        cws_size = 0 # Se CWS fallisce, non contribuisce
    
    random_size = size - len(pop)
    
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
    # Rimuovi rotte vuote che potrebbero essere il risultato di un merging incompleto o un'istanza piccola
    routes = [r for r in routes if r]

    # Se ci sono più rotte del consentito, uniscile
    if len(routes) > n_trk:
        # Ordina le rotte per carico decrescente, per spostare i clienti dalle rotte più piccole
        # Questo è un approccio per "consolidare" i clienti
        sorted_routes_by_load = sorted(routes, key=lambda r: sum(DEMANDS[x] for x in r), reverse=True)
        
        # La base sono le prime n_trk rotte
        base_routes = sorted_routes_by_load[:n_trk]
        
        # Distribuisci i clienti dalle rotte in eccesso
        for extra_route in sorted_routes_by_load[n_trk:]:
            for client in extra_route:
                # Trova la rotta in base_routes che può prendere il cliente con il minor impatto
                # O la rotta con più spazio disponibile
                best_target_route_idx = -1
                max_remaining_capacity = -1
                
                for i, r_base in enumerate(base_routes):
                    current_load = sum(DEMANDS[c] for c in r_base)
                    if current_load + DEMANDS[client] <= CAPACITY:
                        remaining_capacity = CAPACITY - (current_load + DEMANDS[client])
                        if remaining_capacity > max_remaining_capacity:
                            max_remaining_capacity = remaining_capacity
                            best_target_route_idx = i
                
                # Se non c'è una rotta "best-fit" (ovvero nessuna rotta ha spazio)
                # Forzalo nella rotta meno carica (violando la capacità, il repair_capacity lo sistemerà)
                if best_target_route_idx == -1:
                    # Fallback: trova la rotta con il carico attuale minimo per forzare l'inserimento
                    best_target_route_idx = min(range(len(base_routes)), key=lambda i: sum(DEMANDS[x] for x in base_routes[i]))
                
                base_routes[best_target_route_idx].append(client)
        
        routes = base_routes
    
    # Se ci sono meno rotte del richiesto, aggiungi rotte vuote
    while len(routes) < n_trk:
        routes.append([])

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
    assert all(0 <= c < n_nodes for c in assegnati), f"Indice cliente fuori range. Trovato: {sorted(list(set(c for c in assegnati if c < 0 or c >= n_nodes)))}"
    assert depot not in assegnati, f"Il deposito ({depot}) non deve comparire nelle rotte."
    assert len(assegnati) == len(set(assegnati)), f"Clienti duplicati in rotte: {sorted(list(c for c in set(assegnati) if assegnati.count(c) > 1))}"
    assert set(assegnati) == clienti, f"Clienti non assegnati o mancanti. Mancanti: {sorted(list(clienti - set(assegnati)))}, Extra: {sorted(list(set(assegnati) - clienti))}"
    assert all(sum(demands[c] for c in r) <= capacity for r in solution), f"Capacità violata in una o più rotte. Carichi: {[sum(demands[c] for c in r) for r in solution]}, Capacità: {capacity}"

def HGA(file_path, pop_size, max_fe=350000): # Rimosso fe_plot_target perché l'assert va fuori
    global FE_COUNT, MATRICE_DISTANZE, DEMANDS, CAPACITY, DEPOT, BEST_VALUE, OPT_VALUE, COORDS_GLOBAL
    FE_COUNT = 0

    # 1) Caricamento dati
    coords, demands, capacity, depot, n_trk, BEST_VALUE, OPT_VALUE = load_file(file_path)
    if coords is None:
        return None, None, None, None # Aggiunto None per coords_global
    
    COORDS_GLOBAL = coords # Salva coords per il plotting finale
    MATRICE_DISTANZE = calcola_matrice_distanze(coords)
    DEMANDS = demands
    CAPACITY = capacity
    DEPOT = depot

    # 2) Popolazione iniziale
    popolazione = crea_popolazione_ibrida(demands, n_trk, capacity, pop_size, 0.5)
    if not popolazione:
        print("Errore: Impossibile creare popolazione iniziale valida.")
        return None, None, None, None

    # 3) Inizializzazione valutazioni
    fitness_pop = [fitness(ind, MATRICE_DISTANZE, DEPOT) for ind in popolazione]

    # Best tracking
    best_overall_fitness = min(fitness_pop)
    best_fe_found = FE_COUNT
    best_sol_current_run = copy.deepcopy(popolazione[int(np.argmin(fitness_pop))]) # La migliore soluzione di QUESTA run

    print(f"--- Run HGA Iniziata ({max_fe} FE) ---")
    while FE_COUNT < max_fe:
        # Selezione elitista (estraggo 2 dai k migliori )
        sorted_indices = sorted(range(len(fitness_pop)), key=lambda i: fitness_pop[i])
        k = max(2, int(pop_size * 0.1)) # Almeno 2 genitori, max 10% della pop
        
        # Gestione caso in cui k sia troppo grande per i genitori disponibili
        if len(sorted_indices) < 2:
            print("Errore: Popolazione troppo piccola per selezione genitori.")
            break
        
        # Assicurati che random.sample non estragga più elementi di quanti disponibili
        num_to_sample = min(k, len(sorted_indices))
        if num_to_sample < 2: # Se non ci sono almeno 2 elementi, non possiamo campionare
            # Potresti voler implementare un fallback o terminare la run
            print(f"ATTENZIONE: Non abbastanza individui ({len(sorted_indices)}) per la selezione elitista. k={k}. Termino run.")
            break

        idx_g1, idx_g2 = random.sample(range(num_to_sample), 2) # Estrai indici unici
        genitore1 = popolazione[sorted_indices[idx_g1]]
        genitore2 = popolazione[sorted_indices[idx_g2]]


        # Crossover
        child = crossover_route_based(genitore1, genitore2, CAPACITY, DEMANDS)

        # Mutazione
        child = mutate(child, DEMANDS, CAPACITY, prob_mutation=0.2)

        # Local Search (critico per l'HGA)
        child = local_search_solution(child, DEMANDS, CAPACITY, MATRICE_DISTANZE, DEPOT)
        
        # Repair Capacity (dopo Local Search, perché LS non garantisce feasibility sui carichi)
        child = repair_capacity(child, DEMANDS, CAPACITY, MATRICE_DISTANZE, DEPOT) 
        
        # Valutazione figlio
        child_fitness = fitness(child, MATRICE_DISTANZE, DEPOT)

        # Sostituzione del peggiore
        worst_idx = sorted_indices[-1] # L'indice del peggiore nella popolazione corrente
        if child_fitness < fitness_pop[worst_idx]:
            popolazione[worst_idx] = child
            fitness_pop[worst_idx] = child_fitness
            
            # Aggiorna il best_overall_fitness e best_sol_current_run
            if child_fitness < best_overall_fitness:
                best_overall_fitness = child_fitness
                best_fe_found = FE_COUNT
                best_sol_current_run = copy.deepcopy(child) # Aggiorna la migliore soluzione

    print(f"--- Run Terminata a {FE_COUNT} FE. Miglior Fitness Trovato: {best_overall_fitness:.2f} ---")
    
    # Restituisce anche le coordinate per il plotting
    return best_overall_fitness, best_fe_found, best_sol_current_run, coords

def format_satisfiability(solution, demands, capacity, n_nodes, depot=0, name=""):
    ok = True
    issues = []

    expected = set(range(n_nodes)) - {depot}
    seen = [c for r in solution for c in r]
    
    if depot in seen:
        ok = False
        issues.append(f"Il deposito ({depot}) compare dentro le rotte.")
    
    out_of_range = [c for c in seen if c < 0 or c >= n_nodes]
    if out_of_range:
        ok = False
        issues.append(f"Trovati indici cliente fuori range: {sorted(list(set(out_of_range)))}.")
    
    duplicates = [c for c in set(seen) if seen.count(c) > 1]
    if duplicates:
        ok = False
        issues.append(f"Clienti duplicati in rotte: {sorted(duplicates)}.")
    
    missing = expected - set(seen)
    extra = set(seen) - expected
    if missing:
        ok = False
        issues.append(f"Clienti mancanti: {sorted(list(missing))}.")
    if extra:
        ok = False
        issues.append(f"Clienti extra/sconosciuti: {sorted(list(extra))}.")

    cap_viol = []
    for idx, r in enumerate(solution):
        load = sum(demands[c] for c in r)
        if load > capacity:
            ok = False
            cap_viol.append(f"rotta {idx} (clienti: {r}): load={load} > Q={capacity}")

    if cap_viol:
        issues.append("Capacità violata in:\n" + "".join(f"    - {m}\n" for m in cap_viol))


    if ok:
        return f"{GREEN} Feasure: OK {RESET} — tutti i clienti serviti una volta e capacità rispettata su {len(solution)} rotte.\n"
    else:
        details = "".join(f"  - {m}\n" for m in issues)
        return f"{RED} Feasure: FAIL {RESET}\n{details}"


if __name__ == '__main__':
    instances = [
        r"test\Set_A\A-n45-k7.vrp",
        r"test\Set_A\A-n80-k10.vrp",
        r"test\Set_B\B-n56-k7.vrp",
        r"test\Set_B\B-n78-k10.vrp",
        r"test\Set_P\P-n20-k2.vrp",
        r"test\Set_P\P-n101-k4.vrp",
    ]

    all_runs_best_fitness_for_file = []
    best_value_for_file = []
    opt_value_for_file = []
    feasure_for_file = []
    
    # Variabili per tracciare la migliore soluzione complessiva per tutte le istanze per il plotting
    COORDS_GLOBAL = None # Sarà aggiornato dalla funzione HGA

    for i in range(len(instances)):
        POP_SIZE = 100
        MAX_FE = 350000
        NUM_RUNS = 5

        file_to_run = instances[i]

        all_runs_best_fitness = []
        
        # Variabili per tracciare la migliore soluzione di questa istanza
        overall_best_fitness_for_instance = float('inf')
        overall_best_solution_for_instance = None
        current_instance_coords = None # Per salvare le coordinate dell'istanza corrente

        print(f"Esecuzione {NUM_RUNS} run per l'istanza: {file_to_run}")
        for r in range(1, NUM_RUNS + 1):
            print(f"\n***** INIZIO RUN {r}/{NUM_RUNS} *****")
            best_fit, fe_found, best_sol_run, coords_from_run = HGA(file_to_run, POP_SIZE, MAX_FE)
            
            if best_fit is not None:
                all_runs_best_fitness.append(best_fit)
                
                if best_fit < overall_best_fitness_for_instance:
                    overall_best_fitness_for_instance = best_fit
                    overall_best_solution_for_instance = best_sol_run
                    current_instance_coords = coords_from_run # Salva le coordinate con la migliore soluzione
                
                print(f"RISULTATO RUN {r}: {best_fit:.2f} (Trovato a FE: {fe_found})")
            else:
                print(f"Run {r} fallita.")
        
        all_runs_best_fitness_for_file.append(all_runs_best_fitness)
        
        if all_runs_best_fitness:
            results = np.array(all_runs_best_fitness)
            print("\n=============================================")
            print(f"     RISULTATI file {i+1}: {file_to_run.split('/')[-1]}     ")
            print("=============================================")
            print(f"Best: {np.min(results):.2f}")
            if BEST_VALUE is not None and BEST_VALUE != 0 : print(f"Differenza dal valore migliore : {(np.min(results)-BEST_VALUE) * 100 / BEST_VALUE:.2f}%")
            if OPT_VALUE is not None and OPT_VALUE != 0: print(f"Differenza dal valore ottimo : {(np.min(results)-OPT_VALUE) * 100 / OPT_VALUE:.2f}%")

            best_value_for_file.append(BEST_VALUE)
            opt_value_for_file.append(OPT_VALUE)

            print(f"Mean: {np.mean(results):.2f}")
            print(f"Standard Deviation: {np.std(results):.2f}")
            print(f"Worst: {np.max(results):.2f}  ")
            
            # Ora la validazione e il plot sulla *vera* migliore soluzione di questa istanza
            if overall_best_solution_for_instance:
                validity_report = format_satisfiability(
                    overall_best_solution_for_instance, 
                    DEMANDS, # Usa DEMANDS globali che vengono aggiornati da load_file
                    CAPACITY, # Usa CAPACITY globale
                    len(current_instance_coords), # Usa le coordinate salvate
                    DEPOT # Usa DEPOT globale
                )
                feasure_for_file.append(validity_report)
                print(validity_report)

                # Chiamata al plotting per la migliore soluzione di questa istanza
                plot_solution(
                    current_instance_coords, 
                    overall_best_solution_for_instance, 
                    DEPOT, 
                    DEMANDS, 
                    CAPACITY, 
                    title=f"Best Solution for {file_to_run.split('/')[-1]} (Cost: {overall_best_fitness_for_instance:.2f})"
                )
                
            else:
                feasure_for_file.append("Nessuna soluzione valida per il plotting in questa istanza.")
                print("Nessuna soluzione valida per il plotting in questa istanza.")

            print("=============================================")


    print("\n\n=============================================")
    print("      RISULTATI FINALI COMPLESSIVI         ")
    print("=============================================")
    
    for i in range(len(all_runs_best_fitness_for_file)):
        all_runs_best_fitness = all_runs_best_fitness_for_file[i]
        best_value = best_value_for_file[i]
        opt_value = opt_value_for_file[i]
        feasure = feasure_for_file[i] # Questo sarà il report di validità della migliore soluzione di quell'istanza

        if all_runs_best_fitness:
            results = np.array(all_runs_best_fitness)
            print("\n=============================================")
            print(f"     RISULTATI file {i+1}: {instances[i].split('/')[-1]}     ")
            print("=============================================")
            print(f"Best: {np.min(results):.2f}")
            if best_value is not None and best_value != 0 : print(f"Differenza dal valore migliore : {(np.min(results)-best_value) * 100 / best_value:.2f}%")
            if opt_value is not None and opt_value != 0: print(f"Differenza dal valore ottimo : {(np.min(results)-opt_value) * 100 / opt_value:.2f}%")

            print(f"Mean: {np.mean(results):.2f}")
            print(f"Standard Deviation: {np.std(results):.2f}")
            print(f"Worst: {np.max(results):.2f}  ")
            print(feasure) # Stampa il report di validità già generato
            
            print("=============================================")

    # Rimuovi l'assert_soluzione_valida dal HGA loop, non serve più li
    # e potrebbe dare errori se non c'è una soluzione valida a 35k FE
    # e poi se ne trova una valida DOPO, quella valida a 35k non è importante