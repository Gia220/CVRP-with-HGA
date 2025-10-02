import vrplib
import math
import matplotlib.pyplot as plt
import re
import random
import numpy as np
import copy

# Leggi l'istanza dal file
import numpy as np  # serve solo per il controllo del tipo

def load_file(file_path):
    instance = vrplib.read_instance(file_path)
    coords = instance['node_coord']
    demands = instance['demand']
    capacity = instance['capacity']
    depot = instance['depot']
    comment = instance['comment']
    match = re.search(r'Min no of trucks:\s*(\d+)', comment)
    n_trk = int(match.group(1)) if match else 1

    # Conversione in tipi Python standard
    # coords e demands sono array NumPy: converti in lista di tuple e lista di int
    coords = [tuple(map(float, c)) for c in coords.tolist()] if hasattr(coords, 'tolist') else coords
    demands = [int(d) for d in demands.tolist()] if hasattr(demands, 'tolist') else demands
    # capacity è uno scalare NumPy: converti in int
    capacity = int(capacity) if hasattr(capacity, 'item') else capacity
    # depot può essere array NumPy o lista: estrai l'indice come int
    if isinstance(depot, (list, np.ndarray)):
        depot = int(depot[0])
    else:
        depot = int(depot)

    return coords, demands, capacity, depot, n_trk


def calcola_matrice_distanze(coords):                   #Restituisce la matrice delle distanze euclidee tra tutti i punti
    
    n = len(coords)
    matrice = [[0.0 for _ in range(n)] for _ in range(n)]
    for i in range(n):
        for j in range(n):
            xi, yi = coords[i]
            xj, yj = coords[j]
            matrice[i][j] = math.hypot(xi - xj, yi - yj)            #calcola la distanza euclidea tra due punti
    return matrice

def plot(coords):
    x, y = zip(*coords)


    plt.plot(x, y, ".g")

    plt.xlabel("X")
    plt.ylabel("Y")
    for i, (xi, yi) in enumerate(coords, start=1):
        plt.text(xi, yi, str(i), fontsize=12, ha="right", va="bottom", color="black")

    plt.grid(True)
    plt.show() 

def print_matrix(matrice):
# Arrotonda e stampa la matrice senza NumPy
    for row in matrice:
        print(' '.join(f"{round(x, 1):.1f}" for x in row))


def crea_popolazione_iniziale(demands, n_trk, capacity, depot=0):
    rotte = [[] for _ in range(n_trk)]          #creo una lista di liste una per ogni trk

    current_load = [0]*n_trk        #carico corrente dei trk
    idx = 0
    for cliente in range(1, len(demands)):
        domanda = demands[cliente]
        # Prova ad assegnare il cliente a un veicolo che ha spazio
        while domanda + current_load[idx] > capacity:
            idx += 1
        rotte[idx].append(cliente)
        current_load[idx] += domanda
    return rotte

def crea_individuo_random(demands, n_trk, capacity, max_retry=10):
    # Crea la lista dei clienti da servire escludendo il deposito (nodo 0)
    clienti = list(range(1, len(demands)))  
    retry = 0
    
    # Prova a generare una soluzione valida al massimo max_retry volte
    while retry < max_retry:
        # Mischia casualmente l’ordine dei clienti
        random.shuffle(clienti)
        
        # Inizializza la lista delle rotte (una per veicolo), ognuna vuota
        rotte = [[] for _ in range(n_trk)]
        
        # Inizializza i carichi correnti dei veicoli a zero
        carichi = [0] * n_trk
        
        # Indice per ciclare tra i veicoli
        idx = 0
        
        # Insieme che tiene traccia dei clienti già assegnati
        assegnati = set()
        
        # Per ogni cliente nella lista mescolata
        for cliente in clienti:
            domanda = demands[cliente]  # domanda di quel cliente
            inserito = False  # flag per controllare se il cliente è stato inserito
            
            # Prova ad inserire il cliente in uno dei veicoli, controllando la capacità
            for _ in range(n_trk):
                if carichi[idx] + domanda <= capacity:
                    rotte[idx].append(cliente)   # assegna il cliente alla rotta del veicolo idx
                    carichi[idx] += domanda      # aggiorna il carico del veicolo
                    inserito = True
                    break
                idx = (idx + 1) % n_trk  # passa al veicolo successivo (ciclo circolare)
            
            if inserito:
                assegnati.add(cliente)  # aggiungi cliente agli assegnati
            else:
                # Se non è stato possibile inserire il cliente, interrompi e riprova
                break
        
        # Se sono stati assegnati tutti i clienti, restituisci la soluzione
        if len(assegnati) == len(clienti):
            return rotte
        
        # Altrimenti incrementa il contatore retry e riprova
        retry += 1

def crea_popolazione_random(demands, n_trk, capacity, size):
    return [crea_individuo_random(demands, n_trk, capacity) for _ in range(size)]

def fitness(rotte, matrice_distanze, depot=0):
    totale = 0.0
    for rotta in rotte:
        if not rotta:
            continue  # camion inutilizzato
        # Il camion parte dal deposito, visita tutti i clienti, e torna al deposito
        percorso = [depot] + rotta + [depot]                    # 0 rotta 0             iniza e finisce nel deposito
        for i in range(len(percorso) - 1):  
            totale += matrice_distanze[percorso[i]][percorso[i+1]]
    return totale

def stampa_capienza_popolazione(popolazione, demands):
    for i, individuo in enumerate(popolazione):
        print(f"Individuo {i}:")
        for j, rotta in enumerate(individuo):
            carico = sum(demands[cliente] for cliente in rotta)
            print(f"  Camion {j}: carico = {carico}")
        print()  # riga vuota tra individui

import random

def crossover_route_based(parent1, parent2, capacity, demands):
    n_trk = len(parent1)

    # 1) Scegli metà rotte dal parent1, le altre sono vuote
    chosen = set(random.sample(range(n_trk), k=max(1, n_trk // 2)))
    child = [list(parent1[i]) if i in chosen else [] for i in range(n_trk)]

    # Calcola carico corrente delle rotte scelte
    loads = [sum(demands[c] for c in r) for r in child]
    assigned = set(c for r in child for c in r)

    # 2) Completa con i clienti delle rotte del secondo genitore che non sono già assegnati
    for r_idx in range(n_trk):
        for c in parent2[r_idx]:
            if c in assigned:
                continue
            if loads[r_idx] + demands[c] <= capacity:
                child[r_idx].append(c)
                loads[r_idx] += demands[c]
                assigned.add(c)

    # 3) Se ci sono clienti non ancora assegnati, inseriscili dove possibile
    all_clients = set(range(1, len(demands)))  # Assumendo che il deposito sia nodo 0
    missing = [c for c in all_clients if c not in assigned]
    for c in missing:
        # Ordina i camion per carico crescente (priorità a quelli con più spazio)
        for r_idx in sorted(range(n_trk), key=lambda i: loads[i]):
            if loads[r_idx] + demands[c] <= capacity:
                child[r_idx].append(c)
                loads[r_idx] += demands[c]
                assigned.add(c)
                break

    return child


def mutate(individuo, demands, capacity, prob=0.2):
    ind = copy.deepcopy(individuo)
    if random.random() > prob:
        return ind  # niente mutazione nella maggior parte dei casi
    # Scegli due rotte diverse (non vuote)
    trk_idx = [i for i, r in enumerate(ind) if r]
    if len(trk_idx) < 2:
        return ind
    camion1, camion2 = random.sample(trk_idx, 2)
    if not ind[camion1] or not ind[camion2]:
        return ind
    # Scegli un cliente a caso da ciascuna e prova lo swap
    c1 = random.choice(ind[camion1])
    c2 = random.choice(ind[camion2])
    carico1 = sum(demands[c] for c in ind[camion1])
    carico2 = sum(demands[c] for c in ind[camion2])
    new_carico1 = carico1 - demands[c1] + demands[c2]
    new_carico2 = carico2 - demands[c2] + demands[c1]
    if new_carico1 <= capacity and new_carico2 <= capacity:
        ind[camion1][ind[camion1].index(c1)] = c2
        ind[camion2][ind[camion2].index(c2)] = c1
    return ind


def two_opt(route, matrice_distanze, depot=0):
    best = route[:]
    improved = True
    while improved:
        improved = False
        for i in range(1, len(route) - 2):
            for j in range(i + 1, len(route)):
                if j - i == 1: continue  # segmenti adiacenti: salta
                new_route = route[:i] + route[i:j][::-1] + route[j:]
                old_dist = (
                    matrice_distanze[depot][route[0]] +
                    sum(matrice_distanze[route[k]][route[k + 1]] for k in range(len(route) - 1)) +
                    matrice_distanze[route[-1]][depot]
                )
                new_dist = (
                    matrice_distanze[depot][new_route[0]] +
                    sum(matrice_distanze[new_route[k]][new_route[k + 1]] for k in range(len(route) - 1)) +
                    matrice_distanze[new_route[-1]][depot]
                )
                if new_dist < old_dist:
                    best = new_route[:]
                    improved = True
        route = best[:]
    return best


def local_search_solution(solution, matrice_distanze, depot=0):
    return [two_opt(rotta, matrice_distanze, depot) if len(rotta) >= 3 else rotta for rotta in solution]





file_path = r"test\Set_P\P-n20-k2.vrp"
file_path = r"test\Set_P\P-n101-k4.vrp"
#file_path = r"test\Set_B\B-n56-k7.vrp"
#file_path = r"test\Set_B\B-n78-k10.vrp"
file_path = r"test/Set_A/A-n45-k7.vrp"
file_path = r"test\Set_A\A-n80-k10.vrp"


coords, demands, capacity, depot, n_trk = load_file(file_path)

matrice_distanze = calcola_matrice_distanze(coords)                 #matrice delle distanze
#rotte = crea_popolazione_iniziale(demands,n_trk,capacity,depot)    
#print(rotte)
popolazione = crea_popolazione_random(demands,n_trk,capacity,100)         #100 rotte random 
#print(rotte)

MAX_FE = 350000 
fe_count = 0

for i in range(35000):
    # calcola la fitness per tutta la popolazione
    fitness_pop = [fitness(individuo, matrice_distanze, depot) for individuo in popolazione]
    #print("fitness in ordine",sorted(fitness_pop))
    sorted_fitness = sorted(fitness_pop)
    min_fit = sorted_fitness[0]
    max_fit = sorted_fitness[-1]
    mean_fit = sum(fitness_pop) / len(fitness_pop)

    # trova gli indici dei due individui con fitness minima (cioè soluzione migliore)
    migliori_index = sorted(range(len(fitness_pop)), key=lambda i: fitness_pop[i])[:2]

    # prendi i due migliori individui
    genitore1 = popolazione[migliori_index[0]]
    genitore2 = popolazione[migliori_index[1]]

    # prendi anche la loro fitness, se ti serve
    best_fitness_1 = fitness_pop[migliori_index[0]]
    best_fitness_2 = fitness_pop[migliori_index[1]]
    #print(best_fitness_1,best_fitness_2)
    #print(fitness(crea_individuo_random(demands, n_trk, capacity),matrice_distanze,depot))

    #plot(coords)
    #print_matrix(matrice_distance)

    cild = crossover_route_based(genitore1,genitore2,capacity,demands)
    cild = mutate(cild, demands, capacity, prob=0.2)
    cild = local_search_solution(cild, matrice_distanze, depot)
    cild_fitness = fitness(cild,matrice_distanze,depot)
    if cild_fitness < sorted_fitness[-1]:
        peggior_index = fitness_pop.index(sorted_fitness[-1])
        popolazione[peggior_index] = cild
        #print("fit figlio",fitness(cild,matrice_distanze,depot) )

    print(f"Minimo: {min_fit:.1f}  Massimo: {max_fit:.1f}  Media: {mean_fit:.1f}  Iterazione {i}")
