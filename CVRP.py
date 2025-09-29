import vrplib
import math
import matplotlib.pyplot as plt
import numpy as np

# Leggi l'istanza dal file
file_path = r"test/Set_A/A-n45-k7.vrp"
instance = vrplib.read_instance(file_path)

# Accedi ai dati principali
coords = instance['node_coord']      # array di coordinate (nodi)
demands = instance['demand']         # array di domande
capacity = instance['capacity']      # capacità veicolo
depot = instance['depot']            # indice del deposito (di solito 0)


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
    np.set_printoptions(threshold=np.inf, linewidth=300)
    arr = np.array(matrice)

    # Arrotonda a 1 cifra decimale
    arr_rounded = np.around(arr, decimals=1)

    # Stampa compatta della matrice arrotondata
    print(arr_rounded)


matrice_distance = calcola_matrice_distanze(coords)

plot(coords)
print_matrix(matrice_distance)