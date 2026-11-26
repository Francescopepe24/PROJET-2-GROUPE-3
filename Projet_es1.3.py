# -*- coding: utf-8 -*-


import numpy as np
import matplotlib.pyplot as plt


# CORRETTO: la funzione va definita in cima, una volta sola (non dentro il while)
def esatta(x, t):
    w = np.zeros_like(x)
    if t <= 1:
        sx = (x >= -1) & (x <= t)
        w[sx] = (x[sx] + 1) / (t + 1)
        if t < 1:
            dx_ = (x > t) & (x <= 1)
            w[dx_] = (1 - x[dx_]) / (1 - t)
    else:
        xc = -1 + np.sqrt(2 * (t + 1))
        sx = (x >= -1) & (x < xc)
        w[sx] = (x[sx] + 1) / (t + 1)
    return w


x1, x2 = -2, 4
Nx = 601
dx = (x2 - x1) / (Nx - 1)
x = np.linspace(x1, x2, Nx)
CFL = 0.7


w = np.maximum(1 - np.abs(x), 0)
w_past = w.copy()
w_new = np.zeros(Nx)
w_ext = w.copy()
plt.figure(figsize=(9, 4.5))
plt.subplots_adjust(right=0.75)
plt.plot(x, w_past, 'ro', label='numérique')
plt.plot(x, w_ext, 'k-', label='exact')
plt.title('t=0')
plt.xlabel('x')
plt.ylabel('w')
plt.legend(fontsize=9)
plt.grid()
plt.show()


T = 7
t = 0
tempi = []      # i tempi
pos = [] 
while t < T:                                   # prima sapevi prima quanti passi fare (Nt) adesso deltat cambia
    dt = CFL * dx / np.max(np.abs(w_past))     # adesso avanziamo finche arriviamo a T
    if t + dt > T:
        dt = T - t
    s = dt / dx
    for j in range(0, Nx):
        if j == 0:                    # nel progetto 1 la gaussiana usciva da destra e rientrava da sinistra. Qui non ha senso, ai bordi la soluzione vale 0, quindi basta copiare la cella stessa
            w_1 = w_past[1]
            w_2 = w_past[0]           # la vicina a sinistra è la cella stessa
        elif j == Nx - 1:
            w_1 = w_past[Nx - 1]      # la vicina a destra è la cella stessa
            w_2 = w_past[j - 1]
        else:
            w_1 = w_past[j + 1]
            w_2 = w_past[j - 1]
        # CORRETTO: a_j e w_new[j] spostati DENTRO il for (prima erano fuori)
        a_piu = 0.5 * (w_1 + w_past[j])    
        a_meno = 0.5 * (w_past[j] + w_2)              # velocita nella cella j = valore di u nella cella j
        w_new[j] = (w_past[j]
                    - s/2 * (a_meno + abs(a_meno)) * (w_past[j] - w_2)
                    - s/2 * (a_piu - abs(a_piu)) * (w_1 - w_past[j]))
    w_past = w_new.copy()             # una volta per passo di tempo: dentro il while, fuori dal for
    t = t + dt
    if t >= 1:                               # lo shock esiste solo da t = 1
        tempi.append(t)
        pos.append(x[np.argmax(w_past)])       # posizione dello shock
tempi = np.array(tempi)
pos = np.array(pos)

# velocità numerica: spostamento dello shock ogni 0.2 di tempo
tt = np.arange(1, T + 1e-9, 0.2)            # tempi 1, 1.2, 1.4, ...
pp = np.interp(tt, tempi, pos)              # posizione dello shock a quei tempi
             # tempo a metà di ogni intervallo

# velocità esatta (punto 1.1)
v_num = np.gradient(pp, tt)              # velocità in ogni tempo di tt
v_ex = 1 / np.sqrt(2 * (tt + 1))         # stessi tempi

plt.figure(figsize=(9, 4.5))
plt.plot(tt, v_ex, 'k-', label='exacte  s = 1/√(2(t+1))')
plt.plot(tt, v_num, 'ro-', label='numérique')
plt.title(f"Vitesse du choc - Nx = {Nx}, dx = {dx:.3f}, CFL = {CFL}")
plt.xlabel('t')
plt.ylabel('vitesse du choc s')
plt.legend()
plt.grid()
plt.show()

# CORRETTO: grafico fuori dal while (una volta sola, alla fine) e w_ext calcolato con esatta
w_ext = esatta(x, t)
print("area numerica =", np.sum(w_past) * dx, " (esatta = 1)")
plt.figure(figsize=(9, 4.5))
plt.subplots_adjust(right=0.75)
plt.plot(x, w, 'b--', label='initiale (t = 0)')
plt.plot(x, w_ext, 'k-', label='exact')
plt.plot(x, w_past, 'r-', label='numérique')
plt.title(f"t = {t:.2f}, Nx = {Nx}, dx = {dx:.3f}, CFL = {CFL}")
plt.xlabel('x')
plt.ylabel('w')
plt.legend(fontsize=9)
plt.grid()
plt.show()