"""
Projet informatique n°2 - Exercice 2 : modèle de trafic routier (LWR)

    d(rho)/dt + d(f(rho))/dx = 0        con    f(rho) = um * rho * (1 - rho/rho_m)
"""

import numpy as np
import matplotlib.pyplot as plt

# %% ===========================================================================
# 0. PARAMETRI, FUNZIONI DI BASE E SOLUTORE     

# parametri fisici: li prendiamo adimensionali (um = rho_m = 1). 
um = 1.0
rho_m = 1.0
f_max = um * rho_m / 4          # capacità della strada

# dominio e posizione della discontinuità iniziale 
x1, x2 = 0.0, 1.0
x0 = 0.5


def flusso(rho):
    # flusso f = rho*u
    return um * rho * (1 - rho / rho_m)


def vel_caratt(rho):
    #  a(rho) = df/drho
    return um * (1 - 2 * rho / rho_m)


def flusso_num(rho_L, rho_R, harten=False, eps_testo=False):
    a_L = vel_caratt(rho_L)
    a_R = vel_caratt(rho_R)
    # a_{j+1/2}: media aritmetica 
    a_mezzo = 0.5 * (a_L + a_R)
    a_abs = abs(a_mezzo)

    if harten:
        # correzione d'entropia di Harten 
        eps =np.sqrt( max(0.0, a_mezzo - a_L, a_R - a_mezzo))
        if a_abs < eps:              
            a_abs = 0.5 * (a_mezzo ** 2 / eps + eps)

    return 0.5 * (flusso(rho_L) + flusso(rho_R)) - 0.5 * a_abs * (rho_R - rho_L)


def schema_upwind(rho_0, dx, T, CFL, harten=False, eps_testo=False):
    Nx = len(rho_0)
    rho_past = rho_0.copy()
    rho_new = np.zeros(Nx)
    F = np.zeros(Nx + 1)         
    t = 0.0
    n = 0
    flux_bordi = 0.0             

    while t < T:                 
        # per il CFL la cella con la velocità caratteristica più grande e si usa quella come riferimento
        a_max = np.max(np.abs(vel_caratt(rho_past)))
        if a_max < 1e-12:       
            a_max = 1e-12
        dt = CFL * dx / a_max
        if t + dt >= T:          
            dt = T - t
            t = T
        else:
            t = t + dt
        s = dt / dx

        # bordi: gradiente nullo, cioè cella fantasma uguale alla cella di bordo.
        # Con due stati uguali il flusso numerico vale semplicemente f(rho).
        F[0] = flusso(rho_past[0])
        F[Nx] = flusso(rho_past[Nx - 1])
        # interfacce interne: tra la cella j-1 (sinistra) e la cella j (destra)
        for j in range(1, Nx):
            F[j] = flusso_num(rho_past[j - 1], rho_past[j], harten, eps_testo)

        # aggiornamento conservativo
        for j in range(0, Nx):
            rho_new[j] = rho_past[j] - s * (F[j + 1] - F[j])

        flux_bordi = flux_bordi + dt * (F[0] - F[Nx])    # flusso entrante a sinistra - uscente a destra
        rho_past = rho_new.copy()                        # una volta per passo di tempo: dentro il while, fuori dai for
        n = n + 1

    return rho_past, n, flux_bordi


def esatta(x, t, x0, rho_l, rho_r):
    # soluzione esatta del problema di Riemann (stato sinistro rho_l, destro rho_r, salto in x0)
    if t == 0:
        return np.where(x < x0, rho_l, rho_r)
    if rho_l < rho_r:
        # URTO (caratteristiche convergenti): velocità di Rankine-Hugoniot
        s = um * (1 - (rho_l + rho_r) / rho_m)
        return np.where(x - x0 < s * t, rho_l, rho_r)
    else:
        # DETENTE (caratteristiche divergenti): ventaglio centrato, a(rho) = xi = (x-x0)/t
        xi = (x - x0) / t
        rho = 0.5 * rho_m * (1 - xi / um)
        rho = np.where(xi <= vel_caratt(rho_l), rho_l, rho)
        rho = np.where(xi >= vel_caratt(rho_r), rho_r, rho)
        return rho


def griglia(Nx):
    # Nx CELLE di volume finito: rho_j è la media sulla cella j, x_j è il suo centro.
    # Con Nx pari l'interfaccia centrale cade esattamente in x0 = 0.5,
    # quindi il salto iniziale sta TRA due celle (importante per l'urto stazionario).
    dx = (x2 - x1) / Nx
    x = x1 + dx * (np.arange(Nx) + 0.5)
    return x, dx


def risolvi(Nx, rho_l, rho_r, T, CFL, harten=False, eps_testo=False):
    # un calcolo completo: griglia, dato iniziale, schema, soluzione esatta, controllo della massa
    x, dx = griglia(Nx)
    rho_0 = np.where(x < x0, rho_l, rho_r)
    rho_num, n_pas, flux_bordi = schema_upwind(rho_0, dx, T, CFL, harten, eps_testo)
    rho_ex = esatta(x, T, x0, rho_l, rho_r)
    # bilancio di massa: variazione dell'integrale = flusso netto dai bordi (deve essere ~1e-16)
    err_mass = dx * np.sum(rho_num) - dx * np.sum(rho_0) - flux_bordi
    return x, rho_0, rho_num, rho_ex, dx, n_pas, err_mass


def pos_urto(x, rho, rho_mid):
    # posizione dell'urto numerico: punto in cui rho attraversa rho_mid (interpolazione lineare)
    for j in range(0, len(x) - 1):
        if (rho[j] - rho_mid) * (rho[j + 1] - rho_mid) <= 0 and rho[j] != rho[j + 1]:
            return x[j] + (rho_mid - rho[j]) * (x[j + 1] - x[j]) / (rho[j + 1] - rho[j])
    return np.nan


def grafico(x, rho_num, rho_ex, titolo, rho_0=None):
    plt.figure(figsize=(9, 4.5))
    plt.subplots_adjust(right=0.75)
    if rho_0 is not None:
        plt.plot(x, rho_0, 'b--', label='initiale (t = 0)')
    plt.plot(x, rho_ex, 'k-', label='exact')
    plt.plot(x, rho_num, 'ro', markersize=3, label='numérique')
    plt.title(titolo)
    plt.xlabel('x')
    plt.ylabel('ρ')
    plt.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=9)
    plt.grid()
    plt.show()


def studio_convergenza(rho_l, rho_r, T, CFL, harten=False, eps_testo=False,
                       lista_N=(50, 100, 200, 400, 800)):
    # errore L1 rispetto alla soluzione esatta e ordine di convergenza p = log2(E_N / E_2N)
    errori = []
    print(f"{'N':>6} {'dx':>10} {'errore L1':>12} {'ordine p':>10}")
    for N in lista_N:
        x, rho_0, rho_num, rho_ex, dx, n_pas, err_mass = risolvi(N, rho_l, rho_r, T, CFL, harten, eps_testo)
        E = dx * np.sum(np.abs(rho_num - rho_ex))
        errori.append(E)
        if len(errori) > 1:
            p = np.log2(errori[-2] / E)
            print(f"{N:6d} {dx:10.5f} {E:12.3e} {p:10.2f}")
        else:
            print(f"{N:6d} {dx:10.5f} {E:12.3e} {'-':>10}")
    return np.array(lista_N), np.array(errori)


# %% ===========================================================================
# 2.2  VALIDAZIONE - URTO con rho_l < rho_r, entrambi > rho_m/2
# ==============================================================================
Nx = 200
CFL = 0.9
T = 0.4
rho_l, rho_r = 0.6 * rho_m, 0.9 * rho_m          # a(rho_l) = -0.2 > a(rho_r) = -0.8 : urto ammissibile

x, rho_0, rho_num, rho_ex, dx, n_pas, err_mass = risolvi(Nx, rho_l, rho_r, T, CFL)

s_ex = um * (1 - (rho_l + rho_r) / rho_m)         # Rankine-Hugoniot
x_urto_ex = x0 + s_ex * T
x_urto_num = pos_urto(x, rho_num, 0.5 * (rho_l + rho_r))
print("---- URTO ----")
print(f"passi di tempo        = {n_pas}")
print(f"velocità esatta s     = {s_ex:.4f}")
print(f"velocità numerica     = {(x_urto_num - x0) / T:.4f}")
print(f"posizione esatta      = {x_urto_ex:.4f}")
print(f"posizione numerica    = {x_urto_num:.4f}")
print(f"errore bilancio massa = {err_mass:.2e}")

grafico(x, rho_num, rho_ex,
        f"Choc - schéma décentré amont, Nx = {Nx}, CFL = {CFL}, T = {T}, ρl = {rho_l}, ρr = {rho_r}",
        rho_0)


# %% ===========================================================================
# 2.2  VALIDAZIONE - DETENTE con rho_l > rho_r, entrambi > rho_m/2
# ==============================================================================
Nx = 200
CFL = 0.9
T = 0.4
rho_l, rho_r = 0.9 * rho_m, 0.6 * rho_m           # a(rho_l) = -0.8 < a(rho_r) = -0.2 : ventaglio, mai a = 0

x, rho_0, rho_num, rho_ex, dx, n_pas, err_mass = risolvi(Nx, rho_l, rho_r, T, CFL)

print("---- DETENTE ----")
print(f"passi di tempo        = {n_pas}")
print(f"ventaglio esatto: x da {x0 + vel_caratt(rho_l) * T:.3f} a {x0 + vel_caratt(rho_r) * T:.3f}")
print(f"errore bilancio massa = {err_mass:.2e}")

grafico(x, rho_num, rho_ex,
        f"Détente - schéma décentré amont, Nx = {Nx}, CFL = {CFL}, T = {T}, ρl = {rho_l}, ρr = {rho_r}",
        rho_0)


# %% ===========================================================================
# 2.2  EFFETTO DEL NUMERO DI CFL SULLO SPESSORE DELL'URTO
# ==============================================================================
Nx = 200
T = 0.4
rho_l, rho_r = 0.6 * rho_m, 0.9 * rho_m

plt.figure(figsize=(9, 4.5))
plt.subplots_adjust(right=0.75)
for CFL, colore in zip([0.3, 0.6, 0.9], ['g', 'b', 'r']):
    x, rho_0, rho_num, rho_ex, dx, n_pas, err_mass = risolvi(Nx, rho_l, rho_r, T, CFL)
    plt.plot(x, rho_num, colore + 'o', markersize=3, label=f'CFL = {CFL}')
plt.plot(x, rho_ex, 'k-', label='exact')
plt.xlim(0.2, 0.45)                  # zoom intorno all'urto (x = 0.3 a T = 0.4)
plt.title(f"Choc - effet du CFL, Nx = {Nx}, T = {T}")
plt.xlabel('x')
plt.ylabel('ρ')
plt.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=9)
plt.grid()
plt.show()


# %% ===========================================================================
# 2.3  URTO STAZIONARIO (s = 0):  condizione  rho_l + rho_r = rho_m   <=>   f(rho_l) = f(rho_r)
# ==============================================================================
Nx = 200
CFL = 0.9
rho_l, rho_r = 0.25 * rho_m, 0.75 * rho_m         # rho_l < rho_m/2 < rho_r, rho_l + rho_r = rho_m

print("---- URTO STAZIONARIO ----")
print(f"s (Rankine-Hugoniot) = {um * (1 - (rho_l + rho_r) / rho_m):.4f}")
print(f"f(rho_l) = {flusso(rho_l):.6f}   f(rho_r) = {flusso(rho_r):.6f}")

plt.figure(figsize=(9, 4.5))
plt.subplots_adjust(right=0.75)
for T, colore in zip([0.1, 0.5, 2.0], ['g', 'b', 'r']):
    x, rho_0, rho_num, rho_ex, dx, n_pas, err_mass = risolvi(Nx, rho_l, rho_r, T, CFL)
    scarto = np.max(np.abs(rho_num - rho_0))      # quanto la soluzione si è mossa rispetto al dato iniziale
    print(f"T = {T:4.1f}  passi = {n_pas:4d}   max|rho^n - rho^0| = {scarto:.2e}")
    plt.plot(x, rho_num, colore + 'o', markersize=3, label=f'numérique T = {T}')
plt.plot(x, rho_0, 'k-', label='exact (stationnaire)')
plt.title(f"Choc stationnaire - schéma décentré amont, Nx = {Nx}, CFL = {CFL}, ρl = {rho_l}, ρr = {rho_r}")
plt.xlabel('x')
plt.ylabel('ρ')
plt.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=9)
plt.grid()
plt.show()


# %% ===========================================================================
# 2.3  STATI SCAMBIATI: la détente centrata che ci si aspetta NON viene riprodotta
# ==============================================================================
Nx = 200
CFL = 0.9
T = 0.5
rho_l, rho_r = 0.75 * rho_m, 0.25 * rho_m         # a(rho_l) = -0.5 < 0 < a(rho_r) = +0.5 : detente transonica

x, rho_0, rho_num, rho_ex, dx, n_pas, err_mass = risolvi(Nx, rho_l, rho_r, T, CFL)

print("---- STATI SCAMBIATI, schema upwind SENZA correzione ----")
print(f"max|rho^n - rho^0|    = {np.max(np.abs(rho_num - rho_0)):.2e}   (0 => lo schema non si muove)")
print(f"errore L1 vs esatta   = {dx * np.sum(np.abs(rho_num - rho_ex)):.4f}")

grafico(x, rho_num, rho_ex,
        f"Détente transsonique SANS correction - Nx = {Nx}, CFL = {CFL}, T = {T}, ρl = {rho_l}, ρr = {rho_r}",
        rho_0)


# %% ===========================================================================
# 2.4  CORREZIONE DI HARTEN SUL CASO SCAMBIATO: confronto senza / con correzione
# ==============================================================================
Nx = 200
CFL = 0.9
T = 0.5
rho_l, rho_r = 0.75 * rho_m, 0.25 * rho_m

x, rho_0, rho_sen, rho_ex, dx, n_pas, err_mass = risolvi(Nx, rho_l, rho_r, T, CFL, harten=False)
x, rho_0, rho_har, rho_ex, dx, n_pas, err_mass = risolvi(Nx, rho_l, rho_r, T, CFL, harten=True)

print("---- Errore L1 vs soluzione esatta ----")
print(f"senza correzione           : {dx * np.sum(np.abs(rho_sen - rho_ex)):.4f}")
print(f"Harten (eps standard)      : {dx * np.sum(np.abs(rho_har - rho_ex)):.4f}")
print(f"errore bilancio massa (Harten) = {err_mass:.2e}")

plt.figure(figsize=(9, 4.5))
plt.subplots_adjust(right=0.75)
plt.plot(x, rho_ex, 'k-', label='exact')
plt.plot(x, rho_sen, 'go', markersize=3, label='sans correction')
plt.plot(x, rho_har, 'ro', markersize=3, label='avec Harten')
plt.title(f"Correction d'Harten - Nx = {Nx}, CFL = {CFL}, T = {T}, ρl = {rho_l}, ρr = {rho_r}")
plt.xlabel('x')
plt.ylabel('ρ')
plt.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=9)
plt.grid()
plt.show()


# %% ===========================================================================
# 2.4  UN PASSO "A MANO" SULL'INTERFACCIA DEL SALTO: perché la correzione sblocca lo schema
# ==============================================================================
rho_L, rho_R = 0.75 * rho_m, 0.25 * rho_m
a_L, a_R = vel_caratt(rho_L), vel_caratt(rho_R)
a_mezzo = 0.5 * (a_L + a_R)
eps = np.sqrt(max(0.0, a_mezzo - a_L, a_R - a_mezzo))
a_mod = 0.5 * (a_mezzo ** 2 / eps + eps) if abs(a_mezzo) < eps else abs(a_mezzo)

print(f"a_L = {a_L:+.3f}   a_R = {a_R:+.3f}   a_(j+1/2) = {a_mezzo:+.3f}")
print(f"eps = {eps:.3f}   |a|_mod = {a_mod:.3f}")
print(f"f(rho_L) = f(rho_R)                = {flusso(rho_L):.4f}")
print(f"flusso upwind SENZA correzione     = {flusso_num(rho_L, rho_R):.4f}")
print(f"flusso upwind CON Harten           = {flusso_num(rho_L, rho_R, harten=True):.4f}")
print(f"f_max = um*rho_m/4 (flusso esatto in x0) = {f_max:.4f}")


# %% ===========================================================================
# 2.4  DETENTE TRANSONICA ASIMMETRICA (punto sonico non al centro del ventaglio)
# ==============================================================================
# Nx = 200
# CFL = 0.9
# T = 0.5
# rho_l, rho_r = 0.9 * rho_m, 0.2 * rho_m           # a(rho_l) = -0.8, a(rho_r) = +0.6

# x, rho_0, rho_sen, rho_ex, dx, n_pas, err_mass = risolvi(Nx, rho_l, rho_r, T, CFL, harten=False)
# x, rho_0, rho_har, rho_ex, dx, n_pas, err_mass = risolvi(Nx, rho_l, rho_r, T, CFL, harten=True)

# print("---- Caso asimmetrico: errore L1 ----")
# print(f"senza correzione : {dx * np.sum(np.abs(rho_sen - rho_ex)):.4f}")
# print(f"con Harten       : {dx * np.sum(np.abs(rho_har - rho_ex)):.4f}")

# plt.figure(figsize=(9, 4.5))
# plt.subplots_adjust(right=0.75)
# plt.plot(x, rho_ex, 'k-', label='exact')
# plt.plot(x, rho_sen, 'go', markersize=3, label='sans correction')
# plt.plot(x, rho_har, 'ro', markersize=3, label='avec Harten')
# plt.title(f"Détente transsonique asymétrique - Nx = {Nx}, CFL = {CFL}, T = {T}, ρl = {rho_l}, ρr = {rho_r}")
# plt.xlabel('x')
# plt.ylabel('ρ')
# plt.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=9)
# plt.grid()
# plt.show()


# %% ===========================================================================
# 2.4  CONVERGENZA SUL CASO TRANSONICO: senza correzione NON converge, con Harten sì
# ==============================================================================
CFL = 0.9
T = 0.5
rho_l, rho_r = 0.75 * rho_m, 0.25 * rho_m

print("---- SENZA correzione ----")
N_a, E_sen = studio_convergenza(rho_l, rho_r, T, CFL, harten=False)
print("---- CON Harten ----")
N_b, E_har = studio_convergenza(rho_l, rho_r, T, CFL, harten=True)

plt.figure(figsize=(9, 4.5))
plt.subplots_adjust(right=0.75)
plt.loglog(N_a, E_sen, 'gs-', label='sans correction')
plt.loglog(N_b, E_har, 'ro-', label='avec Harten')
plt.title(f"Erreur L1 - détente transsonique, CFL = {CFL}, T = {T}")
plt.xlabel('N')
plt.ylabel('erreur L1')
plt.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=9)
plt.grid(which='both')
plt.show()


# %% ===========================================================================
# 2.4  CONTROLLO: Harten non deve cambiare i casi NON transonici (urto e detente del punto 2.2)
# ==============================================================================
# Nx = 200
# CFL = 0.9
# T = 0.4

# for nome, (rho_l, rho_r) in [("urto", (0.6, 0.9)), ("detente", (0.9, 0.6))]:
#     x, rho_0, rho_sen, rho_ex, dx, n_pas, err_mass = risolvi(Nx, rho_l, rho_r, T, CFL, harten=False)
#     x, rho_0, rho_har, rho_ex, dx, n_pas, err_mass = risolvi(Nx, rho_l, rho_r, T, CFL, harten=True)
#     print(f"{nome:8s}: max|rho_Harten - rho_senza| = {np.max(np.abs(rho_har - rho_sen)):.2e}")
