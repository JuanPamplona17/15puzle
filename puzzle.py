"""
Actividad 2 - Resolver 15-Puzzle (ramificación y poda / A*)

Este módulo implementa la solución automática del 15-puzzle usando
la técnica de ramificación y poda mediante el algoritmo A* con
heurística Manhattan.

Formato de entrada
------------------
En este script el estado inicial se define como una lista de Python
con 16 enteros en el orden lectura (fila por fila), usando los números
0..15, donde 0 representa la casilla vacía.

Ejemplo de uso
--------------
Edita la variable `initial_state` en la sección "Configura aquí el estado
inicial" dentro de la función main() para seleccionar la entrada que
desees ejecutar.

Salida
------
- Si la configuración no puede alcanzarse desde la configuración objetivo,
  el programa imprime un mensaje y termina.
- Si es alcanzable, imprime cada movimiento del puzzle (4x4) desde el
  estado inicial hasta el objetivo y el tiempo total de ejecución.
"""

from __future__ import annotations

import heapq
import time
from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Tuple, Dict

GOAL_STATE = tuple(range(1, 16)) + (0,)


def chunks(lst: Iterable[int], n: int) -> List[List[int]]:
    """
    Divide una lista en trozos de tamaño n.

    Parameters
    ----------
    lst : Iterable[int]
        Lista de enteros.
    n : int
        Tamaño del trozo.

    Returns
    -------
    List[List[int]]
        Lista de listas troceadas.

    Examples
    --------
    >>> chunks([1,2,3,4,5,6], 3)
    [[1, 2, 3], [4, 5, 6]]
    """
    lst = list(lst)
    return [lst[i:i + n] for i in range(0, len(lst), n)]


def imprimir_estado(estado: Tuple[int, ...]) -> None:
    """
    Imprime el estado del puzzle en formato 4x4.

    Parameters
    ----------
    estado : Tuple[int, ...]
        Estado lineal de 16 elementos.

    Returns
    -------
    None
    """
    filas = chunks(estado, 4)
    for fila in filas:
        print(" ".join(f"{v:2d}" if v != 0 else " _" for v in fila))
    print()


def es_valido_estado(estado: Iterable[int]) -> bool:
    """
    Verifica que el estado contenga exactamente los números 0..15.

    Parameters
    ----------
    estado : Iterable[int]
        Colección de enteros.

    Returns
    -------
    bool
        True si el estado es una permutación de 0..15, False en caso contrario.
    """
    s = set(estado)
    return s == set(range(16)) and len(list(estado)) == 16


def es_solvable(state: Tuple[int, ...]) -> bool:
    """
    Determina si un estado del 15-puzzle es resolvible.

    Regla correcta para tablero 4x4:
        - Calcular el número de inversiones (pares i<j con state[i]>state[j], ignorando 0).
        - Calcular la fila de la casilla vacía contando desde abajo (1 = fila inferior).
        - El puzzle es resoluble si y solo si (inversions + blank_row_from_bottom) es IMPAR.

    Parameters
    ----------
    state : Tuple[int, ...]
        Estado lineal de 16 elementos.

    Returns
    -------
    bool
        True si el estado es resoluble, False en caso contrario.
    """
    arr = [x for x in state if x != 0]
    inversions = 0
    for i, ai in enumerate(arr):
        for aj in arr[i + 1:]:
            if ai > aj:
                inversions += 1

    idx_blank = state.index(0)
    blank_row_from_bottom = 4 - (idx_blank // 4)  # 1 = fila inferior

    # Para tablero 4x4, solvable si (inversions + blank_row_from_bottom) es IMPAR
    return (inversions + blank_row_from_bottom) % 2 == 1


def manhattan(state: Tuple[int, ...]) -> int:
    """
    Calcula la heurística Manhattan del estado con respecto al GOAL_STATE.

    Parameters
    ----------
    state : Tuple[int, ...]
        Estado lineal de 16 elementos.

    Returns
    -------
    int
        Suma de las distancias Manhattan de cada ficha a su posición objetivo.
    """
    distancia = 0
    for idx, val in enumerate(state):
        if val == 0:
            continue
        goal_idx = val - 1  # en GOAL_STATE, el valor val está en la posición val-1
        x1, y1 = divmod(idx, 4)
        x2, y2 = divmod(goal_idx, 4)
        distancia += abs(x1 - x2) + abs(y1 - y2)
    return distancia


def sucesores(state: Tuple[int, ...]) -> List[Tuple[Tuple[int, ...], str]]:
    """
    Genera los estados sucesores (mover la casilla vacía) y la dirección del movimiento.

    Parameters
    ----------
    state : Tuple[int, ...]
        Estado actual.

    Returns
    -------
    List[Tuple[Tuple[int, ...], str]]
        Lista de pares (estado_sucesor, movimiento) donde movimiento está en
        {'up', 'down', 'left', 'right'} desde la perspectiva del hueco (=0).
    """
    idx_blank = state.index(0)
    x, y = divmod(idx_blank, 4)
    vecinos: List[Tuple[int, int, str]] = []

    # mover hueco hacia arriba (intercambiar con la celda anterior en fila)
    if x > 0:
        vecinos.append((x - 1, y, "up"))
    if x < 3:
        vecinos.append((x + 1, y, "down"))
    if y > 0:
        vecinos.append((x, y - 1, "left"))
    if y < 3:
        vecinos.append((x, y + 1, "right"))

    resultados: List[Tuple[Tuple[int, ...], str]] = []
    for nx, ny, dirc in vecinos:
        nidx = nx * 4 + ny
        lst = list(state)
        lst[idx_blank], lst[nidx] = lst[nidx], lst[idx_blank]
        resultados.append((tuple(lst), dirc))
    return resultados


@dataclass(order=True)
class PrioritizedItem:
    """
    Elemento para la cola de prioridad de A*.

    Fields
    ------
    priority : int
        f = g + h.
    count : int
        Contador para romper empates.
    node : PuzzleNode
        Nodo asociado.
    """
    priority: int
    count: int
    node: "PuzzleNode" = field(compare=False)


@dataclass
class PuzzleNode:
    """
    Nodo que representa un estado en el árbol de búsqueda A*.

    Attributes
    ----------
    state : Tuple[int, ...]
        Estado actual del puzzle (16 elementos).
    parent : Optional[PuzzleNode]
        Nodo padre (None para la raíz).
    g : int
        Coste acumulado desde el inicio (número de movimientos).
    h : int
        Heurística estimada hasta el objetivo.
    move : Optional[str]
        Movimiento aplicado para llegar a este nodo desde el padre.
    """
    state: Tuple[int, ...]
    parent: Optional["PuzzleNode"]
    g: int
    h: int
    move: Optional[str] = None

    def f(self) -> int:
        """Devuelve f = g + h."""
        return self.g + self.h


def reconstruir_camino(node: PuzzleNode) -> List[Tuple[Tuple[int, ...], Optional[str]]]:
    """
    Reconstruye la secuencia de estados desde el nodo inicial al nodo dado.

    Parameters
    ----------
    node : PuzzleNode
        Nodo final.

    Returns
    -------
    List[Tuple[Tuple[int, ...], Optional[str]]]
        Lista de pares (estado, movimiento) desde el inicial (move=None) hasta el final.
    """
    path: List[Tuple[Tuple[int, ...], Optional[str]]] = []
    cur = node
    while cur is not None:
        path.append((cur.state, cur.move))
        cur = cur.parent
    return list(reversed(path))


def a_star(start: Tuple[int, ...]) -> Optional[List[Tuple[Tuple[int, ...], Optional[str]]]]:
    """
    Implementación del algoritmo A* para el 15-puzzle.

    Parameters
    ----------
    start : Tuple[int, ...]
        Estado inicial.

    Returns
    -------
    Optional[List[Tuple[Tuple[int, ...], Optional[str]]]]
        Lista de pasos (estado, movimiento) desde el inicial hasta el objetivo,
        o None si no se encontró solución.
    """
    if start == GOAL_STATE:
        return [(start, None)]

    open_heap: List[PrioritizedItem] = []
    entry_finder: Dict[Tuple[int, ...], int] = {}  # mapa state -> best g visto
    counter = 0

    h0 = manhattan(start)
    root = PuzzleNode(state=start, parent=None, g=0, h=h0, move=None)
    heapq.heappush(open_heap, PrioritizedItem(root.f(), counter, root))
    entry_finder[start] = 0
    counter += 1

    closed: Dict[Tuple[int, ...], int] = {}

    while open_heap:
        current_item = heapq.heappop(open_heap)
        current = current_item.node

        # Si este estado ya fue expandido con mejor coste, saltarlo
        if current.state in closed and closed[current.state] <= current.g:
            continue

        if current.state == GOAL_STATE:
            return reconstruir_camino(current)

        closed[current.state] = current.g

        for succ_state, move in sucesores(current.state):
            g_succ = current.g + 1
            # Si ya vimos succ_state con mejor o igual coste, saltarlo
            if succ_state in closed and closed[succ_state] <= g_succ:
                continue
            # Si ya está en open con mejor g, saltarlo
            if succ_state in entry_finder and entry_finder[succ_state] <= g_succ:
                continue

            h_succ = manhattan(succ_state)
            succ_node = PuzzleNode(
                state=succ_state, parent=current, g=g_succ, h=h_succ, move=move)
            heapq.heappush(open_heap, PrioritizedItem(
                succ_node.f(), counter, succ_node))
            entry_finder[succ_state] = g_succ
            counter += 1

    return None


def main() -> None:
    """
    Función principal.

    Configura el estado inicial (edita la variable `initial_state`), verifica
    su validez y solvencia y ejecuta A* para obtener la solución. Imprime la
    secuencia de estados y el tiempo de ejecución.
    """
    # ----------------------------
    # Configura aquí el estado inicial
    # ----------------------------
    initial_state = [5, 1, 2, 3,
                     6, 0, 7, 4,
                     9, 10, 11, 8,
                     13, 14, 15, 12]

    # initial_state = [5, 1, 2, 3,
    #                  6, 0, 7, 4,
    #                  9, 10, 11, 8,
    #                  13, 14, 12, 15]

    # initial_state = [1, 2, 3, 4,
    #                  5, 6, 7, 8,
    #                  9, 10, 11, 12,
    #                  13, 14, 0, 15]
    # ----------------------------

    # Validación básica
    if not es_valido_estado(initial_state):
        print("Error: El estado inicial debe contener exactamente los números 0 a 15.")
        return

    start_state = tuple(initial_state)

    print("Estado inicial:")
    imprimir_estado(start_state)

    if not es_solvable(start_state):
        print("La configuración objetivo NO puede alcanzarse desde esta configuración inicial (insoluble).")
        return

    inicio = time.perf_counter()
    camino = a_star(start_state)
    fin = time.perf_counter()

    if camino is None:
        print("No se encontró solución (memoria o tiempo insuficiente).")
        print(f"Tiempo de ejecución: {fin - inicio:.6f} s")
        return

    print("\n--- Solución encontrada ---")
    pasos = len(camino) - 1
    print(f"Número total de movimientos: {pasos}\n")

    # Mostrar cada movimiento verticalmente con encabezado claro
    for idx, (estado, _) in enumerate(camino):
        if idx == 0:
            print("Movimiento 0 (inicio):")
        else:
            print(f"Movimiento {idx}:")

        imprimir_estado(estado)

    print(f"Número total de movimientos: {pasos}")
    print(f"Tiempo de ejecución: {fin - inicio:.6f} segundos")


if __name__ == "__main__":
    main()
