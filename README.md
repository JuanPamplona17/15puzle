# 15-Puzzle (A* con heurística Manhattan)

Implementación en Python de un solucionador automático para el juego **15-Puzzle** (tablero 4×4) usando búsqueda **A\*** (ramificación y poda) con **heurística de distancia Manhattan** y verificación previa de solubilidad.

## Archivos

- `puzzle.py`: script principal con la representación de estados, validación (`es_valido_estado`), comprobación de solubilidad (`es_solvable`), cálculo heurístico (`manhattan`), generación de sucesores (`sucesores`) y búsqueda `a_star`.

## Requisitos

- Python 3.8 o superior (usa únicamente la librería estándar: `heapq`, `time`, `dataclasses`, `typing`).

## Cómo ejecutar

```bash
python3 puzzle.py
```

Para probar una configuración distinta, edita la lista `initial_state` dentro de `main()` en `puzzle.py` (debe contener los enteros del `0` al `15`, donde `0` representa la casilla vacía).

## Salida

- Muestra el tablero inicial en formato 4×4.
- Si el estado no es resoluble según la paridad de inversiones y fila del hueco, informa que es insoluble y termina.
- Si tiene solución, imprime paso a paso los estados desde el movimiento 0 hasta el estado objetivo (`1..15, 0`), el número total de movimientos y el tiempo de ejecución.
