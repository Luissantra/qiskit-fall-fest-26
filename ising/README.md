# Dinámica del modelo de Ising con Qiskit

BasQ Qiskit Fall Fest 2026, **reto de simulación hamiltoniana** (modelo de Ising en campo transverso).

Partimos del tutorial del reto (cadena de 4 espines, Lie-Trotter, simulador sin ruido) y lo llevamos a los tres niveles:
dinámica exacta y error de Trotter en una cadena de 12 espines; la misma cadena bajo el ruido calibrado de un IBM Heron,
con mitigación; y el Ising pateado del experimento de utilidad de IBM en los 127 qubits de un Eagle, con referencias clásicas
que permiten saber cuándo creerse el resultado mitigado.

**No se ha usado hardware real.** Todo son simuladores de Qiskit (Aer) y los backends simulados (`FakeKingston`, `FakeKyiv`)
de `qiskit-ibm-runtime`, con su calibración.

**Todo está en una página interactiva**: [`docs/index.html`](docs/index.html) (carga Plotly y three.js de un CDN).
`python scripts/build_site.py --inline` escribe una versión autocontenida en `dist/index.html` (ejecuta antes `scripts/fetch_vendor.sh`).

| Nivel | Qué | Dónde |
|---|---|---|
| Principiante | Correlaciones, conos de luz, entrelazamiento; error de Trotter de orden 1, 2 y 4 contra dt y contra puertas | `scripts/run_level1.py` |
| Intermedio | Cadena de 12 qubits con el ruido de FakeKingston: TREX, ZNE con twirling, DD, y el número de pasos óptimo con ruido | `scripts/run_level2.py` |
| Avanzado | Ising pateado en 127 qubits (FakeKyiv): referencia por propagación de Paulis, ruido, ZNE por plegado y tipo PEA | `scripts/run_level3.py`, `scripts/run_checks.py` |

```bash
cd ising
pip install -e .[dev]
python scripts/run_level1.py     # 1 min
python scripts/run_level2.py     # ~40 min (4 núcleos)
python scripts/run_level3.py     # ~1-2 h
python scripts/run_checks.py     # ~30 min
python scripts/build_site.py
pytest                            # ~30 s
```

Los resultados ya calculados están en `data/`, así que la página se puede regenerar sin repetir las simulaciones.

<!--RESULTS-->

## Estructura

| Módulo | Qué hace |
|---|---|
| `tfim/models.py` | Retículas (cadena, subgrafos del dispositivo), coloreado de aristas en capas paralelas, hamiltoniano como `SparsePauliOp` |
| `tfim/trotter.py` | Fórmulas de producto de orden 1, 2 y 4 como secuencias de factores fusionables; circuitos y una evolución numpy rápida |
| `tfim/exact.py` | Evolución exacta (diagonalización o Krylov), ⟨Z⟩, ⟨ZZ⟩, vectores de Bloch, entropía de entrelazamiento |
| `tfim/noisy.py` | Ejecución tipo dispositivo: layout sin SWAPs, puertas nativas, ALAP con relajación en los tiempos muertos, twirling, TREX, plegado, DD, desintonía coherente opcional |
| `tfim/mitigation.py` | TREX y extrapolación a ruido cero (lineal, exponencial, Richardson) |
| `tfim/pauliprop.py` | Propagación de Paulis en la imagen de Heisenberg, con canales de Pauli y truncación |
| `tfim/kicked.py` | Ising pateado en heavy-hex, modelo de ruido a partir de la calibración, amplificación tipo PEA con modelo aprendido imperfecto |

## Decisiones y limitaciones

* **Aer con 256 trayectorias por circuito.** Simular 4.096 disparos con ruido de relajación (Kraus) cuesta ~40 s por circuito de 12 qubits.
  Cada aleatorización (32 por circuito) promedia 8 trayectorias de ruido con `save_probabilities`; sobre esa distribución se aplica el
  error de lectura calibrado y se muestrean los 128 disparos que le tocan. Las barras de error se calculan remuestreando aleatorizaciones
  completas, así que incluyen el ruido de twirling, de trayectorias y de disparos.
* **Simulador compacto del dispositivo.** `AerSimulator.from_backend` re-serializa el modelo de ruido de los 156 qubits en cada ejecución
  (~5 s). `DeviceSlice` construye el mismo modelo (errores de puerta, lectura y relajación en los `delay`) solo para los qubits usados.
* **127 qubits con ruido de Pauli.** Aer no puede simular 127 qubits con ruido. En el nivel avanzado la calibración de FakeKyiv se convierte
  en canales de Pauli (lo que deja el twirling) y se propaga exactamente en la imagen de Heisenberg. Eso pierde la parte no unital de T1, que
  en el nivel intermedio sí está. La equivalencia con Aer está probada en `tests/test_pauliprop.py`.
* **Acopladores rotos.** La calibración de FakeKyiv marca 5 acopladores con error 1; se quitan del circuito, como haría un experimento real.
* **Shot noise del nivel avanzado.** Se modela como gaussiano con varianza (1 − ⟨Z⟩²)/disparos; para ⟨M<sub>z</sub>⟩ se ignoran las
  correlaciones entre qubits.
