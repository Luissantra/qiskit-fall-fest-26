# Dinámica del modelo de Ising con Qiskit

BasQ Qiskit Fall Fest 2026, **reto de simulación hamiltoniana** (modelo de Ising en campo transverso).

Partimos del tutorial del reto (cadena de 4 espines, Lie-Trotter, simulador sin ruido) y lo llevamos a los tres niveles:
dinámica exacta y error de Trotter en una cadena de 12 espines; la misma cadena bajo el ruido calibrado de un IBM Heron,
con mitigación; y el Ising pateado del experimento de utilidad de IBM en los 127 qubits de un Eagle, con referencias clásicas
que permiten saber cuándo creerse el resultado mitigado.

**No se ha usado hardware real.** Todo son simuladores de Qiskit (Aer) y los backends simulados (`FakeKingston`, `FakeKyiv`)
de `qiskit-ibm-runtime`, con su calibración.

**Todo está en una página interactiva**: <https://luissantra.github.io/qiskit-fall-fest-26/ising/> (el archivo es [`docs/ising/index.html`](../docs/ising/index.html) y carga Plotly y three.js de un CDN).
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

## Nivel principiante: 12 espines exactos y el error de Trotter

`python scripts/run_level1.py`

Cadena abierta de 12 espines, J = 1 y h ∈ {0,5; 1; 2}, desde |0…0⟩ y desde |0…0⟩ con el espín central invertido.
Se guardan ⟨Z<sub>i</sub>(t)⟩, las correlaciones conexas por distancia, los vectores de Bloch de cada espín y la entropía de media cadena.

* **Conos de luz.** La excitación local y las correlaciones nunca se propagan más rápido que la velocidad máxima de las cuasipartículas,
  v = 2·min(J, h) (las correlaciones a distancia d, como mucho a d = 2vt).
* **El estado converge como dice el libro**: la infidelidad cae como dt², dt⁴ y dt⁸ para los órdenes 1, 2 y 4 (pendientes medidas 2,3, 4,0 y 8,0).
* **Los observables no.** El error de ⟨Z⟩ y ⟨Z<sub>i</sub>Z<sub>i+1</sub>⟩ con Lie-Trotter cae como dt², igual que con Strang. Motivo:
  U<sub>1</sub><sup>n</sup> = e<sup>−iBdt/2</sup> S<sub>2</sub><sup>n</sup> e<sup>+iBdt/2</sup>, así que el primer orden es el segundo visto en un marco girado,
  y su error de orden dt solo aparece en los extremos.
* **Strang es gratis** si las rotaciones X van fuera, X(dt/2)·ZZ(dt)·X(dt/2): los medios pasos vecinos se fusionan y el número de CZ es el mismo que con Lie-Trotter.
* **El orden 4 solo compensa por debajo de un error de ~3·10⁻³** (5 capas ZZ por paso). Para 10⁻² el circuito más barato es Lie-Trotter (1.012 CZ);
  para 10⁻³, Suzuki-4 (2.310 CZ frente a 2.728).
* **Para tiempos largos manda dt.** Con dt ≲ 0,15 el error de ⟨ZZ⟩ se queda en el 1 % hasta t = 20; por encima de dt ≈ 0,3 satura en 0,1–0,5.

## Nivel intermedio: la cadena bajo el ruido de un IBM Heron

`python scripts/run_level2.py`

La misma cadena (h = J, Strang, dt = 0,25, hasta t = 4 y 352 CZ) en el mejor camino de 12 qubits de FakeKingston (Heron r2): CZ con error mediano
0,17 % y lectura con 0,87 %. Cada circuito: 4.096 disparos en 32 aleatorizaciones, con twirling de Pauli en las CZ y TREX en la lectura.
La referencia es Trotter sin ruido, que es lo que el circuito calcula en una máquina perfecta.

| Error en ⟨Z<sub>i</sub>Z<sub>i+1</sub>⟩ (media en el tiempo) | |
|---|---|
| Sin mitigar | 0,081 |
| TREX | 0,065 |
| TREX + ZNE lineal (×1, ×3, ×5) | 0,031 |
| TREX + ZNE Richardson | 0,015 |
| **TREX + ZNE exponencial** | **0,010** |

Al final del circuito, ⟨ZZ⟩ = 0,382 sin mitigar, 0,491 ± 0,016 con ZNE exponencial y 0,502 en la máquina ideal.

* **Número de pasos óptimo con ruido** (t = 2 fijo). Con Strang, el error de Trotter cae por debajo del sesgo del ruido hacia los 6 pasos (~130 CZ).
  Más allá, cada paso extra empeora el resultado. El orden 4 no llega a su régimen útil.
* **TREX** corrige la lectura (⟨ZZ⟩ de |0…0⟩: 1,003 con TREX, 0,962 sin él), pero a mitad del circuito casi todo el error es de puertas y relajación.
* **DD no aporta en esta cadena.** Con el ruido markoviano de Aer un eco no puede deshacer nada, y una desintonía coherente añadida (20–60 kHz) tampoco
  cambia el resultado de forma medible: los tiempos muertos son demasiado cortos. Esto hay que medirlo en hardware.

## Nivel avanzado: Ising pateado en 127 qubits

`python scripts/run_level3.py`, `python scripts/run_checks.py`

El circuito del experimento de utilidad (Kim et al., Nature 618, 500, 2023): cada paso aplica RX(θ<sub>h</sub>) a todos los qubits y
RZZ(−π/2) a las 139 aristas válidas de FakeKyiv (Eagle, 127 qubits) en 3 capas. El ruido sale de la calibración: RZZ con error mediano 1,44 %,
lectura 1,3 % y relajación T1/T2 de los qubits ociosos durante las puertas de 562 ns, convertido en canales de Pauli.

**Referencia clásica.** Propagación de Paulis en la imagen de Heisenberg. Las RZZ(−π/2) son Clifford y no ramifican; solo lo hacen las patadas RX.
Hasta 5 pasos se puede hacer **sin truncar** (2,1 millones de términos para ⟨Z<sub>62</sub>⟩), así que ahí la referencia es exacta.
A 20 pasos se trunca a 10⁻⁴ y la diferencia con 10⁻³ se muestra como barra de error de la referencia.

**Comprobaciones independientes.**

* Clifford, θ<sub>h</sub> = π/2: simulación de estabilizadores de los 127 qubits. Coincide hasta 20 pasos.
* Vector de estado exacto de los qubits del cono de luz de Z<sub>62</sub> (7 y 18 qubits) a 1 y 2 pasos. Diferencias por debajo de 10⁻¹².
* MPS de Aer contra la propagación exacta a 5 pasos. Con θ<sub>h</sub> = 0,4 el error baja con χ, de 1,3·10⁻² (χ = 16) a 3·10⁻⁴ (χ = 128, 6 min).
  Con θ<sub>h</sub> = π/4, χ = 128 todavía falla por 0,17 (0,668 frente a 0,502): la heavy-hex no es una cadena y el entrelazamiento crece
  demasiado deprisa. En el punto difícil, la referencia útil es la propagación de Paulis, no el MPS.
* Ruido de Pauli: la propagación con ruido coincide con Aer en matriz densidad hasta 10⁻⁹ (tests).

**Mitigación.** ZNE con dos formas de amplificar el ruido: plegado (×1, ×3, ×5) y amplificación tipo PEA (×1, ×1,5, ×2, ×3) con un modelo de ruido
aprendido que tiene un 10 % de error por puerta. Hay 10.000 disparos por punto.

* **A 5 pasos funciona.** El error medio de ⟨Z<sub>62</sub>⟩ frente a la solución exacta pasa de 0,167 sin mitigar a 0,007 con ZNE-PEA (0,010 plegando).
* **Magnetización de los 127 qubits a 5 pasos**, exacta sin truncar: con θ<sub>h</sub> = π/4, ⟨M<sub>z</sub>⟩ = 0,443 exacta, 0,277 sin mitigar y 0,418 con ZNE-PEA.
  ZNE reduce el error entre 3 y 6 veces en todo el barrido de θ<sub>h</sub>, pero deja un sesgo residual de 0,01–0,04, siempre por debajo del valor exacto.
* **A 20 pasos la señal ruidosa cae a ~0,09.** ZNE la devuelve centrada en el valor correcto, pero con barras de ±0,15, frente a ±0,03 a 5 pasos.
  Donde la señal ruidosa baja de ~0,02, el ajuste exponencial se vuelve inestable. Ahí no hay mitigación que valga.
* **Sesgos opuestos.** A 20 pasos, PEA queda ~0,06 por encima de la referencia y el plegado ~0,06 por debajo. Esto da una prueba de consistencia
  que no necesita referencia clásica: si las dos amplificaciones no coinciden dentro de sus barras, no te fíes de ninguna.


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
