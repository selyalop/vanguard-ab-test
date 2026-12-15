# Vanguard A/B Test

Proyecto del módulo 2 del bootcamp de análisis de datos. Vanguard probó una nueva interfaz (**Test**) frente a la actual (**Control**) en un proceso online con los pasos `start → step_1 → step_2 → step_3 → confirm`. La pregunta es si la nueva interfaz mejora la tasa de finalización.

Periodo de los datos: del 15/03/2017 al 20/06/2017.

**Equipo:** Alejandro, Celia y Maritza.

## Estado actual (12/12/2026)

| Fase | Estado |
|---|---|
| Estructura del repositorio | Hecho |
| Limpieza de datos y merge | Hecho |
| EDA de clientes | Hecho |
| KPI | Hecho |
| Tests de hipótesis | Pendiente |
| Evaluación del experimento | Pendiente |
| Tableau | Pendiente |
| Entrega y presentación | En curso |

### Datos tras la limpieza

- **Web:** 755.405 filas, 10.764 duplicados exactos eliminados, 744.641 filas finales.
- **Experimento:** 70.609 clientes, de los que 20.109 no tienen grupo asignado y se excluyen.
- **Resultado:** 50.500 clientes (23.532 Control, 26.968 Test) y 317.235 eventos.

### KPI

| KPI | Control | Test |
|---|---|---|
| Completion rate por visita | 48,3 % | 54,1 % |
| Completion rate por cliente | 63,8 % | 67,1 % |
| Visitas con retroceso | 20,6 % | 29,8 % |
| Abandono de `start` a `step_1` | 24,5 % | 15,3 % |
| Mediana en `start` | 20 s | 14 s |
| Mediana en `step_1` | 20 s | 27 s |
| Mediana en `step_2` | 64 s | 61 s |
| Mediana en `step_3` | 72 s | 57 s |

Test completa más el proceso, pero hace retroceder a más visitas. **Son resultados descriptivos: todavía no hay ningún test estadístico**, así que no se puede afirmar que las diferencias sean significativas.

**Definiciones**

- **Visita:** combinación de `client_id` y `visit_id`.
- **Completion rate:** visitas con `start` y `confirm` entre visitas con `start`.
- **Retroceso:** un paso anterior al previo dentro de la misma visita. Los empates de segundo no cuentan.
- **Tiempo por paso:** segundos hasta el siguiente evento de la visita. Se excluyen intervalos de más de 30 minutos (0,12 %).

## Cosas a tener en cuenta

- **Umbral del 5 %:** la mejora es de 5,8 puntos por visita (12 % relativo) y de 3,4 puntos por cliente (5,3 % relativo). Falta acordar la unidad y si el 5 % es en puntos o relativo.
- **Visitas sin `start`:** 4,0 % en Control y 10,7 % en Test. Si se cuentan sus `confirm`, el completion rate pasa a 52,0 % y 65,6 %.
- **`logons` y `calls`:** `logons = calls + 3` en el 96,7 % de los clientes.
- **Menores:** hay 62 clientes con menos de 18 años.
- **Antigüedad:** `tenure_is_valid` marca los clientes con una antigüedad mayor que su edad o que la de la empresa.

## Qué queda

- [ ] Test: completion rate Control vs Test
- [ ] Test: umbral de coste-efectividad (5 %)
- [ ] Tests adicionales: edad, antigüedad, género y tiempo
- [ ] Evaluación: balance de la aleatorización
- [x] Evaluación: duración del experimento y datos adicionales necesarios
- [ ] Tableau: dashboard con filtros demográficos
- [ ] Publicar en Tableau Public
- [ ] Funciones en `src/*.py`
- [ ] README completo: faltan los enlaces de Tableau y slides
- [ ] Slides en Google Slides
- [ ] Ensayo de la presentación (10 min)
- [x] Bonus: potencia y tamaño del efecto
- [ ] Bonus: Streamlit
- [ ] Bonus: KPI en SQL (MySQL)

## Estructura

```
data/raw/                      Datos originales (no se modifican)
data/clean/                    Datos limpios
notebooks/01_cleaning_demo     Limpieza de datos demográficos
notebooks/02_eda_clients       Perfil y comportamiento de clientes
notebooks/03_kpis              KPI con tablas, gráficos y conclusiones
notebooks/04_evaluacion        Duración, datos que faltan, tamaño del efecto y potencia
src/cleaning.py                Limpieza demográfica
src/web_cleaning.py            Unión y limpieza de los datos web
src/maritza_cleaning.py        Limpieza del experimento y merge final
src/eda.py                     Funciones del EDA
src/kpis.py                    Funciones de los KPI
src/evaluation.py              Funciones de evaluación, tamaño del efecto y potencia
```

## Cómo reproducirlo

Requisitos: Python 3.10 o superior.

```
pip install pandas matplotlib jupyter scipy statsmodels
```

Los comandos se ejecutan desde la raíz del repositorio, en este orden:

1. Ejecuta `notebooks/01_cleaning_demo.ipynb` (genera `data/clean/demo_clean.csv`).
2. Genera los datos web limpios:
   ```
   python src/web_cleaning.py
   ```
3. Genera el merge final:
   ```
   python src/maritza_cleaning.py --experiment data/raw/df_final_experiment_clients.txt --demo data/clean/demo_clean.csv --web data/clean/web_clean.csv --out-dir data/clean
   ```
4. Ejecuta `notebooks/02_eda_clients.ipynb`, `notebooks/03_kpis.ipynb` y `notebooks/04_evaluacion.ipynb`.

`data/clean/web_clean.csv` no está en GitHub porque pesa 60 MB; se genera en el paso 2.

## Enlaces

- [Datos originales](data/raw)
- [Tablero de Trello](https://trello.com/b/v4aPqHNV/tablerovanguard)
- [Repositorio principal](https://github.com/selyalop/vanguard-ab-test)
- Tableau Public: pendiente
- Slides: pendiente
