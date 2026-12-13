# Pipeline MLOps: previsión de ventas semanales de Walmart

Pipeline de machine learning con integración y despliegue continuos (CI/CD) para prever las ventas semanales por tienda y departamento. Se desarrolló como Actividad 2 de la asignatura de MLOps del Máster Universitario en Inteligencia Artificial (UNIR).

La idea es simple: cada cambio en el código se prueba solo, cada modelo nuevo se compara con el que ya está en producción y nada llega a producción sin una aprobación manual. Además, un monitor semanal revisa si los datos cambiaron y, si hace falta, lanza el reentrenamiento por su cuenta.

## Caso de uso

- **Problema:** prever las ventas semanales de 45 tiendas y sus departamentos para planificar el inventario y el personal.
- **Datos:** [Walmart Recruiting - Store Sales Forecasting](https://www.kaggle.com/c/walmart-recruiting-store-sales-forecasting/data) (Kaggle), de 2010 a 2012, con festivos, IPC, desempleo, precio del combustible, rebajas y tipo y tamaño de tienda.
- **Tipo de predicción:** por lotes, una vez por semana.
- **Métrica:** WMAE (error absoluto medio ponderado), que da peso 5 a las semanas festivas.
- **Resultado actual:** WMAE de 1.440,81 frente a 1.679,67 del modelo base (ventas del año anterior), una mejora del 14 %.

## Diagrama del pipeline

```mermaid
flowchart TB
    DEV(["Equipo<br/>git push a main"]) --> TEST["Tests unitarios<br/>pytest"]
    TEST -->|"falla"| STOP0["CI en rojo<br/>no avanza"]
    TEST -->|"OK"| RAW

    subgraph B1["1 · Preparación y validación de datos"]
        RAW[("S3 + DVC<br/>datos versionados")] --> PREP["Unión, limpieza<br/>y creación de variables"]
        PREP --> VAL{"Great Expectations<br/>¿datos válidos?"}
    end

    VAL -->|"No"| STOP1["Pipeline detenido"]
    VAL -->|"Sí"| TRAIN

    subgraph B2["2 · Entrenamiento y validación"]
        TRAIN["LightGBM<br/>split temporal: 8 semanas"] --> EVAL{"¿WMAE mejor que<br/>el modelo base?"}
    end

    EVAL -->|"No"| STOP2["Modelo descartado"]
    EVAL -->|"Sí"| REG

    subgraph B3["3 · Registro y versionado"]
        REG["MLflow Model Registry<br/>versión + WMAE + commit + hash de datos"] --> CMP{"¿Mejora al modelo<br/>en producción?"}
        CMP -->|"Sí"| STG["Alias staging"]
        STG --> APR{{"Aprobación manual<br/>environment: production"}}
        APR --> PROD["Alias production<br/>el anterior pasa a previous"]
    end

    CMP -->|"No"| ARCH["Versión archivada<br/>sin alias"]
    PROD --> PRED

    subgraph B4["4 · Despliegue y monitorización"]
        PRED["Previsión por lotes<br/>predict.py"] --> OUT[("S3<br/>predictions/")]
        NEW[("Semanas nuevas")] --> MON["Monitor semanal<br/>PSI por variable"]
        MON --> DRIFT{"¿Drift en el 30 %<br/>o más de variables?"}
    end

    DRIFT -->|"No"| KEEP["Se mantiene<br/>el modelo actual"]
    DRIFT -.->|"Sí: reentrenamiento automático"| TRAIN
    PROD -.->|"rollback"| ROLL["Volver a la versión previous"]

    classDef stop fill:#fde2e2,stroke:#c0392b,color:#000
    classDef ok fill:#e3f4e8,stroke:#27ae60,color:#000
    classDef human fill:#fff4d6,stroke:#e0a800,color:#000
    class STOP0,STOP1,STOP2,ARCH stop
    class PROD,OUT,KEEP ok
    class APR human
```

En rojo están los puntos donde el pipeline se detiene a propósito, en amarillo el único paso humano y en verde lo que llega a producción. Las líneas punteadas son los caminos automáticos de vuelta.

## Stack

| Etapa | Herramienta |
|---|---|
| Almacenamiento | Amazon S3 |
| Versionado de datos y pipeline | DVC |
| Validación de datos | Great Expectations |
| Modelo | LightGBM (objetivo L1) |
| Tracking y registro de modelos | MLflow (registro guardado en S3) |
| CI/CD y programación | GitHub Actions |
| Monitorización | PSI (Population Stability Index) |
| Tests | pytest |

## Estructura del proyecto

```
walmart-mlops/
├── .github/workflows/
│   ├── ci.yml            # tests y pipeline en cada push
│   ├── cd.yml            # entrenamiento, registro y despliegue con aprobación
│   └── monitor.yml       # monitorización semanal y reentrenamiento
├── data/
│   ├── raw/              # CSV originales (versionados con DVC)
│   └── processed/        # tabla limpia con variables
├── src/
│   ├── prepare_data.py   # unión, limpieza y creación de variables
│   ├── validate_data.py  # reglas de calidad con Great Expectations
│   ├── train.py          # entrenamiento, WMAE y comparación con el modelo base
│   ├── register.py       # registro en MLflow y alias staging
│   ├── promote.py        # paso de staging a production
│   ├── predict.py        # previsiones por lotes con el modelo en producción
│   └── monitor.py        # cálculo de drift con PSI
├── tests/
│   └── test_pipeline.py
├── dvc.yaml              # etapas prepare → validate → train
├── pytest.ini
└── requirements.txt
```

## Cómo funciona la automatización

**CI (`ci.yml`)**: se ejecuta con cada push o pull request a `main`. Corre los tests, descarga los datos desde S3, reproduce el pipeline con `dvc repro` y valida los datos. Si algo falla, el commit queda en rojo.

**CD (`cd.yml`)**: arranca cuando la CI termina bien, o a mano. Entrena el modelo y lo registra en MLflow con su WMAE, el commit y el hash de los datos. Si mejora al modelo en producción, recibe el alias `staging` y el workflow espera una aprobación manual. Una vez aprobado, el modelo pasa a `production`, el anterior queda como `previous` para un posible rollback y se publican las previsiones en S3.

**Monitorización (`monitor.yml`)**: corre cada lunes. Calcula el PSI de las variables externas (clima, combustible, IPC, desempleo y rebajas) y guarda el reporte en S3. Si el 30 % o más de las variables muestran drift (PSI > 0,2), lanza el CD para reentrenar. El modelo nuevo igual tiene que mejorar al actual y pasar por la aprobación antes de desplegarse.

## Ejecución local

Requisitos: Anaconda y acceso al bucket de S3 del proyecto.

```bat
conda create -n walmart-mlops python=3.11 -y
conda activate walmart-mlops
pip install -r requirements.txt

dvc remote modify --local storage access_key_id TU_ACCESS_KEY_ID
dvc remote modify --local storage secret_access_key TU_SECRET_ACCESS_KEY
dvc pull

python -m pytest -v
dvc repro
python src/register.py
python src/promote.py
python src/predict.py
python src/monitor.py
```

Para ver los experimentos y el registro de modelos:

```bat
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

y abrir http://127.0.0.1:5000.

> Si Windows bloquea algún ejecutable (`pytest.exe`, `dvc.exe`, etc.), se puede usar `python -m pytest`, `python -m dvc` o `python -m mlflow`.

## Secretos necesarios en GitHub

En **Settings → Secrets and variables → Actions**:

- `AWS_ACCESS_KEY_ID`
- `AWS_SECRET_ACCESS_KEY`

Son las claves de un usuario IAM que solo tiene permisos sobre el bucket del proyecto. Además, hay que crear el environment `production` con *Required reviewers* para la aprobación manual.
