# Scalable Household Electricity Demand Forecasting & Load Profiling (Apache Spark)

An end-to-end **PySpark** and **Apache Parquet** big data pipeline built for **CSCI461: Introduction to Big Data (Nile University, Fall 2026)**. The project processes **167,817,021 half-hourly smart meter readings** across **5,566 London households** (November 2011 – February 2014), integrating meteorological and UK holiday records to perform statistical anomaly detection, household load clustering, and daily electricity demand forecasting.

## Architecture & Data Pipeline

1. **Ingestion & Columnar Storage:** Downloads all 112 raw CSV blocks via `kagglehub`, enforces schemas, and converts them to compressed **Apache Parquet** for fast distributed I/O.

2. **Data Cleaning & Anomaly Detection:** Removes `5,560` null/invalid rows (`0.0033%`) and flags `3,715,366` abnormal consumption spikes (`2.21%`) exceeding the $\mu + 3\sigma$ threshold (`1.1035 kWh`), leaving `164,096,095` clean readings.

3. **Multi-Source Integration & Feature Engineering:** Aggregates city-wide daily demand and joins it with `weather_daily_darksky.csv` and `uk_bank_holidays.csv` across `827` days (`826` modeling rows after adding calendar flags and a 1-day autoregressive lag via Spark Window functions).

4. **Spark MLlib Modeling:**

   * **Household Segmentation (`KMeans`,** $k=3$**):** Standardizes household average, variability, evening peak (18:00–20:00), and overnight (00:00–05:00) usage.

   * **Daily Demand Forecasting (`RandomForestRegressor` & `GBTRegressor`):** Evaluated on a strict chronological 80/20 split (`660` train days / `166` test days, cutoff `2013-09-15`) against a previous-day persistence baseline.

## Verified Results

### Diurnal Load Profile

* **Off-Peak Trough:** `04:00` — `0.1145 kWh` per 30-min interval

* **Evening Peak:** `19:00` — `0.3209 kWh` per 30-min interval (**2.80×** overnight minimum)

### Household Segmentation (`KMeans`, $k=3$, Silhouette Score = `0.5992`)

Candidate cluster counts $k \in \{2, 3, 4, 5\}$ yielded Silhouette scores of `0.6609` ($k=2$), **`0.5992` (**$k=3$**)**, `0.5457` ($k=4$), and `0.4790` ($k=5$). We selected $k=3$ because it retains strong separation before the drop at $k \ge 4$ while providing three actionable utility tariff tiers (Low, Medium, High).

| Cluster | Consumption Tier | Households | Mean (kWh) | Evening Peak (kWh) | Night (kWh) | 
| ----- | ----- | ----- | ----- | ----- | ----- | 
| Cluster 1 | Low Usage (46.7%) | 2,595 | 0.1044 | 0.1537 | 0.0636 | 
| Cluster 0 | Medium Usage (40.1%) | 2,230 | 0.2127 | 0.3271 | 0.1245 | 
| Cluster 2 | High Usage (13.2%) | 736 | 0.3792 | 0.5168 | 0.2790 | 

### Daily Demand Forecasting (166-Day Held-Out Test Split)

| Model | RMSE | MAE | $R^2$ | Improvement vs. Baseline | 
| ----- | ----- | ----- | ----- | ----- | 
| Naive Baseline (`prev_day_kwh`) | 0.00643 | — | — | — | 
| GBT Regressor (`maxIter=50`) | 0.00610 | 0.00498 | 0.7735 | \-5.13% | 
| **Random Forest (`numTrees=50`)** | **0.00593** | **0.00474** | **0.7864** | **-7.85%** | 

## How to Run (Google Colab)

1. Open `CSCI461_SmartMeters_London.ipynb` in Google Colab.

2. Select **Runtime → Change runtime type → CPU + High-RAM**.

3. Run Sections **1 through 6** sequentially (`!pip install -q pyspark kagglehub` installs dependencies automatically; no manual `kaggle.json` upload required).

4. Generated 300-DPI IEEE paper charts are saved to `/content/fig1_hourly_profile.png`, `/content/fig2_household_clusters.png`, and `/content/fig3_demand_forecast.png`.

## Dataset & Attribution

* **Source:** UK Power Networks — *Low Carbon London* project ([London Datastore](https://data.london.gov.uk/dataset/smartmeter-energy-use-data-in-london-households)), curated on Kaggle ([Smart Meters in London](https://www.kaggle.com/datasets/jeanmidev/smart-meters-in-london)).

## Ethical & Privacy Considerations

High-frequency smart meter telemetry can indirectly reveal household occupancy schedules. This repository uses strictly anonymized meter identifiers (`LCLid` — zero personal names or street addresses) and reports all findings at the cluster or city-aggregate level to prevent individual household profiling.

## License

Released under the **MIT License** for open academic and community reuse.