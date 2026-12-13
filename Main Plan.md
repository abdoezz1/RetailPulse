# RetailPulse

## Full Project Specification & Implementation Roadmap

**Project:** Retail Demand Forecasting & MLOps Platform  
**Version:** 1.0  
**Implementation approach:** Incremental development using Claude Code  
**Initial deployment:** Local self-hosted environment using Docker  
**Dataset:** Walmart Store Sales Forecasting  
**Forecasting granularity:** Weekly store-department demand

---

# 1. Project Overview

## 1.1 What are we building?

RetailPulse is an end-to-end machine learning and MLOps platform for retail demand forecasting.

It allows a retail business to:

1. Upload historical sales data.
    
2. Validate and preprocess the data.
    
3. Train and compare forecasting models.
    
4. Register and version trained models.
    
5. Generate future demand forecasts.
    
6. Monitor forecasting performance.
    
7. Detect data drift and changes in demand patterns.
    
8. Automatically initiate model retraining.
    
9. Evaluate new models before promoting them.
    
10. Manage inventory using demand predictions.
    

The project will also include a **Production Simulation Engine** that simulates the operation of a retail business using historical data.

This allows the platform to demonstrate production monitoring and automated retraining without requiring real customers or live retail data.

## 1.2 Main objectives

The project has two major objectives.

### Objective A: Build a useful forecasting application

Users should be able to explore sales data, generate forecasts, compare predictions with actual sales, and receive inventory recommendations.

### Objective B: Demonstrate production ML engineering

The platform should demonstrate:

- Reproducible ML experiments.
    
- Dataset and model versioning.
    
- Automated training pipelines.
    
- Model registry and lifecycle management.
    
- Model deployment and inference.
    
- Data drift monitoring.
    
- Prediction performance monitoring.
    
- Automated retraining.
    
- Model validation and promotion.
    
- Logging, testing, and observability.
    

The MLOps lifecycle is the main technical focus. The dashboard is the interface for managing and understanding it.

---

# 2. Project Scope

## 2.1 Main application modules

The application will contain the following modules:

|Module|Responsibility|
|---|---|
|Data Management|Upload, validate, and manage datasets|
|Sales Analytics|Explore historical sales and trends|
|Forecasting|Generate and display future demand|
|ML Experiments|Track and compare training runs|
|Model Registry|Manage model versions and production status|
|Production Simulation|Simulate business operations and new sales data|
|Model Monitoring|Monitor drift, accuracy, and system performance|
|Training Pipeline|Automate training and evaluation|
|Inventory Planning|Generate stock and replenishment recommendations|
|System Administration|Manage jobs, logs, and configuration|

## 2.2 User roles

For the first version, implement a simple user system with two roles:

**Administrator**

- Upload datasets.
    
- Manage training jobs.
    
- Start and configure simulations.
    
- Approve models.
    
- Manage deployments.
    

**Analyst**

- Explore sales.
    
- Generate forecasts.
    
- Compare predictions.
    
- View model performance.
    
- View inventory recommendations.
    

Authentication can initially be simple JWT-based authentication. Advanced multi-tenant permissions are outside the initial scope.

## 2.3 What is not included initially?

Avoid these features until the core application works:

- Real integrations with supermarket POS systems.
    
- Real-time streaming infrastructure such as Kafka.
    
- Kubernetes.
    
- Distributed model training.
    
- Complex multi-tenant enterprise authentication.
    
- LLM-based forecasting.
    
- Autonomous inventory purchasing.
    
- Mobile application.
    

These can be future extensions.

---

# 3. Dataset and Data Strategy

## 3.1 Primary dataset

Use the Walmart Recruiting Store Sales Forecasting dataset.

Dataset:  
[https://www.kaggle.com/competitions/walmart-recruiting-store-sales-forecasting](https://www.kaggle.com/competitions/walmart-recruiting-store-sales-forecasting)

It contains several related files:

- `train.csv`
    
- `test.csv`
    
- `features.csv`
    
- `stores.csv`
    
- `sampleSubmission.csv`
    

The training data contains historical weekly sales for different stores and departments.

The supporting files contain information such as:

- Store characteristics.
    
- Temperature.
    
- Fuel prices.
    
- Consumer price index.
    
- Unemployment.
    
- Promotional markdown information.
    
- Holiday indicators.
    

The dataset is suitable for demonstrating forecasting across multiple retail locations and departments.

Check the competition's dataset terms before redistributing the data. Do not commit the dataset itself to GitHub.

## 3.2 Dataset processing

Create a standardized internal dataset.

The canonical sales dataset should contain:

|Field|Description|
|---|---|
|date|Week date|
|store_id|Store identifier|
|department_id|Department identifier|
|weekly_sales|Actual weekly sales|
|is_holiday|Holiday indicator|
|temperature|Temperature|
|fuel_price|Fuel price|
|cpi|Consumer price index|
|unemployment|Unemployment rate|
|markdown_1...5|Promotional markdown features|

Keep the raw dataset unchanged. All cleaning and transformations should create new processed datasets.

## 3.3 Data validation

Implement validation for:

- Missing required columns.
    
- Invalid date formats.
    
- Duplicate store-department-date combinations.
    
- Missing sales values.
    
- Invalid numerical values.
    
- Unexpected data types.
    
- Negative or otherwise invalid sales values.
    
- Missing supporting records.
    
- Inconsistent identifiers.
    

Do not silently delete suspicious records.

Record validation results and make the user aware of rejected or modified rows.

## 3.4 Data leakage prevention

This is especially important for time-series forecasting.

Never randomly split observations into training and testing sets.

Use chronological splits.

Example:

- Training: earliest 70% of available periods.
    
- Validation: next 15%.
    
- Test: final 15%.
    

The exact dates should be determined from the actual dataset.

All feature engineering must respect the prediction timestamp.

For example, if forecasting week 20, a feature based on actual week 20 sales must not be used.

Any feature that would not be available at forecast-generation time must be excluded or handled explicitly.

---

# 4. Forecasting and ML Design

## 4.1 Forecasting problem

The first version will forecast weekly sales for each store-department combination.

Input:

- Historical sales.
    
- Store and department identifiers.
    
- Calendar information.
    
- Holiday information.
    
- Available external features.
    

Output:

- Predicted weekly sales.
    
- Forecast generation timestamp.
    
- Target week.
    
- Model version.
    
- Optional prediction interval.
    

Initial forecasting horizons:

- 1 week.
    
- 2 weeks.
    
- 4 weeks.
    

The first implementation should focus on one-week-ahead forecasting. Longer horizons can be introduced once the pipeline is reliable.

## 4.2 Models to implement

Implement models progressively.

### Model 1: Seasonal Naive

Use the sales from the previous equivalent seasonal period as the forecast.

This is a baseline against which more complex models should be compared.

### Model 2: Moving Average

Predict using the average of recent historical observations.

Example:

- Average of the previous 4 weeks.
    
- Average of the previous 8 weeks.
    

### Model 3: SARIMA

Use a statistical forecasting model for selected time series.

This provides a comparison against feature-based ML models.

### Model 4: LightGBM

This will be the primary machine learning model.

Transform the time-series problem into supervised learning.

Features should include:

**Lag features**

- Sales at lag 1.
    
- Sales at lag 2.
    
- Sales at lag 4.
    
- Sales at lag 8.
    
- Sales at lag 52, when sufficient history exists.
    

**Rolling features**

- Rolling mean over 4 weeks.
    
- Rolling mean over 8 weeks.
    
- Rolling standard deviation.
    
- Rolling minimum and maximum.
    

**Calendar features**

- Week of year.
    
- Month.
    
- Holiday indicator.
    

**Business features**

- Store ID.
    
- Department ID.
    
- Available markdown information.
    
- Available economic features.
    

Ensure rolling statistics are shifted appropriately so they do not include the target value.

### Model 5: Optional deep learning

After the other models work, consider an LSTM or Temporal Fusion Transformer.

This is an extension, not a prerequisite.

Do not add deep learning simply to increase the number of models. It must provide a meaningful comparison.

## 4.3 Experiment tracking

Use MLflow.

Every training run should record:

- Model name.
    
- Model version.
    
- Dataset version.
    
- Feature configuration.
    
- Training date range.
    
- Validation date range.
    
- Parameters.
    
- Metrics.
    
- Training duration.
    
- Model artifact location.
    
- Git commit, when available.
    

The platform should make it possible to reproduce a training run.

## 4.4 Evaluation metrics

Implement:

**MAE**

Mean absolute error. Measures average absolute prediction error.

**RMSE**

Root mean squared error. Penalizes large errors more heavily.

**WAPE**

Weighted absolute percentage error.

WAPE = sum(abs(actual - predicted)) / sum(abs(actual))

Handle zero total actual demand safely.

**MASE**

Mean absolute scaled error. Compares the forecasting model against a naive baseline.

Do not rely on MAPE as the main metric because it becomes problematic when actual sales are zero or close to zero.

Report metrics at several levels:

- Overall.
    
- Per store.
    
- Per department.
    
- Per store-department combination.
    
- Per forecast horizon.
    

The model selection policy should be configurable.

For example, choose the model with the lowest validation WAPE, subject to acceptable performance across important groups.

---

# 5. Production Simulation Engine

This is one of the most important components of RetailPulse.

It allows the platform to simulate a retail business operating over time.

## 5.1 Why is simulation necessary?

The project will not receive real sales data from customers.

However, the Walmart dataset already contains historical sales.

We can replay this historical data in chronological order.

The platform will behave as though the business is operating week by week.

The key is that future actual sales must remain hidden until the simulated business reaches the corresponding week.

## 5.2 Simulation workflow

Example:

1. Train a model using historical data up to a selected cutoff date.
    
2. Generate forecasts for the next week.
    
3. Store those forecasts in the database.
    
4. Advance the simulation by one week.
    
5. Reveal the actual sales for that week.
    
6. Compare predictions with actual sales.
    
7. Calculate monitoring metrics.
    
8. Update the dashboard.
    
9. Check whether retraining should be triggered.
    
10. Repeat.
    

The simulation should never expose future actual sales to the forecasting service before they become available.

## 5.3 Simulation modes

Implement two modes.

### Mode A: Historical Replay

Use the original historical sales records.

This allows the platform to reproduce realistic historical behavior.

The simulation engine controls when each record becomes available.

### Mode B: Scenario Simulation

Introduce controlled changes into the historical data.

Supported scenarios:

**Demand Increase**

- Increase demand for selected departments or products.
    
- Example: increase sales by 30%.
    

**Demand Decrease**

- Decrease sales by a configured percentage.
    

**Promotion**

- Increase demand for selected departments during a specified period.
    

**Seasonality Change**

- Introduce a different seasonal pattern.
    

**Demand Volatility**

- Add controlled random variation.
    

**Missing Data**

- Simulate incomplete sales records.
    

**New Products or Departments**

- Introduce previously unseen entities.
    

Scenario modifications must be stored separately from the original dataset.

Every simulation run should record its scenario configuration and random seed so that it can be reproduced.

## 5.4 Simulation controls

Create a dashboard page that allows users to:

- Create a simulation.
    
- Select a dataset.
    
- Select an initial training cutoff.
    
- Select a production model.
    
- Choose simulation mode.
    
- Select a scenario.
    
- Start and pause execution.
    
- Advance one week manually.
    
- Run automatically.
    
- Reset the simulation.
    
- View the simulation timeline.
    

For the first version, use manual advancement.

Automatic scheduled advancement can be added later.

---

# 6. Forecast Storage and Monitoring

## 6.1 Forecast persistence

Every generated forecast must be stored before actual sales are revealed.

Each forecast record should include:

- Forecast ID.
    
- Simulation ID, if applicable.
    
- Store ID.
    
- Department ID.
    
- Target week.
    
- Predicted sales.
    
- Model version.
    
- Forecast generation timestamp.
    
- Forecast horizon.
    
- Optional lower and upper prediction bounds.
    

This is essential for accurate monitoring.

A forecast should never be overwritten when a new model is deployed.

Keep historical predictions.

## 6.2 Actual sales arrival

When the simulation advances:

1. The simulation engine retrieves the actual sales for the new period.
    
2. It marks those records as available.
    
3. The monitoring service retrieves the corresponding forecasts.
    
4. It matches forecasts and actual sales.
    
5. It calculates performance metrics.
    
6. It stores the monitoring results.
    

Do not allow future actual sales to be accessed by the forecasting pipeline.

## 6.3 Performance monitoring

Monitor:

- MAE.
    
- RMSE.
    
- WAPE.
    
- MASE, where appropriate.
    
- Forecast bias.
    
- Error by store.
    
- Error by department.
    
- Error by horizon.
    

Track these metrics over time.

For example, compare the last four evaluation windows against the preceding four windows.

A model may perform well overall but poorly for specific stores or departments. The dashboard should expose this.

## 6.4 Data drift monitoring

Monitor changes in the input data distribution.

Examples:

- Sales lag features.
    
- Rolling averages.
    
- Prices or markdowns, when available.
    
- External economic features.
    
- Calendar-related features.
    

Possible methods:

- Population Stability Index.
    
- Kolmogorov-Smirnov test.
    
- Distribution comparisons.
    
- Evidently reports.
    

Choose suitable methods based on feature type.

Data drift should trigger investigation, not automatically mean the model is inaccurate.

## 6.5 Prediction monitoring

Monitor:

- Distribution of predicted sales.
    
- Negative predictions.
    
- Unusually high predictions.
    
- Prediction volume.
    
- Changes in prediction averages.
    
- Changes in prediction variance.
    

Enforce basic prediction validation before saving results.

For example, retail sales forecasts should not be negative. Apply an appropriate business constraint, and record when it changes a model output.

## 6.6 Infrastructure monitoring

Track:

- API response time.
    
- API error rate.
    
- Request volume.
    
- Training duration.
    
- Pipeline failures.
    
- Resource consumption, where practical.
    

Use application logging and Prometheus/Grafana when the basic application is functioning.

---

# 7. Automated Retraining and Model Promotion

## 7.1 Retraining triggers

Implement configurable triggers.

Examples:

**Performance degradation**

- WAPE exceeds a configured threshold for multiple consecutive evaluation windows.
    

**Scheduled retraining**

- Retrain after a specified number of newly available weeks.
    

**Data drift**

- Significant drift triggers investigation or an optional retraining request.
    

**Manual retraining**

- Administrator requests a new training run.
    

Avoid retraining for every minor change.

## 7.2 Candidate model workflow

When retraining starts:

1. Retrieve the eligible training data.
    
2. Validate the dataset.
    
3. Build features.
    
4. Train candidate models.
    
5. Evaluate candidates.
    
6. Compare them with the current production model.
    
7. Apply promotion rules.
    
8. Register the candidate in MLflow.
    
9. Promote or reject the candidate.
    

## 7.3 Model promotion policy

A candidate must pass configured checks before promotion.

Possible rules:

- Candidate WAPE must be lower than the current model's WAPE.
    
- Candidate MAE must not exceed a defined tolerance.
    
- Performance must not deteriorate significantly for important departments.
    
- Model artifact must load successfully.
    
- Inference test must pass.
    

For a fair comparison, evaluate candidate and production models on the same chronological validation window.

## 7.4 Model rollback

Keep the previous production model available.

If a newly promoted model causes issues:

- Mark it as failed or rolled back.
    
- Reactivate the previous model.
    
- Record the rollback event.
    
- Keep all historical forecasts and model versions.
    

Do not delete older model artifacts.

---

# 8. Inventory Planning

This is a business-facing extension.

Use forecasts to estimate inventory requirements.

## 8.1 Initial calculation

Reorder quantity:

max(0, expected demand + safety stock - current inventory)

For the first version, current inventory and safety stock can be entered manually.

## 8.2 Later improvements

Add:

- Supplier lead time.
    
- Existing purchase orders.
    
- Safety stock based on demand uncertainty.
    
- Service-level targets.
    
- Prediction intervals.
    
- Stockout risk.
    

Do not present a simplified reorder calculation as a complete inventory optimization algorithm.

---

# 9. System Architecture

Use a modular monolith architecture initially.

This means separate logical modules in one backend application rather than many independently deployed microservices.

## 9.1 Main components

**Frontend**

- React.
    
- TypeScript.
    
- Charting library.
    
- API client.
    

**Backend**

- FastAPI.
    
- Business logic.
    
- API endpoints.
    
- Authentication.
    
- Database integration.
    

**ML layer**

- Data processing.
    
- Feature engineering.
    
- Training.
    
- Evaluation.
    
- Forecast generation.
    
- Monitoring.
    

**Orchestration**

- Prefect for training, forecasting, and monitoring workflows.
    

**Experiment tracking**

- MLflow.
    

**Database**

- PostgreSQL.
    

**Artifact storage**

- Local storage initially.
    
- MinIO later for S3-compatible object storage.
    

**Containerization**

- Docker Compose.
    

## 9.2 Architecture flow

```
                    React Frontend
                          |
                          |
                     FastAPI
                          |
          +---------------+----------------+
          |               |                |
      PostgreSQL       ML Services      Prefect
          |               |                |
          |          Training Pipeline     |
          |          Forecasting          |
          |          Evaluation           |
          |          Monitoring           |
          |                                |
          +------------ MLflow ------------+
                          |
                     Model Registry
                          |
                    Model Artifacts
                          |
                   Local / MinIO Storage
```

The simulation engine should communicate with the backend and forecasting/monitoring workflows through well-defined service interfaces.

Do not let the frontend directly interact with MLflow or the database.

## 9.3 Technology stack

|Component|Technology|
|---|---|
|Programming language|Python|
|ML|Pandas, NumPy, Scikit-learn, LightGBM, Statsmodels|
|Deep learning extension|PyTorch|
|Backend|FastAPI|
|Frontend|React + TypeScript|
|Database|PostgreSQL|
|ORM|SQLAlchemy|
|Validation|Pydantic|
|Experiment tracking|MLflow|
|Data versioning|DVC|
|Orchestration|Prefect|
|Drift monitoring|Evidently|
|Artifact storage|MinIO or local storage|
|Containers|Docker|
|Testing|Pytest|
|Frontend testing|Vitest / React Testing Library|
|API documentation|FastAPI OpenAPI|
|Infrastructure monitoring|Prometheus + Grafana|

Use a stable, mutually compatible set of package versions and pin them in dependency files.

---

# 10. Database Design

Use PostgreSQL for application data and metadata.

MLflow should own its experiment and model-tracking metadata.

DVC should manage dataset versioning rather than duplicating dataset artifacts in PostgreSQL.

## 10.1 Main tables

### users

- id
    
- email
    
- password_hash
    
- role
    
- created_at
    

### datasets

- id
    
- name
    
- description
    
- source
    
- version
    
- file_path
    
- status
    
- row_count
    
- created_at
    

### dataset_validation_results

- id
    
- dataset_id
    
- validation_status
    
- errors
    
- warnings
    
- created_at
    

### stores

- id
    
- external_store_id
    
- metadata
    

### departments

- id
    
- external_department_id
    
- metadata
    

### sales

- id
    
- dataset_id
    
- store_id
    
- department_id
    
- date
    
- weekly_sales
    
- is_holiday
    
- supporting_features
    

Use appropriate indexes and enforce uniqueness for dataset/store/department/date combinations.

### experiments

- id
    
- mlflow_run_id
    
- dataset_id
    
- model_name
    
- status
    
- metrics
    
- created_at
    

This table is an application-facing reference to MLflow, not a replacement for it.

### model_versions

- id
    
- mlflow_model_name
    
- mlflow_version
    
- model_type
    
- dataset_version
    
- metrics
    
- status
    
- created_at
    

### deployments

- id
    
- model_version_id
    
- deployment_name
    
- status
    
- activated_at
    
- deactivated_at
    

### simulations

- id
    
- name
    
- dataset_id
    
- initial_training_cutoff
    
- current_period
    
- simulation_mode
    
- scenario_configuration
    
- random_seed
    
- status
    
- created_at
    

### forecasts

- id
    
- simulation_id
    
- store_id
    
- department_id
    
- target_date
    
- predicted_sales
    
- model_version_id
    
- forecast_generated_at
    
- horizon
    
- lower_bound
    
- upper_bound
    

### actual_sales

- id
    
- simulation_id
    
- store_id
    
- department_id
    
- date
    
- actual_sales
    
- revealed_at
    

### monitoring_results

- id
    
- simulation_id
    
- model_version_id
    
- evaluation_period
    
- metrics
    
- drift_results
    
- created_at
    

### training_jobs

- id
    
- prefect_flow_run_id
    
- status
    
- trigger_type
    
- started_at
    
- completed_at
    
- result
    

### system_events

- id
    
- event_type
    
- severity
    
- message
    
- metadata
    
- created_at
    

Use JSONB for flexible metric and configuration objects where appropriate. Do not put all relational data into JSONB.

---

# 11. Backend API Design

Use REST APIs initially.

Organize routes by domain.

## 11.1 Authentication

```
POST /api/v1/auth/register
POST /api/v1/auth/login
GET  /api/v1/auth/me
```

## 11.2 Datasets

```
POST /api/v1/datasets/upload
GET  /api/v1/datasets
GET  /api/v1/datasets/{dataset_id}
POST /api/v1/datasets/{dataset_id}/validate
```

## 11.3 Sales analytics

```
GET /api/v1/sales/summary
GET /api/v1/sales/trends
GET /api/v1/sales/by-store
GET /api/v1/sales/by-department
```

## 11.4 Training

```
POST /api/v1/training/start
GET  /api/v1/training/jobs
GET  /api/v1/training/jobs/{job_id}
POST /api/v1/training/jobs/{job_id}/cancel
```

## 11.5 Experiments and models

```
GET  /api/v1/experiments
GET  /api/v1/experiments/{experiment_id}
GET  /api/v1/models
GET  /api/v1/models/{model_id}
POST /api/v1/models/{model_id}/promote
POST /api/v1/models/{model_id}/rollback
```

## 11.6 Forecasting

```
POST /api/v1/forecasts/generate
GET  /api/v1/forecasts
GET  /api/v1/forecasts/{forecast_id}
GET  /api/v1/forecasts/compare
```

## 11.7 Simulation

```
POST /api/v1/simulations
GET  /api/v1/simulations
GET  /api/v1/simulations/{simulation_id}
POST /api/v1/simulations/{simulation_id}/start
POST /api/v1/simulations/{simulation_id}/pause
POST /api/v1/simulations/{simulation_id}/advance
POST /api/v1/simulations/{simulation_id}/reset
```

## 11.8 Monitoring

```
GET /api/v1/monitoring/overview
GET /api/v1/monitoring/performance
GET /api/v1/monitoring/drift
GET /api/v1/monitoring/predictions
GET /api/v1/monitoring/events
```

## 11.9 Inventory

```
GET  /api/v1/inventory/recommendations
POST /api/v1/inventory/current-stock
GET  /api/v1/inventory/stockout-risk
```

Use pagination for large results.

Use Pydantic schemas for all request and response payloads.

Long-running training and monitoring workflows should run asynchronously. API requests should return job identifiers rather than waiting for model training to finish.

---

# 12. Frontend Design

Use React and TypeScript.

Suggested pages:

## 12.1 Overview Dashboard

Display:

- Total stores.
    
- Total departments.
    
- Number of products or store-department series.
    
- Active model.
    
- Latest forecast.
    
- Latest model metrics.
    
- Recent monitoring alerts.
    
- Training job status.
    

## 12.2 Data Management

Features:

- Upload dataset.
    
- View datasets.
    
- Inspect schema.
    
- View validation errors.
    
- View data quality summary.
    
- Manage dataset versions.
    

## 12.3 Sales Analytics

Features:

- Sales trends.
    
- Sales by store.
    
- Sales by department.
    
- Holiday effects.
    
- Historical demand distributions.
    

## 12.4 Forecast Explorer

Features:

- Select store.
    
- Select department.
    
- Select forecasting horizon.
    
- View historical actual sales.
    
- View forecast.
    
- Compare forecasts from different models.
    
- View prediction intervals when available.
    

## 12.5 Experiment Management

Features:

- List training runs.
    
- Compare model metrics.
    
- View model parameters.
    
- View training date ranges.
    
- View dataset versions.
    
- Register candidate models.
    

## 12.6 Model Registry

Features:

- List model versions.
    
- View model status.
    
- View evaluation results.
    
- Promote candidate model.
    
- Roll back production model.
    

## 12.7 Simulation Control

Features:

- Create simulation.
    
- Select simulation mode.
    
- Select scenario.
    
- Start and pause.
    
- Advance one week.
    
- Run automatically.
    
- Reset simulation.
    
- View simulation timeline.
    

## 12.8 Monitoring Dashboard

Features:

- MAE, RMSE, WAPE.
    
- Forecast versus actual chart.
    
- Error over time.
    
- Data drift reports.
    
- Prediction distribution.
    
- Model version history.
    
- Alerts.
    
- Retraining events.
    

## 12.9 Inventory Planning

Features:

- Forecast-based demand.
    
- Current stock.
    
- Suggested reorder.
    
- Stockout risk.
    
- Safety stock configuration.
    

Keep the UI functional and clean. Do not spend excessive time on visual polish before the backend works.

---

# 13. Testing Strategy

Testing is part of the project, not a final optional task.

## 13.1 Unit tests

Test:

- Data cleaning.
    
- Feature engineering.
    
- Lag calculations.
    
- Rolling statistics.
    
- Forecasting functions.
    
- Metric calculations.
    
- Drift detection.
    
- Inventory calculations.
    
- Model selection rules.
    

## 13.2 Integration tests

Test:

- Dataset upload and validation.
    
- Database persistence.
    
- MLflow experiment creation.
    
- Model registration.
    
- Model loading.
    
- Forecast storage.
    
- Simulation advancement.
    
- Actual-sales matching.
    
- Monitoring result creation.
    
- Retraining job creation.
    

## 13.3 End-to-end tests

Test the following complete scenario:

1. Upload a dataset.
    
2. Validate it.
    
3. Start a training run.
    
4. Register a model.
    
5. Deploy the model.
    
6. Create a simulation.
    
7. Generate forecasts.
    
8. Advance the simulation.
    
9. Reveal actual sales.
    
10. Calculate monitoring metrics.
    
11. Introduce demand drift.
    
12. Detect degraded performance.
    
13. Trigger retraining.
    
14. Evaluate the candidate.
    
15. Promote or reject it.
    

## 13.4 Important ML tests

Specifically test:

- No future information enters features.
    
- Chronological splits are correct.
    
- Predictions are finite.
    
- Predictions satisfy business constraints.
    
- Model artifacts can be reloaded.
    
- Forecasts retain their original model version.
    
- Candidate models are evaluated on comparable periods.
    
- Retraining does not overwrite production models prematurely.
    

---

# 14. Deployment and Infrastructure

## 14.1 Initial local deployment

Use Docker Compose.

Initial services:

```
frontend
backend
postgres
mlflow
prefect-server
```

The backend and Prefect worker can initially share the same application image but should run as separate processes.

Mount persistent volumes for:

- PostgreSQL.
    
- MLflow artifacts.
    
- Dataset files.
    
- Model artifacts.
    
- Prefect data, where required.
    

Add MinIO later if object-storage behavior is needed.

## 14.2 Environment configuration

Use `.env` files for local development.

Provide `.env.example` with placeholders.

Never commit:

- Passwords.
    
- API keys.
    
- Secret tokens.
    
- Private credentials.
    
- Real customer data.
    

## 14.3 Production readiness

Before considering the project complete, verify:

- Services start through Docker Compose.
    
- Database migrations work.
    
- Health checks work.
    
- Errors are logged.
    
- Secrets are configured outside source code.
    
- Data and model artifacts persist across restarts.
    
- The application can recover from a failed training job.
    
- A previous model can be restored.
    

---

# 15. Repository Structure

Use a modular structure.

```
retailpulse/
│
├── backend/
│   ├── app/
│   │   ├── api/
│   │   │   └── v1/
│   │   ├── core/
│   │   ├── database/
│   │   ├── models/
│   │   ├── schemas/
│   │   ├── services/
│   │   └── main.py
│   ├── migrations/
│   └── tests/
│
├── ml/
│   ├── data/
│   │   ├── ingestion/
│   │   ├── validation/
│   │   └── preprocessing/
│   ├── features/
│   ├── models/
│   │   ├── baselines/
│   │   ├── statistical/
│   │   └── machine_learning/
│   ├── training/
│   ├── evaluation/
│   ├── inference/
│   └── monitoring/
│
├── pipelines/
│   ├── training/
│   ├── forecasting/
│   ├── monitoring/
│   └── retraining/
│
├── simulation/
│   ├── engine.py
│   ├── replay.py
│   ├── scenarios.py
│   └── tests/
│
├── frontend/
│   ├── src/
│   │   ├── api/
│   │   ├── components/
│   │   ├── features/
│   │   ├── hooks/
│   │   ├── layouts/
│   │   ├── pages/
│   │   └── types/
│   └── package.json
│
├── configs/
├── data/
│   ├── raw/
│   ├── processed/
│   └── external/
│
├── notebooks/
├── infrastructure/
│   ├── docker/
│   └── monitoring/
│
├── docs/
│   ├── architecture.md
│   ├── api.md
│   ├── data_dictionary.md
│   └── decisions/
│
├── tests/
├── docker-compose.yml
├── .env.example
├── .gitignore
├── README.md
└── pyproject.toml
```

Do not create every directory immediately. Add modules when their implementation begins.

---

# 16. Implementation Roadmap

Implement the project in milestones.

Every milestone should have working code, tests, and documentation before proceeding.

## Milestone 0 — Project setup

Tasks:

- Create repository.
    
- Configure Python environment.
    
- Configure frontend environment.
    
- Set up Git.
    
- Add code formatting and linting.
    
- Add initial README.
    
- Create basic Docker configuration.
    

Deliverable:  
A clean, runnable project skeleton.

Acceptance criteria:

- Backend starts.
    
- Frontend starts.
    
- Health endpoint works.
    
- Git repository is clean.
    
- Dependencies are pinned.
    

## Milestone 1 — Dataset exploration and preparation

Tasks:

- Download Walmart dataset.
    
- Inspect all files.
    
- Understand relationships between files.
    
- Build data loading scripts.
    
- Implement validation.
    
- Handle missing data.
    
- Merge supporting features.
    
- Create canonical sales dataset.
    
- Create chronological data splits.
    
- Save data-processing metadata.
    

Deliverable:  
A reproducible data preparation pipeline.

Acceptance criteria:

- Raw data remains unchanged.
    
- Processed data has a documented schema.
    
- Duplicate records are detected.
    
- Missing values are handled explicitly.
    
- Train, validation, and test periods are chronological.
    
- No future leakage exists.
    

## Milestone 2 — Forecasting models

Tasks:

- Implement seasonal naive.
    
- Implement moving average.
    
- Implement SARIMA for selected series.
    
- Implement LightGBM.
    
- Build feature engineering.
    
- Implement evaluation metrics.
    
- Compare models.
    
- Save evaluation reports.
    

Deliverable:  
A working forecasting experiment.

Acceptance criteria:

- Models train successfully.
    
- Evaluation is reproducible.
    
- Metrics are recorded.
    
- Model predictions are valid.
    
- The main ML model is compared against a baseline.
    

## Milestone 3 — MLflow and DVC

Tasks:

- Configure MLflow tracking.
    
- Log parameters.
    
- Log metrics.
    
- Save model artifacts.
    
- Register model versions.
    
- Add dataset versioning with DVC.
    
- Record code and dataset references.
    

Deliverable:  
Reproducible model experiments.

Acceptance criteria:

- Every training run is tracked.
    
- Model artifacts can be loaded.
    
- Experiments can be compared.
    
- Dataset versions are traceable.
    

## Milestone 4 — Backend and database

Tasks:

- Configure PostgreSQL.
    
- Implement SQLAlchemy models.
    
- Add database migrations.
    
- Build FastAPI application.
    
- Implement dataset endpoints.
    
- Implement analytics endpoints.
    
- Implement training job endpoints.
    
- Implement experiment and model endpoints.
    

Deliverable:  
A functional backend.

Acceptance criteria:

- APIs are documented.
    
- Data is persisted.
    
- Validation errors are handled.
    
- Training runs can be requested asynchronously.
    
- Integration tests pass.
    

## Milestone 5 — Forecasting service

Tasks:

- Load approved model from MLflow.
    
- Implement inference service.
    
- Validate forecast inputs.
    
- Generate weekly forecasts.
    
- Store forecasts.
    
- Associate each forecast with its model version.
    
- Add forecast retrieval endpoints.
    

Deliverable:  
A deployed forecasting API.

Acceptance criteria:

- Model loading works.
    
- Forecast requests work.
    
- Forecasts are persisted.
    
- Historical forecasts are preserved.
    
- API errors are handled.
    

## Milestone 6 — Production simulation

Tasks:

- Implement simulation engine.
    
- Add historical replay.
    
- Add simulation state management.
    
- Add manual advancement.
    
- Implement actual-sales revelation.
    
- Implement forecast matching.
    
- Add simulation scenarios.
    
- Store simulation events.
    

Deliverable:  
A simulated production environment.

Acceptance criteria:

- Future actuals remain hidden.
    
- Forecasts are generated before actuals are revealed.
    
- Simulation can advance one week at a time.
    
- Simulation state persists.
    
- Scenarios are reproducible.
    

## Milestone 7 — Monitoring

Tasks:

- Implement delayed forecast evaluation.
    
- Calculate monitoring metrics.
    
- Store performance history.
    
- Implement data drift detection.
    
- Implement prediction monitoring.
    
- Implement system monitoring.
    
- Create monitoring alerts.
    

Deliverable:  
A working monitoring service.

Acceptance criteria:

- Forecasts are matched with actuals correctly.
    
- Metrics are calculated at different levels.
    
- Drift results are stored.
    
- Monitoring history is preserved.
    
- Alerts are generated based on configured rules.
    

## Milestone 8 — Automated retraining

Tasks:

- Configure Prefect.
    
- Implement training flow.
    
- Implement evaluation flow.
    
- Implement retraining triggers.
    
- Implement candidate model evaluation.
    
- Implement promotion rules.
    
- Implement rollback.
    
- Record model lifecycle events.
    

Deliverable:  
An automated model lifecycle.

Acceptance criteria:

- Retraining can be triggered manually.
    
- Retraining can be triggered by monitoring rules.
    
- Candidates are evaluated before promotion.
    
- Production models are not overwritten prematurely.
    
- Rollback works.
    

## Milestone 9 — Frontend

Tasks:

- Build dashboard layout.
    
- Add authentication.
    
- Build data management page.
    
- Build sales analytics.
    
- Build forecast explorer.
    
- Build experiment and registry pages.
    
- Build simulation controls.
    
- Build monitoring dashboard.
    
- Build inventory recommendations.
    

Deliverable:  
A usable web application.

Acceptance criteria:

- Frontend communicates with backend.
    
- Loading and error states work.
    
- Charts show actual persisted data.
    
- User actions trigger real backend operations.
    
- Important workflows work end to end.
    

## Milestone 10 — Final deployment and documentation

Tasks:

- Complete Docker Compose setup.
    
- Add persistent volumes.
    
- Add service health checks.
    
- Add logging.
    
- Add end-to-end tests.
    
- Document setup.
    
- Document architecture.
    
- Document model evaluation.
    
- Record a demonstration of the simulation.
    

Deliverable:  
A reproducible, self-hosted MLOps application.

Acceptance criteria:

- A new user can run the project using documented steps.
    
- Data and model artifacts persist.
    
- Services recover after restart.
    
- The full lifecycle can be demonstrated.
    
- Known limitations are documented.
    

---

# 17. Claude Code Development Workflow

This section is particularly important.

Do not give Claude Code the entire specification and ask it to implement everything at once.

Use it as an engineering assistant, implementing one milestone and one feature at a time.

## 17.1 Initial project instructions

Create a `CLAUDE.md` file in the project root.

Include:

- Project overview.
    
- Architecture.
    
- Technology stack.
    
- Repository structure.
    
- Coding standards.
    
- Testing requirements.
    
- Data leakage rules.
    
- MLOps design principles.
    
- Current milestone.
    
- Important implementation decisions.
    

Claude Code should read this file before making changes.

## 17.2 Rules for Claude Code

Use the following engineering rules:

1. Understand the existing project before modifying files.
    
2. Do not rewrite working modules without a reason.
    
3. Do not invent dataset columns.
    
4. Inspect the actual dataset before implementing preprocessing.
    
5. Do not introduce future data leakage.
    
6. Use type hints and clear interfaces.
    
7. Write tests for business logic.
    
8. Keep configuration outside source code.
    
9. Avoid unnecessary abstractions.
    
10. Do not add technologies that are not justified by the current milestone.
    
11. Update documentation when architecture changes.
    
12. Run relevant tests before declaring a task complete.
    
13. Explain major implementation decisions.
    
14. Never silently change model promotion or monitoring rules.
    

## 17.3 Initial Claude Code prompt

Start with this prompt after creating the repository:

```
I want you to help me build RetailPulse, an end-to-end retail
demand forecasting and MLOps platform.

Read the project's CLAUDE.md and project specification before
doing anything.

For now, do not implement the entire application.

Your task is to:

1. Inspect the current repository.
2. Identify what is already implemented.
3. Compare the current state with the project specification.
4. Propose the smallest reasonable implementation plan
   for the next milestone.
5. Identify any architectural decisions that need clarification.
6. List the files you expect to create or modify.

Do not modify files until I approve the plan.

Follow the existing architecture and avoid unnecessary
complexity.
```

## 17.4 Milestone implementation prompt

Use this for each milestone:

```
We are implementing Milestone [NUMBER]: [NAME].

Read CLAUDE.md and the project specification.

First inspect the existing code.

Implement only the requirements belonging to this milestone.

Requirements:

- Follow the established architecture.
- Use type hints.
- Add appropriate tests.
- Handle errors explicitly.
- Avoid unnecessary dependencies.
- Do not implement future milestones prematurely.
- Preserve existing working functionality.
- Update documentation when necessary.

Before coding:
1. Explain your implementation plan.
2. Identify the files you will create or modify.
3. Identify potential risks.

After coding:
1. Run relevant tests.
2. Fix failures.
3. Summarize implemented functionality.
4. List any incomplete items.
5. Explain how I can manually verify the result.

Do not claim success if tests were not executed.
```

## 17.5 Debugging prompt

When something fails:

```
Investigate this issue without making unrelated changes.

First:
1. Reproduce or inspect the failure.
2. Identify the root cause.
3. Explain why it happens.
4. Propose the smallest appropriate fix.

Then implement the fix and add a regression test.

Do not hide the error, bypass validation, or weaken existing tests.
Run the relevant test suite afterward.
```

## 17.6 Code review prompt

After each milestone:

```
Perform a code review of the current implementation.

Focus on:

- Correctness.
- Data leakage.
- ML evaluation methodology.
- Model versioning.
- Data consistency.
- Error handling.
- Security.
- Testing.
- Maintainability.
- Unnecessary complexity.

Identify critical and high-priority issues first.

Do not rewrite the project. Provide findings with file references
and recommended fixes.
```

---

# 18. Definition of Done

The project is considered complete when the following workflow works end to end:

1. Upload historical retail data.
    
2. Validate and preprocess the data.
    
3. Train several forecasting models.
    
4. Track experiments using MLflow.
    
5. Register a selected model.
    
6. Deploy the model through an inference API.
    
7. Generate forecasts.
    
8. Store forecasts with model-version metadata.
    
9. Start a historical production simulation.
    
10. Reveal actual sales progressively.
    
11. Monitor forecasting performance.
    
12. Detect simulated data drift.
    
13. Trigger a retraining pipeline.
    
14. Train and evaluate a candidate model.
    
15. Promote or reject the candidate.
    
16. Roll back to a previous model if necessary.
    
17. Visualize the complete lifecycle in the dashboard.
    

The system should also be reproducible, tested, documented, and runnable using Docker Compose.

---

# 19. Suggested Future Extensions

Only consider these after the main project is complete.

- Deep learning forecasting with LSTM or Temporal Fusion Transformer.
    
- Probabilistic forecasting and prediction intervals.
    
- Multi-level hierarchical forecasting.
    
- More advanced inventory optimization.
    
- Demand forecasting across multiple datasets.
    
- Scheduled simulation.
    
- Cloud deployment.
    
- Kubernetes.
    
- CI/CD for application and ML pipelines.
    
- Feature store.
    
- Model explainability.
    
- Advanced alerting and notification integrations.
    

---

# 20. Final Implementation Priorities

If you need to prioritize your time, use this order:

|Priority|Component|
|---|---|
|Critical|Data preparation and leakage-safe forecasting|
|Critical|Model evaluation and experiment tracking|
|Critical|Model registry and inference API|
|Critical|Production simulation|
|Critical|Forecast performance monitoring|
|Critical|Automated retraining and model promotion|
|High|Data drift monitoring|
|High|Frontend dashboard|
|High|Inventory recommendations|
|Later|Deep learning models|
|Later|Advanced infrastructure|

**The most important principle: build a working ML lifecycle first, then build the application around it.**

A polished dashboard cannot compensate for an unreliable forecasting pipeline. The strongest version of RetailPulse will be one where every forecast, experiment, model version, monitoring result, and retraining decision can be traced and reproduced.

---

# Reference Links

- Walmart dataset: [https://www.kaggle.com/competitions/walmart-recruiting-store-sales-forecasting](https://www.kaggle.com/competitions/walmart-recruiting-store-sales-forecasting)
    
- MLflow: [https://mlflow.org/docs/latest/](https://mlflow.org/docs/latest/)
    
- DVC: [https://dvc.org/doc](https://dvc.org/doc)
    
- Prefect: [https://docs.prefect.io/](https://docs.prefect.io/)
    
- FastAPI: [https://fastapi.tiangolo.com/](https://fastapi.tiangolo.com/)
    
- Evidently: [https://docs.evidentlyai.com/](https://docs.evidentlyai.com/)
    
- LightGBM: [https://lightgbm.readthedocs.io/](https://lightgbm.readthedocs.io/)
    
- PostgreSQL: [https://www.postgresql.org/docs/](https://www.postgresql.org/docs/)
    
- Docker Compose: [https://docs.docker.com/compose/](https://docs.docker.com/compose/)
    
- React: [https://react.dev/](https://react.dev/)