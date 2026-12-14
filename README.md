# 🚦 Event-Driven Congestion Response System

An explainable AI-based decision support system for traffic incident management. The system predicts road-closure likelihood using a machine learning model and combines it with operational complexity rules to recommend response levels, manpower allocation, barricading strategies, and diversion plans.

---

## Problem Statement

Traffic incidents such as accidents, protests, water logging, VIP movements, and construction activities can severely affect road mobility. Traditional response mechanisms often rely on manual assessment, which may delay decision-making and resource deployment.

This project provides a data-driven framework that:

* Predicts closure likelihood using machine learning.
* Calibrates probabilities for reliable risk estimation.
* Evaluates operational complexity.
* Recommends response levels.
* Estimates required officers.
* Suggests barricading and diversion strategies.

---

# System Architecture

```text
Raw Event Data
       ↓
Feature Engineering
       ↓
CatBoost Classification Model
       ↓
Raw Closure Probability
       ↓
Platt Calibration
       ↓
Calibrated Closure Probability
       ↓
Risk Band Assignment
       ↓
Operational Complexity Layer
       ↓
Response Level Engine
       ↓
Officer Allocation
       ↓
Barricading Strategy
       ↓
Diversion Recommendation
       ↓
Interactive Streamlit Dashboard
```

---

# Project Structure

```text
ml-chall/
│
├── data/
│   ├── raw/
│   │     └── events.csv
│   └── processed/
│
├── models/
│   ├── closure_predictor.cbm
│   └── calibrator.pkl
│
├── outputs/
│   └── final_pipeline_output.csv
│
├── notebooks/
│   │
│   ├── 02_Feature_Engineering.ipynb
│   ├── 03_Closure_Prediction_Model.ipynb
│   ├── 04_Impact_Assessment_and_Response_Engine.ipynb
│   └── 06_Final_Demo.ipynb
│
├── final_pipeline.py
├── streamlit_app.py
├── requirements.txt
└── README.md
```

---

# Execution Sequence

The files are executed in the following order:

```text
1. Raw Event Dataset
          ↓
2. 02_Feature_Engineering.ipynb
          ↓
3. 03_Closure_Prediction_Model.ipynb
          ↓
4. Train CatBoost Model
          ↓
5. Save closure_predictor.cbm
          ↓
6. Train Probability Calibrator
          ↓
7. Save calibrator.pkl
          ↓
8. 04_Impact_Assessment_and_Response_Engine.ipynb
          ↓
9. final_pipeline.py
          ↓
10. 06_Final_Demo.ipynb
          ↓
11. streamlit_app.py
```

---

# Solution Overview

The proposed solution combines machine learning with explainable rule-based operational logic.

### Machine Learning Layer

* Feature Engineering
* CatBoost Classification
* Probability Calibration (Platt Scaling)

### Decision Layer

* Risk Categorization
* Complexity Assessment
* Response Level Determination

### Operational Layer

* Officer Estimation
* Barricading Recommendations
* Diversion Strategy Generation

### Presentation Layer

* Interactive Streamlit Dashboard
* Single Event Prediction
* Batch CSV Processing

---

# File Description

---

## 02_Feature_Engineering.ipynb

### Purpose

Transform raw event records into model-ready features.

### Tasks Performed

* Data cleaning
* Missing value handling
* Event cause normalization
* Datetime processing
* Peak-hour extraction
* Weekend identification
* Corridor importance mapping
* Feature creation

### Output

Processed features used for model training.

---

## 03_Closure_Prediction_Model.ipynb

### Purpose

Train the closure prediction model.

### Tasks Performed

* Train-test split
* CatBoost training
* Performance evaluation
* Probability estimation
* Platt calibration

### Output

```text
models/
├── closure_predictor.cbm
└── calibrator.pkl
```

---

## 04_Impact_Assessment_and_Response_Engine.ipynb

### Purpose

Develop the operational response framework.

### Tasks Performed

* Complexity scoring
* Corridor importance analysis
* Risk categorization
* Response level design
* Officer estimation
* Barricading policies
* Diversion logic

### Output

Explainable response recommendations.

---

## final_pipeline.py

### Purpose

Production-ready inference pipeline.

### Pipeline

```text
Raw Event
      ↓
Feature Engineering
      ↓
CatBoost Prediction
      ↓
Probability Calibration
      ↓
Risk Classification
      ↓
Complexity Assessment
      ↓
Response Level
      ↓
Officer Allocation
      ↓
Barricading Strategy
      ↓
Diversion Recommendation
```

### Output

```text
final_pipeline_output.csv
```

Contains:

* Closure probability
* Risk category
* Complexity score
* Response level
* Officer count
* Barricading strategy
* Diversion recommendation

---

## 06_Final_Demo.ipynb

### Purpose

Validation and demonstration notebook.

### Tasks Performed

* Risk distribution analysis
* Response-level statistics
* Officer statistics
* Event-wise examples
* Recommendation validation
* Pipeline demonstration

---

## streamlit_app.py

### Purpose

Interactive web application.

### Features

#### Single Event Prediction

User enters:

* Event type
* Event cause
* Priority
* Corridor
* Date and time

System predicts:

* Closure probability
* Risk level
* Response level
* Officers required
* Barricading strategy
* Diversion recommendation

---

#### Batch CSV Prediction

Allows users to upload multiple events and obtain:

* Risk distribution
* Response distribution
* Scored output CSV

---

## Models

### closure_predictor.cbm

CatBoost model used to estimate closure probability.

### calibrator.pkl

Platt scaling model used for probability calibration.

---

# Risk Categories

| Probability | Risk     |
| ----------- | -------- |
| <0.05       | Low      |
| 0.05–0.15   | Medium   |
| 0.15–0.35   | High     |
| ≥0.35       | Critical |

---

# Response Levels

| Level | Officers |
| ----- | -------- |
| L1    | 2–5      |
| L2    | 5–15     |
| L3    | 15–40    |
| L4    | 40–80    |

---

# Technologies Used

### Machine Learning

* CatBoost
* Scikit-Learn
* NumPy
* Pandas

### Visualization

* Matplotlib
* Seaborn

### Deployment

* Streamlit

### Model Calibration

* Platt Scaling

### Environment

* Python 3.11
* Conda

---

# Running the Project

## Create Environment

```bash
conda create -n astram python=3.11 -y
conda activate astram
```

## Install Dependencies

```bash
pip install -r requirements.txt
```

## Launch Streamlit

```bash
streamlit run streamlit_app.py
```

Open:

```text
http://localhost:8501
```

---

# Key Contributions

 Machine Learning-based Closure Prediction

 Probability Calibration for Reliable Risk Estimates

 Explainable Operational Decision Engine

 Officer Allocation Framework

 Barricading and Diversion Recommendation System

 Interactive Dashboard for Single and Batch Event Analysis
