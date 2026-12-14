# Data Directory

This directory follows a layered data layout separating raw source files, intermediate merged datasets, cleaned analytical tables, and model-ready train/test splits.

## Source Dataset

- **Dataset**: Yelp Open Dataset (`yelp_academic_dataset_business.json` and `yelp_academic_dataset_checkin.json`)
- **Kaggle Mirror**: https://www.kaggle.com/datasets/yelp-dataset/yelp-dataset
- **Scope**: 61,907 F&B establishments merged on `business_id`.

## Layer Layout

| Folder | Purpose | Git Tracking |
| :--- | :--- | :--- |
| `data/raw/` | Original Yelp JSON files downloaded from Kaggle | Ignored (`.gitkeep` tracked) |
| `data/interim/` | Intermediate merged table (`final_survival_dataset.csv`) | Ignored (`.gitkeep` tracked) |
| `data/processed/` | Cleaned analytical dataset (`dataset_preprocessed.csv`, 61,907 rows x 13 columns) | Tracked |
| `data/processed/splits/` | Scaled Train/Test/SMOTE CSV splits generated for model benchmarking | Ignored (regenerable) |

## Split Summary

| Split | Rows | Features | Class Distribution (`Event = 1` Closed) |
| :--- | :---: | :---: | :--- |
| Train (Raw / Scaled) | 49,525 | 30 | 30.69% (34,324 open / 15,201 closed) |
| Train (SMOTE) | 68,648 | 30 | 50.00% (34,324 open / 34,324 closed) |
| Test (Holdout) | 12,382 | 30 | 30.70% (8,581 open / 3,801 closed) |

To regenerate `data/processed/splits/` from `data/processed/dataset_preprocessed.csv`, run [`notebooks/01_data_pipeline/03_feature_scaling_and_smote.ipynb`](../notebooks/01_data_pipeline/03_feature_scaling_and_smote.ipynb).

## Schema: `dataset_preprocessed.csv`

| Column | Type | Description |
| :--- | :--- | :--- |
| `business_id` | string | Unique establishment identifier (anonymized/indexed, e.g., `BU0001`) |
| `name` | string | Establishment name |
| `city` | string | City where the establishment operates |
| `stars` | float | Average Yelp star rating |
| `review_count` | int | Total number of Yelp reviews |
| `PriceRange` | float | Yelp price tier (`1.0` to `4.0`) |
| `categories` | string | Comma-separated business category tags |
| `Total_Checkins` | int | Cumulative user check-in count |
| `Start_Date` | datetime | Earliest recorded check-in timestamp |
| `End_Date` | datetime | Latest recorded check-in timestamp |
| `Duration_Day` | int | Observed operating span in days (`End_Date - Start_Date`) |
| `is_open` | int | Original Yelp status flag (`1` = open, `0` = closed) |
| `Event` | int | Target variable (`1` = closed, `0` = active) |
