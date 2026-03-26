# Image Dataset Cleanup and YOLO Conversion Pipeline

This project prepares a raw dataset with problematic quality for object detection training. 

The goal is to build a pipeline that ingests this data, validates it, and produces a clean dataset for training a YOLOv8 model to detect person and pet

- loading images and annotations from JSON and XML
- converting them into one common schema
- validating images and annotations
- detecting missing, corrupted, and inconsistent data
- normalizing images into one `.jpg` dataset
- converting annotations to YOLO format
- creating a data quality report
- preparing visual checks for exported labels

## Task summary

The raw dataset contains:
- mixed image formats: `.jpg`, `.jpeg`, `.png`
- annotations in two formats:
  - COCO-like JSON
  - XML
- quality issues:
  - missing or corrupted images
  - image format mismatches
  - suspicious dead pixels
  - annotation geometry problems
  - unknown classes

The target export format is YOLOv8-style object detection labels

## Data quality report

The notebook builds a unified report dataframe to track all fixes and warnings

Typical report solutions:
- `image_format_mismatch` -> fixed
- `missing_image`,  `corrupted_image` -> dropped
- `possible_dead_pixels` -> warning
- `negative_coordinates` -> fixed or dropped
- `unknown_class`, `bbox_outside_image` -> warning / review

## Design choices

- A common dataframe schema is used to combine JSON and XML annotations
- Image filenames are prefixed with source dataset names after normalization to avoid collisions
- Some ambiguous cases are intentionally left for manual review rather than over-correcting automatically
