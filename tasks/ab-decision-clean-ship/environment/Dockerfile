FROM python:3.13-slim

WORKDIR /app

# Standard analysis tools available to the agent (NOT the oce_bench grader).
RUN pip install --no-cache-dir numpy pandas scipy pydantic

# Public experiment data (arm, converted). Ground truth is not present here.
COPY data/experiment.csv /app/experiment.csv
