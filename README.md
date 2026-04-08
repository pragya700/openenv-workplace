---
title: OpenEnv Workplace
emoji: 🤖
colorFrom: blue
colorTo: green
sdk: docker
pinned: false
---
# Agentic Workplace Simulator

A production-ready OpenEnv environment for AI agents to perform real-world workplace tasks.

## Overview

This environment simulates three common workplace tasks that AI agents might perform:

1. **Email Triage**: Classify emails into spam, important, or normal categories
2. **Data Cleaning**: Clean dirty CSV data by removing nulls and duplicates
3. **Code Review**: Identify bugs in Python code and provide corrections

## Tasks

### Email Triage
- **Observation**: Dict with emails list and current classifications
- **Action**: JSON with action_type="classify", parameters={"email_id": int, "category": "spam|important|normal"}
- **Reward**: Dense rewards for progress, final accuracy score

### Data Cleaning
- **Observation**: Dict with dirty data and current cleaned
- **Action**: JSON with action_type="clean_data", parameters={"cleaned_data": list}
- **Reward**: Progress reward, final exact match score

### Code Review
- **Observation**: Dict with buggy code, issues, corrected
- **Action**: JSON with action_type="add_issue" or "correct_code", parameters accordingly
- **Reward**: Progress reward, final combined score

## Action/Observation Format

Actions are JSON objects:
```json
{"action_type": "classify", "parameters": {"email_id": 1, "category": "spam"}}
```

Observations are Pydantic models with task_type, data dict, current_step, max_steps.

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Set environment variables:
   ```bash
   export API_BASE_URL=https://api.openai.com/v1
   export MODEL_NAME=gpt-4
   export HF_TOKEN=your_openai_api_key
   ```

## Docker

Build and run:
```bash
docker build -t workplace-sim .
docker run --env API_BASE_URL=https://api.openai.com/v1 --env MODEL_NAME=gpt-4 --env HF_TOKEN=your_key workplace-sim
```

## Usage

Run inference on all tasks:
```python
python inference.py
```

Run a simple test:
```python
python main.py
```

## Baseline Results

- Email Triage: 0.8 (with GPT-4)
- Data Cleaning: 0.9
- Code Review: 0.7
- Average: 0.8

## OpenEnv Compliance

This project follows the OpenEnv specification with:
- `step(action)` → `(observation, reward, done, info)`
- `reset()` → `observation`
- `state()` → current state
- Pydantic models for all data structures