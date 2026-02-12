# AI Pricing Trade-off Simulator — Praxis 2.0 Prototype

## 🔗 Live Demo

https://pricing-tradeoff-simulator-kmyjvkyhhpkolzpnp2342u.streamlit.app/


## Overview

Retail pricing decisions involve trade-offs between demand, margin, discounting, and visibility. Managers often rely on static rules or intuition without tools to explore scenario impacts.

This prototype provides an AI-driven pricing exploration framework that simulates how price changes affect demand signals and strategic outcomes across products and categories.

It combines Machine Learning demand modeling with a GenAI narrative layer to translate predictions into business-ready insights.


## Problem Statement Chosen

Pricing Strategy & Demand Trade-off Exploration  
Theme: Retail Analytics | Revenue Strategy | Decision Science


## Solution Summary

We built an interactive pricing simulator that:

- Predicts demand response to price changes
- Models discount and engagement sensitivity
- Generates price–demand curves
- Compares category-level pricing patterns
- Produces GenAI business recommendations
- Enables scenario-based decision exploration


## Dataset Used

Provided retail product dataset including:

- product info
- actual vs discounted price
- discount %
- ratings and rating counts
- category hierarchy
- reviews

Since unit sales were unavailable, we designed a demand proxy using engagement and discount signals.



## Key Assumption — Demand Proxy

True sales volume was not available. We constructed a demand proxy:
demand_proxy = log(rating_count) × rating × (1 + discount_fraction)


This approximates engagement-weighted demand sensitivity.


## ML Component

Model: Random Forest Regressor

Inputs:
- discounted price
- actual price
- discount fraction
- rating
- rating count
- category (encoded)

Output:
- demand proxy prediction

Purpose:
Estimate demand response under pricing scenarios.


## GenAI Component

A GenAI reasoning layer converts model outputs into executive-style pricing insights and strategy recommendations.

It interprets:
- demand change %
- price sensitivity level
- category context

and produces business-ready narratives for non-technical users.


## System Architecture

Dataset → Cleaning → Feature Engineering → Demand Proxy → ML Model → Scenario Simulator → Sensitivity Curves → GenAI Insight Layer → Streamlit Dashboard


## Features

- Interactive price change simulator
- Demand prediction engine
- Price sensitivity curves
- Category strategy insights
- AI business recommendations
- Scenario comparison
- Visual decision support dashboard


## Interpretability & Decision Support

The system emphasizes interpretability:

- price vs demand curves
- demand change metrics
- category comparison tables
- narrative explanations
- strategy signals

Designed for decision-maker usability.


## Ethical & Bias Considerations

- Demand proxy based on engagement may bias toward popular products
- Rating counts may reflect visibility, not true demand
- Category imbalance may affect model behavior
- No demographic attributes used
- Outputs intended for decision support — not automated pricing


## Limitations

- No true sales volume data
- Demand proxy approximation
- Static snapshot dataset
- No time-series demand trends
- Margin modeled as proxy


## Business Feasibility

This prototype can evolve into:

- retail pricing decision cockpit
- promotion planning tool
- assortment pricing optimizer
- category strategy advisor

It reduces pricing guesswork and improves scenario evaluation speed.

## How to Run

```bash
pip install -r requirements.txt
streamlit run app.py


