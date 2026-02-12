def generate_insight(base_demand, new_demand, price_change_pct, category):

    change_pct = (new_demand - base_demand) / base_demand * 100

    if change_pct < -15:
        sensitivity = "highly price sensitive"
        advice = "avoid price increases; use discount-led visibility"
    elif change_pct < -5:
        sensitivity = "moderately price sensitive"
        advice = "small increases possible but monitor demand"
    elif change_pct < 5:
        sensitivity = "price stable"
        advice = "pricing changes have limited short-term impact"
    else:
        sensitivity = "price resilient"
        advice = "premium pricing may be sustainable"

    text = f"""
    📊 GenAI Pricing Insight

    In category '{category}', this product appears {sensitivity}.
    A price change of {price_change_pct}% results in an estimated demand change of {change_pct:.1f}%.
    
    Recommendation: {advice}.
    """

    return text.strip()
