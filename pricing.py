MODEL_PRICING = {
    "gpt-4o-mini": {
        "reference": "OpenAI gpt-4o-mini standard",
        "input_usd_per_million": 0.15,
        "cached_input_usd_per_million": 0.075,
        "output_usd_per_million": 0.60,
    },
    "gpt-6-luna": {
        "reference": "gpt-6-luna",
        "input_usd_per_million": 0.10,
        "cached_input_usd_per_million": 0.01,
        "output_usd_per_million": 0.50,
    },
}


def pricing_for_model(model):
    # Keep the existing reference rates for models without an explicit tariff.
    return MODEL_PRICING.get(model, MODEL_PRICING["gpt-4o-mini"])


def estimate_cost(input_tokens, cached_tokens, output_tokens, pricing):
    cost = (
        (input_tokens - cached_tokens) * pricing["input_usd_per_million"]
        + cached_tokens * pricing["cached_input_usd_per_million"]
        + output_tokens * pricing["output_usd_per_million"]
    ) / 1_000_000
    return round(cost, 12)


def reprice_calls(calls, pricing):
    cumulative_cost = 0
    costs_by_step = {}
    for call in calls:
        cost = estimate_cost(
            call["input_tokens"], call["cached_input_tokens"], call["output_tokens"], pricing
        )
        call["estimated_cost_usd"] = cost
        cumulative_cost = round(cumulative_cost + cost, 12)
        # A step can include a summary call followed by a query or the final answer.
        costs_by_step[call["after_search_steps"]] = cumulative_cost
    return costs_by_step
