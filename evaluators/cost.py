class CostEvaluator:
    def evaluate(self, completion_result):
        out_toks = max(completion_result.output_tokens, 1)
        cost_per_1k = (completion_result.cost_usd / out_toks) * 1000
        return {
            "cost_usd": round(completion_result.cost_usd, 6),
            "cost_per_1k_output": round(cost_per_1k, 6),
        }