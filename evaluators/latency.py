class LatencyEvaluator:
    def evaluate(self, completion_result):
        return {
            "latency_ms": round(completion_result.latency_ms, 2),
            "latency_ms_per_tok": round(completion_result.latency_ms_per_tok, 4),
        }