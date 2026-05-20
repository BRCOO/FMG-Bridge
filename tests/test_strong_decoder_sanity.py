from scripts.run_strong_decoder_sanity import _summarize


def test_summarize_reports_strong_decoder_headroom():
    rows = [
        {
            "best_strong_decoder_auprc": 0.62,
            "strong_minus_logistic_auprc": 0.10,
        },
        {
            "best_strong_decoder_auprc": 0.58,
            "strong_minus_logistic_auprc": 0.04,
        },
    ]
    summary = _summarize(rows, {"gbdt_stats": 0.79, "lr_stats": 0.69})
    assert summary["n_methods"] == 2
    assert round(summary["max_strong_decoder_auprc"], 3) == 0.620
    assert round(summary["mean_strong_minus_logistic_auprc"], 3) == 0.070
    assert round(summary["max_strong_minus_best_supervised"], 3) == -0.170
