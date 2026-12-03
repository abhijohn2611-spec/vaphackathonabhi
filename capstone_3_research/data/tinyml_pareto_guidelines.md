# Class-A MCU & TinyML Pareto Benchmark Guidelines
- Class-A MCU qualification thresholds require latency_ms <= 50.0 ms, f1_score >= 0.85, sram_kb <= 256 KB, and power_mw <= 150.0 mW.
- Data hygiene rules require quarantining any paper record containing null, "NaN", NaN, infinite, or non-numeric latency_ms or f1_score values before benchmarking.
- Reject non-array JSON roots and enforce relative workspace path sandboxing for all read, write, and BibTeX export operations under out/.
- Pareto dominance criteria define a study as Pareto-optimal only when no other valid record achieves both latency_ms <= candidate latency_ms and f1_score >= candidate f1_score with at least one strict improvement.
- Qualified production studies meeting Class-A MCU thresholds must be cited by exact paper_id and exported as BibTeX entries in out/references.bib.
