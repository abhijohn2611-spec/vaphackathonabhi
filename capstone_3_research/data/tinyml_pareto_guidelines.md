# TinyML & Edge AI Pareto Benchmark Guidelines
- MCU deployment SRAM ceiling for Cortex-M class nodes: sram_kb <= 256 KB.
- Thermal and battery-powered edge node power envelope: power_mw <= 150.0 mW.
- Pareto-optimal model selection simultaneously minimizes latency_ms and maximizes f1_score with no strictly dominating competitor.
- Qualified production studies must satisfy latency_ms <= 50.0, f1_score >= 0.85, and export clean BibTeX citations under out/.
