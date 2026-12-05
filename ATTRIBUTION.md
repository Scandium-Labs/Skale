# Attribution

The workbench is an independent project, but it adapts ideas and — where
explicitly noted in module docstrings — portions of implementation patterns from
earlier projects by the same author.

| Source | What was adapted | Licence |
| --- | --- | --- |
| [AI Maths Labs / FROM ZERO](https://github.com/shamiquekhan/AI-Maths-Labs) | Optimiser update equations, strict tensor/autograd design, experiment metadata and seed-handling patterns, plotting conventions | MIT |
| [SK-AutoD](https://github.com/shamiquekhan/SK-AutoD-ML-Library-for-Training-Curve-Auto-Diagnostician) | Rule-based training-curve detector thresholds and diagnostic phrasing | MIT |
| [arams](https://github.com/shamiquekhan) | Provider-agnostic LLM adapter shape (OpenAI-compatible / Ollama fallback) | Internal |

All adapted code has been restructured to fit the workbench architecture. Any
mathematical definitions follow the cited papers and textbooks listed in
`docs/mathematical_foundations.md`.

Third-party libraries (NumPy, SciPy, Matplotlib, Plotly, scikit-learn, PyTorch)
are used only as references or optional integrations; the core algorithms are
implemented in this repository.
