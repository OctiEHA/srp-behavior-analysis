# Behavior of dogs during separation

What do dogs with separation-related problems (SRP) do when the caregiver leaves?

This script compares their behavior with that of control dogs. It is adapted from the analysis
behind Kotianová et al. (2026), *Applied Animal Behaviour Science* 305, 107177
([doi:10.1016/j.applanim.2026.107177](https://doi.org/10.1016/j.applanim.2026.107177)).

**The study data are not public, so it runs on 40 synthetic dogs. The numbers are not results of
the study.**

## How to run it

Download this repository (**Code > Download ZIP**), unzip it, open a terminal in the folder and run:

```
pip install -r requirements.txt
python srp_behavior_analysis.py
```

It takes a few seconds and needs no other files. The tables are printed, and the tables and
figures are saved in a folder named `outputs`.

## What it does

1. Simulates the dogs, with some typical spreadsheet problems added on purpose.
2. Cleans the data and flags the dogs whose times do not add up.
3. Compares 12 behaviors between the groups, with FDR correction, with and without the flagged dogs.
4. Computes the Spearman correlations in each group.

![Synthetic data: 12 behaviors in control and SRP dogs](example_figure.png)

## Authorship & AI Disclosure

**Author:** Octavio Emmanuel Hernández Alvarez — statistical design, analytical decisions, architecture, and implementation of `src/welfare_stats/behaviour.py` and its pipeline integration.

**Development aid:** Claude (Anthropic) was used for consultation, initial boilerplate generation, drafting specifications and unit tests, and iterative coding guidance under the author's direction.


## License

Code released under the [MIT License](LICENSE).
