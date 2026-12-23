# Built-in table fixtures

The first 200 rows of two datasets the platform ships, each with the metadata the
platform serves for it (`dataset.json`).

- `banking77/rows.csv`: Banking77 by PolyAI (Casanueva et al., 2020, "Efficient
  Intent Detection with Dual Sentence Encoders"), licensed
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Source:
  <https://github.com/PolyAI-LDN/task-specific-datasets>. Changes: the train and
  test files joined, the columns `text` and `category` renamed to `input` and
  `label`, and only the first 200 rows kept.
- `palmer_penguins/rows.csv`: Palmer Penguins by Gorman, Williams and Fraser
  (the `palmerpenguins` package, Allison Horst), released under
  [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). Source:
  <https://github.com/allisonhorst/palmerpenguins>. Changes: only complete
  measurements kept, `species` renamed to `label` and moved last, and only the
  first 200 rows kept.
