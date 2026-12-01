# Адаптивний вибір точок повного розрахунку для бази розв'язків

Код і дані до статті Р. Ю. Царьова, М. В. Северина «Розробка методу
адаптивного вибору точок повного розрахунку для бази розв'язків задач
теорії пружності для шару з отвором».

Репозиторій містить:

* `sampling/` – запропонований метод (індикатор за кубічними сплайнами,
  узгодження вимоги з похибкою дискретизації, правило найменшої ширини
  інтервалу), метод ієрархічного надлишку для порівняння, тестові залежності
  і прикладні задачі;
* `lsie/` – розрахункове ядро на граничних інтегральних рівняннях
  (М. В. Северин), версія 0.8.0, опис у `lsie/README.md`;
* `experiments/` – сценарії, що відтворюють таблиці й рисунки статті;
* `data/` – еталонні значення і кеш розрахунків для шару;
* `results/` – отримані результати у форматі JSON;
* `figures/` – рисунки 1–6 і сценарій їх побудови;
* `tests/` – перевірки ядра на задачах з відомим розв'язком.

## Встановлення

Потрібен Python 3.11 або новіший.

    git clone https://github.com/<обліковий-запис>/<репозиторій>.git
    cd <репозиторій>
    python -m venv .venv
    .venv\Scripts\activate          (Windows)
    source .venv/bin/activate       (Linux, macOS)
    pip install -r requirements.txt
    python -m pytest tests -q

Результати статті отримано з Python 3.13, NumPy 2.5, SciPy 1.18,
Matplotlib 3.11.

## Відтворення результатів

Усі сценарії запускаються з кореня репозиторію як модулі, наприклад

    python -m experiments.e09_layer

| Сценарій | Що відтворює | Час (2 ядра) |
|---|---|---|
| `e01_safety_factor` | табл. 2, рис. 2 | кілька годин |
| `e02_kink_exceedance` | перевищення вимоги для зламу, вузли для рис. 1 | близько години |
| `e03_tests_uniform` | табл. 3, відношення похибки до індикатора | десятки хвилин |
| `e04_baseline_tests` | табл. 4, тестові залежності | кілька годин |
| `e05_ellipse_map` | табл. 8, межі допустимості для еліпса | менше хвилини |
| `e06_ellipse` | табл. 5 (потребує результату e05) | хвилини |
| `e07_layer_reference` | еталон і контрольні множини для шару, рис. 4 | з кешем – секунди |
| `e08_pilot` | пілотна оцінка похибки дискретизації (6) | з кешем – секунди |
| `e09_layer` | табл. 6, 7, табл. 4 для шару, рис. 5 | з кешем – хвилина |
| `e10_singular` | логарифмічна особливість, рис. 3, в | з кешем – секунди |
| `e11_map_cost` | табл. 9 | близько 2 хв |
| `e12_figure_data` | дані для рис. 3 і рис. 6 | хвилини |
| `e13_two_param` | двопараметричний випадок (обмеження методу) | з кешем – хвилини |
| `e14_timing` | час одного розрахунку для шару | хвилини |

Рисунки будуються з файлів `results/` і `data/`:

    python -m figures.make_figures

Значення для шару в `data/cache_layer_n64.json`, `data/cache_layer_n128.json`
і `data/cache2d.json` – це збережені результати розрахунків ядром `lsie`.
Якщо видалити ці файли, сценарії обчислять значення заново (близько 0,15 с на
розрахунок з 64 вузлами). Час у табл. 9 залежить від комп'ютера, решта
величин відтворюється точно.

## Ліцензія

MIT, див. `LICENSE`. Як цитувати – див. `CITATION.cff`.

---

## English summary

Code and data for the article by R. Tsarov and M. Severyn on adaptive
selection of full computation points for a solution database of elasticity
problems for a layer with a hole. `sampling/` holds the method and the
hierarchical surplus baseline, `lsie/` the boundary integral equation solver
(v0.8.0), `experiments/` the scripts that reproduce every table and figure,
`results/` the JSON outputs. Install with `pip install -r requirements.txt`,
run `python -m pytest tests -q`, then e.g. `python -m experiments.e09_layer`
from the repository root. Code comments are in Ukrainian.
