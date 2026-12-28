# Deep Hedging — План курсового проекта

## 1. Постановка задачи

Сравнить классическое дельта-хеджирование по Блэку-Шоулзу с нейросетевым подходом к хеджированию европейского колл-опциона при наличии пропорциональных транзакционных издержек.

Нейросеть обучается минимизировать **CVaR** (Conditional Value at Risk) терминального P&L хеджа на симулированных GBM-траекториях — это end-to-end оптимизация дифференцируемого P&L (warm start по BS-дельте + CVaR-дообучение), не требующая RL.

## 2. Гипотезы для защиты

1. **H1 (подтверждаемая):** При нулевых транзакционных издержках нейросетевой хеджер работоспособен: дельта на реальных траекториях близка к BS-дельте (MAD < 0.05), а CVaR терминального P&L не хуже классического более чем на 0.05. Это обязательный sanity check — если сеть не решает простую задачу, ей нельзя доверять в сложной.
2. **H2 (подтверждаемая):** При ненулевых транзакционных издержках нейросетевой хеджер достигает более низкого хвостового риска (CVaR), чем классический BS-дельта хеджер при тех же издержках. Нейросеть учится торговать реже/меньше, жертвуя точностью хеджа ради снижения издержек — а формула BS дельты не адаптируется.

## 3. Структура папок и файлов

```
deep-hedging-course/
├── README.md                          # Полное описание проекта (закрывает все пункты из требований)
├── requirements.txt                   # Зависимости: numpy, scipy, torch, matplotlib, pandas, jupyter
├── .gitignore
│
├── src/                               # Библиотека — вся логика расчётов
│   ├── __init__.py
│   ├── market.py                      # GBM-симулятор траекторий
│   ├── black_scholes.py               # BS цена, дельта, греки
│   ├── hedger.py                      # PnL-учёт + классический дельта-хеджер
│   ├── risk_measures.py               # CVaR, entropic risk (чистые функции)
│   ├── neural_hedger.py               # Архитектура нейросети HedgeNet (PyTorch)
│   ├── train.py                       # Цикл обучения (CVaR loss, дифф. P&L)
│   └── config.py                      # Конфигурация (frozen dataclass'ы)
│
├── notebooks/                         # Все эксперименты, обучение и графики
│   ├── 01_validate_gbm.ipynb          # Проверка моментов GBM (гистограмма + траектории)
│   ├── 02_classical_delta.ipynb       # Классический BS-хедж: P&L при 0 и 5 bps
│   ├── 03_neural_sanity.ipynb         # GATE-test: нейросеть при нулевых издержках
│   ├── 04_neural_with_costs.ipynb     # Нейросеть при 5 bps
│   ├── 05_cost_frontier.ipynb         # Sweep 0-50 bps → главный график (CVaR vs E[cost])
│   ├── 06_summary.ipynb               # Сводный ноутбук с выводами для защиты
│   └── results/                      # Сохранённые метрики (JSON/CSV)
│
├── tests/                            # Unit-тесты (unittest)
│   ├── test_market.py
│   ├── test_black_scholes.py
│   ├── test_hedger.py
│   ├── test_risk_measures.py
│   └── test_neural_hedger.py
│
├── plots/                             # Сгенерированные PNG (в .gitignore)
│   └── .gitkeep
│
└── writeup/                           # Математические заметки (авторский контент)
    ├── math_reference.md              # BS PDE, Greeks, CVaR — вывод формул
    └── paper_notes.md                 # Заметки по Buehler et al. (2019)
```

## 4. Содержание модулей src/

### `src/config.py` — единый источник конфигурации
- `MarketConfig`: `s0=100.0`, `mu=0.05`, `r=0.02`, `sigma=0.20`, `T=0.5`, `n_steps=50`, `k=100.0`
- `TrainingConfig`: `n_paths=10000`, `n_epochs=40` (CVaR-дообучение), `lr=1e-4`, `hidden_dim=64`, `n_layers=4`, `seed=42`, `cost_rate=0.0`, `alpha=0.95`
- Warm start: `pretrain_epochs=10`, `pretrain_paths=20000`, `pretrain_batch_size=8192`, `pretrain_lr=1e-3`
- Frozen dataclass'ы — гарантия неизменности

### `src/market.py` — симуляция данных
- Класс `GBM` с методом `sample_paths(n_paths, n_steps, T, seed) → ndarray (n_paths, n_steps+1)`
- Точное решение: `S_{t+dt} = S_t * exp((mu - sigma²/2)*dt + sigma*sqrt(dt)*Z)`
- `time_grid(n_steps, T)` — равномерная сетка

### `src/black_scholes.py` — аналитические формулы
- `call_price()`, `call_delta()`, `call_gamma()`, `call_vega()`, `call_theta()`
- Все функции векторизованы через `np.ndarray`; защита от tau=0

### `src/hedger.py` — P&L учёт
- `hedge_pnl(paths, delta_fn, ...)` — общий движок P&L
- `classical_delta_pnl(...)` — обёртка с `bs.call_delta`
- Учёт издержек: `cost = |Δdelta| * S_t * cost_rate`
- Cash-account с непрерывной капитализацией
- `return_costs=True` возвращает фактические издержки, приведённые к $T$

### `src/risk_measures.py` — метрики риска
- `cvar(pnl, alpha=0.95)` — среднее худших (1-alpha)% исходов
- `entropic_risk(pnl, lambda_=1.0)` — для дополнительного сравнения

### `src/neural_hedger.py` — нейросеть
- `HedgeNet(n_layers=4, hidden_dim=64)` — полносвязная сеть
- Input (3 признака): `[S_t/S_0, tau_t, delta_prev]`
- Output: sigmoid → дельта ∈ (0,1)

### `src/train.py` — обучение
- `train(config, market_config, model, optimizer) → (model, loss_history)`
- Два этапа: warm-start (MSE к BS-дельте) → CVaR-дообучение
- Дифференцируемый P&L на torch-тензорах (совпадает с NumPy-движком)
- Функция потерь: `torch_cvar(pnl, alpha)` через `torch.sort`
- Каждая эпоха — свежие GBM-траектории
- `collect_deltas(...)` — on-policy сравнение дельт на реальных путях
- `return_costs=True` в `compute_pnl` — фактические издержки по пути

## 5. Содержание ноутбуков

| Ноутбук | Что делает | Главный график |
|---|---|---|
| `01_validate_gbm.ipynb` | Симулирует 50k GBM-траекторий, проверяет моменты | Гистограмма log-return + 30 sample paths |
| `02_classical_delta.ipynb` | BS-дельта хедж при 0 и 5 bps | 2 гистограммы P&L |
| `03_neural_sanity.ipynb` | Обучает нейросеть при 0 cost, сравнивает с BS | Scatter: дельта нейросети vs BS |
| `04_neural_with_costs.ipynb` | Обучает при 5-10 bps, сравнивает P&L | Overlay-гистограммы P&L |
| `05_cost_frontier.ipynb` | Sweep 0-50 bps — главный результат | CVaR vs E[cost] |
| `06_summary.ipynb` | Сводные графики и выводы для защиты | P&L + cost frontier + таблица |

## 6. Визуализация

| Файл | Описание |
|---|---|
| `plots/01_gbm_moments.png` | 2 панели: гистограмма log-return + sample paths |
| `plots/02_classical_pnl.png` | P&L классического хеджа при 0 и 5 bps |
| `plots/03_learned_vs_bs_delta.png` | Дельта нейросети vs BS дельта (scatter) |
| `plots/04_pnl_comparison.png` | P&L нейросети vs классики при cost > 0 |
| `plots/05_cost_frontier.png` | CVaR vs E[cost], обе стратегии (главный график) |

## 7. Пошаговый процесс реализации

**Шаг 1:** Структура папок + `requirements.txt` + `.gitignore`
**Шаг 2:** `src/config.py`
**Шаг 3:** `src/market.py`
**Шаг 4:** `src/black_scholes.py`
**Шаг 5:** `src/risk_measures.py`
**Шаг 6:** `src/hedger.py`
**Шаг 7:** `notebooks/01_validate_gbm.ipynb`
**Шаг 8:** `notebooks/02_classical_delta.ipynb`
**Шаг 9:** `src/neural_hedger.py`
**Шаг 10:** `src/train.py`
**Шаг 11:** `notebooks/03_neural_sanity.ipynb` (GATE-тест)
**Шаг 12:** `notebooks/04_neural_with_costs.ipynb`
**Шаг 13:** `notebooks/05_cost_frontier.ipynb`
**Шаг 14:** `notebooks/06_summary.ipynb`
**Шаг 15:** `README.md`
**Шаг 16:** `writeup/math_reference.md` + `writeup/paper_notes.md`