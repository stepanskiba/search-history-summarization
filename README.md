# Суммаризация истории многошагового поиска

Эксперимент сравнивает работу LLM-агента с полной историей поиска и с резюме, которое создаётся через каждые 4, 6 или 8 шагов. В обоих режимах воспроизводятся одни и те же записанные траектории BrowseComp-Plus. Сравниваются расход токенов, время обращений к API, расчётная стоимость и точные совпадения ответов с эталоном.

## Стек

- Python 3.10
- BrowseComp-Plus, записанные прогоны GPT-5 с поиском BM25
- OpenAI-совместимый API и Matplotlib

## Установка

```bash
python -m pip install -r requirements.txt
```

Создайте файл `.env` в корне проекта. Укажите название модели у вашего провайдера и `OPENAI_BASE_URL`, если используете прокси.

```env
OPENAI_API_KEY=
OPENAI_MODEL=
OPENAI_BASE_URL=
```

## Запуск

Выполняйте команды из корня проекта.

```bash
python src/run_browsecomp_batch.py --limit 30
```

Скрипт загружает 30 траекторий и сохраняет результаты и графики в `data/browsecomp_batch_.../`.

В `data/report_results/` лежат результаты 30 задач для каждого интервала. В них сохранены измерения и отметки точных совпадений, а тексты вопросов, ответов и резюме удалены. Построить графики отчёта можно без API-ключа.

```bash
python src/analyze_results.py data/report_results/results_every4.jsonl data/report_results/results_every6.jsonl data/report_results/results_every8.jsonl --report --pricing-model gpt-6-luna
```

## Структура

```text
src/prepare_browsecomp.py    # загрузка записанных траекторий BrowseComp-Plus
src/prepare_data.py          # подготовка набора MuSiQue
src/run_experiment.py        # воспроизведение траекторий в обоих режимах
src/run_browsecomp_batch.py  # запуск сравнения для интервалов 4, 6 и 8
src/analyze_results.py       # подсчёт метрик и построение графиков
src/pricing.py               # расчёт стоимости по токенам
```
