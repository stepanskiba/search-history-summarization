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
# OPENAI_BASE_URL=https://...
```

## Запуск

```bash
python run_browsecomp_batch.py --limit 30
```

Скрипт загружает 30 траекторий и сохраняет результаты и графики в `data/browsecomp_batch_.../`.

Для построения графиков отчёта укажите три файла из одной серии. Флаг `--pricing-model gpt-6-luna` пересчитывает стоимость по сохранённым токенам. Замените `ПАПКА` на путь к папке с результатами.

```bash
python analyze_results.py ПАПКА/results_every4.jsonl ПАПКА/results_every6.jsonl ПАПКА/results_every8.jsonl --report --pricing-model gpt-6-luna
```

## Структура

```text
prepare_browsecomp.py    # загрузка записанных траекторий BrowseComp-Plus
run_experiment.py        # воспроизведение траекторий в обоих режимах
run_browsecomp_batch.py  # запуск сравнения для интервалов 4, 6 и 8
analyze_results.py       # подсчёт метрик и построение графиков
pricing.py              # расчёт стоимости по токенам
```
