<div align="center">

# Поиск по строительным сметам в Dify

**Локальный RAG-пайплайн на Dify 1.20, Ollama, Qdrant и Python 3 для точного поиска позиций в табличных сметах без облачных API-ключей**

[![CI](https://github.com/galtsevEgor/dify-estimate-rag-demo/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/galtsevEgor/dify-estimate-rag-demo/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-194C3F?style=flat-square)](LICENSE)
![Dify 1.20](https://img.shields.io/badge/Dify-1.20.0-194C3F?style=flat-square)
![Ollama](https://img.shields.io/badge/Ollama-Local%20Inference-181715?style=flat-square&logo=ollama&logoColor=white)
![Embeddings bge-m3](https://img.shields.io/badge/Embeddings-bge--m3-181715?style=flat-square)
![LLM qwen2.5:1.5b](https://img.shields.io/badge/LLM-qwen2.5%3A1.5b-181715?style=flat-square)
![Qdrant](https://img.shields.io/badge/Vector%20DB-Qdrant-181715?style=flat-square)
![Python 3](https://img.shields.io/badge/Python-3%20Stdlib-181715?style=flat-square&logo=python&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Local%20Stack-181715?style=flat-square&logo=docker&logoColor=white)

</div>

<p align="center">
  <img src="assets/01-dify-chat-found-sources.png" alt="Живой чат Dify с найденными позициями EST-205 и EST-101 и ссылками на CSV-источники" width="100%" />
</p>

> **Учебные данные:** демонстрационный проект на двух синтетических строительных сметах в CSV (`10` вымышленных позиций). Все модели и векторный поиск работают полностью локально через Ollama и Dify без облачных API-ключей. Клиентские документы или конфиденциальные данные здесь не используются.

---

## Как проверить поиск отдельно от ответа

1. `python evaluate.py` сверяет пять **сохранённых** ответов с текущими CSV. Проверяются шифр, описание, единица, количество, цена, ссылка на исходную смету среди полученных источников и корректный отказ. Скрипт работает без Dify и обнаруживает расхождения даже на одну копейку.
2. Для живого поиска загрузите сметы по инструкции ниже и выполните команды в PowerShell с заданными ключом Knowledge API и ID набора данных. [Разметка](queries.csv) включает 10 кодов, 30 формулировок с синонимами, переводом единиц и опечатками. Ещё 10 запросов за пределами смет заданы в [evaluate.py](evaluate.py).

```powershell
python demo.py test $datasetId --suite extended --threshold 0.45 --output eval-045.json
python demo.py test $datasetId --suite extended --threshold 0.60 --output eval-060.json
```

Сравнивайте `metrics.hit_at_1`, `hit_at_k` и `mrr_at_k` по 40 запросам с ответом. Для остальных 10 смотрите `negative_abstention` — долю запросов с пустой выдачей. Поле `by_group` разбивает результат по типам запросов. При промахе команда возвращает 1 и сохраняет отчёт. Порог меняет векторный поиск, для точных кодов по умолчанию используется полнотекстовый поиск.

50 размеченных вопросов — набор для следующего прогона. Приведённые ниже 5/5 относятся только к исходным пяти вопросам. Ранжирование кандидатов и отказ генератора от ответа измеряются отдельно.

## Галерея интерфейса и пайплайна

<table>
  <tr>
    <td width="50%" valign="top">
      <a href="assets/02-dify-chat-negative-fallback.png">
        <img src="assets/02-dify-chat-negative-fallback.png" alt="Поиск EST-203 с источником и честный отказ при отсутствии позиции" width="100%" />
      </a>
      <p align="center"><sub><b>Контроль границ</b> - точная позиция <code>EST-203</code> со ссылкой на <code>estimate_floors.csv</code> и честный отказ "В сметах не найдено" на запрос вне базы.</sub></p>
    </td>
    <td width="50%" valign="top">
      <a href="assets/03-dify-studio-chatflow.png">
        <img src="assets/03-dify-studio-chatflow.png" alt="5-узловой Chatflow в интерфейсе Dify Studio" width="100%" />
      </a>
      <p align="center"><sub><b>Граф Dify Studio (5 узлов)</b> - приём вопроса, гибридный поиск в Qdrant, выбор шифра, проверка в Python и вывод ответа.</sub></p>
    </td>
  </tr>
  <tr>
    <td colspan="2" valign="top">
      <a href="assets/04-dify-rag-eval-architecture.png">
        <img src="assets/04-dify-rag-eval-architecture.png" alt="Схема RAG-пайплайна и результаты живой автопроверки 5 из 5" width="100%" />
      </a>
      <p align="center"><sub><b>Архитектура и живая проверка <code>demo.py test</code> (5 / 5)</b> - оценка точного шифра, разговорных формулировок с переводом единиц и отказа вне базы.</sub></p>
    </td>
  </tr>
</table>

---

## Как устроен пайплайн

`CSV -> база знаний Dify (1 строка = 1 фрагмент) -> гибридный поиск (Qdrant + bge-m3) -> выбор шифра (qwen2.5:1.5b) -> проверка в Python 3 -> ответ с источником`

1. **Идемпотентная индексация CSV (`1` строка = `1` фрагмент):**
   `demo.py seed` читает файлы `estimate_walls.csv` и `estimate_floors.csv` и превращает каждую позицию в отдельную запись вида `code | work | unit | qty | price | source` с разделителем `\n\n`. Это исключает разрыв единицы измерения, количества и цены между чанками. Скрипт вычисляет SHA-256 отпечаток корпуса и переиспользует уже загруженный набор при повторных запусках.
2. **Гибридный поиск (`0.85` вектор / `0.15` ключевые слова):**
   В базе знаний Dify и хранилище Qdrant работают локальные эмбеддинги `bge-m3`. Сценарий `estimate-chatflow.yml` использует гибридный поиск (`top_k: 3`, порог `0.45`), а изолированный тест `demo.py test` проверяет точный шифр через `full_text_search` и разговорные запросы через `semantic_search` (порог `0.60`).
3. **Ограниченный выбор кандидата моделью (`qwen2.5:1.5b`):**
   Локальная LLM (`temperature: 0`, `num_predict: 30`) сопоставляет разговорный запрос с найденными фрагментами, учитывая перевод сантиметров в миллиметры (`6 см = 60 мм`, `2 см = 20 мм`), и возвращает только шифр позиции (например, `EST-101` или `EST-205`) либо `NONE`.
4. **Детерминированная проверка в Python 3 без галлюцинаций цифр:**
   Код-узел `Проверка шифра и копирование строки` проверяет извлечённый шифр по регулярному выражению `\bEST-\d+\b`, сверяет его с реально найденными фрагментами и копирует наименование работ, единицу измерения, количество, цену и имя CSV напрямую из строки данных. Если совпадений нет, чат возвращает `"В сметах не найдено"`.

---

## Структура проекта

| Файл / папка | Назначение |
| --- | --- |
| `data/` | Две синтетические строительные сметы (`estimate_walls.csv`, `estimate_floors.csv`), `10` позиций |
| `demo.py` | Скрипт загрузки CSV в Knowledge API Dify (`seed`) и автопроверки поиска (`test`) без внешних зависимостей |
| `test_demo.py` | Автономные модульные тесты `unittest` для валидации CSV, оценщика `demo.py test`, результатов и Python-узла Chatflow |
| `estimate-chatflow.yml` | Экспортируемый 5-узловой Chatflow для импорта в Dify Studio |
| `start-dify.ps1` | Скрипт локального запуска Dify `1.20.0` (порт `127.0.0.1:18080`) и контейнера Ollama на Windows |
| `retrieval-results.json` | Отчёт изолированной проверки поиска (`demo.py test`: `5/5 passed`) |
| `chatflow-results.json` | Сохранённые ответы Chatflow на 5 контрольных вопросах |
| `assets/` | Скриншоты живого интерфейса Dify и схема архитектуры с оценкой |

---

## Запуск на Windows

Понадобятся запущенный Docker Desktop (Linux-контейнеры), Git и Python 3. При первом запуске скачиваются образы Dify `1.20.0` и модели Ollama (`bge-m3`, `qwen2.5:1.5b`).

1. В PowerShell из папки проекта запустите стенд (Dify откроется только на `127.0.0.1:18080`):
   ```powershell
   ./start-dify.ps1
   ```
   Откройте `http://127.0.0.1:18080` и создайте локальную учётную запись администратора.

2. В настройках Dify установите плагин Ollama `1.0.4` из Marketplace и добавьте две локальные модели с Base URL `http://dify-estimate-demo-ollama:11434` и размером контекста `4096`:
   - `bge-m3` с типом **Text Embedding**;
   - `qwen2.5:1.5b` с типом **LLM** и режимом **Chat**.

3. В разделе **Knowledge -> API Access** создайте ключ API для текущего рабочего пространства, загрузите сметы и прогоните автопроверку (ключ хранится только в переменной окружения вашей сессии):
   ```powershell
   $env:DIFY_KNOWLEDGE_API_KEY = '<ваш ключ Knowledge API>'
   $env:PYTHONIOENCODING = 'utf-8'
   $datasetId = py -3 .\demo.py seed
   py -3 .\demo.py test $datasetId --output .\retrieval-results.json
   ```

4. В **Studio** импортируйте `estimate-chatflow.yml`, выберите созданную базу знаний в узле "Поиск строк сметы", опубликуйте и проверьте запросы через **Preview**.

Данные Dify сохраняются в каталоге `%LOCALAPPDATA%\Temp\dify-estimate-demo-1.20.0`. Для остановки стенда без удаления данных:

```powershell
docker stop dify-estimate-demo-ollama
docker compose -p dify-estimate-demo --project-directory "$env:LOCALAPPDATA\Temp\dify-estimate-demo-1.20.0\docker" stop
```

Для автономной проверки логики загрузки смет, оценщика `demo.py test` и Python-узла из `estimate-chatflow.yml` без поднятия Docker:

```sh
python -m unittest -v test_demo.py
```

---

## Результаты живой проверки (5 из 5)

Итоги проверки `demo.py test` (порог `0.60`, `top_k = 3`) и живого прогона в Chatflow (гибридный поиск `0.85` / `0.15`, порог `0.45`):

| Сценарий | Запрос | Метод поиска (`demo.py`) | Найденный кандидат и скор | Источник |
| --- | --- | --- | --- | --- |
| Точный шифр | `Найди EST-101` | `full_text_search` | `EST-101` (ранг `#1`) | `estimate_walls.csv` |
| Разговорный (`2 см = 20 мм`) | `Нужно поштукатурить кирпичную стену внутри цементным раствором, слой два сантиметра` | `semantic_search` | `EST-101` (`0.743` выше `EST-102` `0.638`) | `estimate_walls.csv` |
| Сосед по толщине (`6 см = 60 мм`) | `Стяжка из цемента и песка толщиной 6 см` | `semantic_search` | `EST-205` (`0.680` выше 40 мм `EST-201` `0.645`) | `estimate_floors.csv` |
| Сосед по покрытию | `Положить керамогранит на пол на клей` | `semantic_search` | `EST-203` (`0.684`) | `estimate_floors.csv` |
| Отказ вне базы | `Монтаж медных труб отопления диаметром 22 мм` | `semantic_search` | `rankings: []` -> `"В сметах не найдено"` | - |

> Пороги релевантности (`0.60` для изолированного поиска и `0.45` для гибридного поиска в Chatflow) подобраны на этом учебном наборе из 10 позиций. Для внедрения на реальных прайсах и сметах необходима отдельная калибровка по размеченному набору вопросов заказчика.
