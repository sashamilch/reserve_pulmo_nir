# Pulmo Consilium

Pulmo Consilium - локальное учебное рабочее место для просмотра детских рентгенограмм. PyTorch оценивает класс снимка, врач фиксирует собственное мнение, SQLite сохраняет протокол. Интерфейс работает на русском языке. Веб-приложение использует два контейнера и CPU.

## Демонстрация на Windows

В комплекте с весами откройте `Запустить сервис.cmd` рядом с `compose.yaml`. Требуются WSL2 с Ubuntu-24.04, работающий Docker Engine и Compose v2 или новее. При первом запуске образы собираются через интернет. Если в комплекте лежит `images.tar`, сценарий загружает готовые образы и работает без подключения к реестру. Скрипт проверяет контрольные суммы обеих моделей, ожидает готовности контейнеров и открывает браузер. Команды для обычного клона приведены ниже.

1. Откройте http://localhost:8501 и загрузите сразу несколько JPEG или PNG. Выберите файл в списке. Подтвердите возраст и проекцию по известным сведениям об исследовании и нажмите «Проверить снимок».
2. Для принятого изображения появятся класс и оценка PNEUMONIA. Оценка сигмоиды не проходила клиническую калибровку. При отказе фильтра выводится причина. В учебной справке звёздочка принадлежит авторам иллюстрации и относится только к опубликованному примеру.
3. Нажмите «Заполнить демонстрационную анкету». Имя, возраст и номер создаются программой. Выберите согласие или несогласие врача. Несогласие требует комментария. Можно перейти к другому снимку и вернуться к первому. Черновики живут в текущей браузерной сессии.
4. Нажмите «Сохранить протокол и снимок». В папке `archive/<идентификатор>/` появятся исходный файл, `report.html` для просмотра или печати и `report.json`. Архив `archive/reviews.sqlite3` хранит протокол и байты снимка в одной транзакции. Кнопка скачивания формирует ZIP с теми же тремя файлами. Повтор идентичного сохранения возвращает ту же запись, изменение заключения создаёт отдельную запись.

Папка архива подключается к контейнеру интерфейса. Её можно перенести переменной `ARCHIVE_DIR` перед запуском. Для просмотра в клиенте SQLite откройте `reviews.sqlite3` и выполните `SELECT substr(id,1,12), created, json_extract(payload,'$.decision') FROM reviews ORDER BY created DESC;`. Для демонстрации используйте открытые снимки и вымышленные сведения. Вымышленное направление ничего не отправляет. Клиническая база, DICOM-парсер, PACS и медицинская информационная система в прототип не подключены.

## Запуск сервиса

Понадобятся Linux x86_64 или WSL2, Git, curl, Docker Engine и Docker Compose. Для запуска готовой модели достаточно CPU. Выполняйте команды из корня репозитория.

```bash
git clone https://github.com/thepaypal/pediatric-pneumonia-ml.git
cd pediatric-pneumonia-ml
mkdir -p models
curl -fL --retry 3 -o models/model.pt \
  https://github.com/thepaypal/pediatric-pneumonia-ml/releases/download/v1.1.0/model.pt
curl -fL -o models/input_gate.pt \
  https://github.com/thepaypal/pediatric-pneumonia-ml/releases/download/v1.1.0/input_gate.pt
curl -fL -o models/SHA256SUMS \
  https://github.com/thepaypal/pediatric-pneumonia-ml/releases/download/v1.1.0/SHA256SUMS
(cd models && sha256sum -c SHA256SUMS)
docker compose up --build -d
docker compose ps
curl -fsS http://localhost:8000/health
```

Откройте интерфейс на http://localhost:8501 и выберите JPEG или PNG. По данным исследования подтвердите детский возраст и фронтальную проекцию. Swagger UI доступен на http://localhost:8000/docs. Compose публикует порты на loopback. Внутри сети контейнеров интерфейс находит API по имени сервиса `api`. При необходимости перед запуском укажите `MODEL_DIR` с другим каталогом, содержащим `model.pt` и `input_gate.pt`. Для остановки выполните `docker compose down`.

Если получен комплект `pediatric-pneumonia-submission.zip`, распакуйте его и перейдите в каталог с compose.yaml. Веса уже находятся в models. Выполните `(cd models && sha256sum -c SHA256SUMS)`, затем `docker compose up --build -d --wait`. Первый запуск на новой машине требует доступа к реестрам Docker и пакетов Python. Историю проекта можно восстановить командой `git clone project.bundle project-history`.

### Контракт API

`GET /health` возвращает состояние готовности и архитектуру загруженной модели. `POST /predict` принимает JSON с полями `image_base64` и `confirmed_pediatric_frontal` (логическое значение). Допускаются JPEG и PNG размером до 8 МиБ и 20 мегапикселей. Структуру обоих ответов проверяет Pydantic. Ответ содержит `label`, `score`, `threshold` и `architecture`. Значение `score` служит оценкой класса PNEUMONIA. Порог получен на валидации. Некорректный запрос получает HTTP 422.

```bash
python3 -c 'import base64,json,sys; print(json.dumps({"confirmed_pediatric_frontal":True,"image_base64":base64.b64encode(open(sys.argv[1],"rb").read()).decode()}))' \
  dataset/data/manual/case_01.jpeg > /tmp/pneumonia-request.json
curl -fsS -H 'Content-Type: application/json' --data-binary @/tmp/pneumonia-request.json \
  http://localhost:8000/predict
```

## Структура проекта

| Путь | Назначение |
|---|---|
| `configs/` | YAML-конфигурации архитектуры и обучения |
| `scripts/` | Получение и проверка данных, разбиение, запуск обучения |
| `pneumonia/` | Предобработка, модель, обучение, оценка и API |
| `ui/` | Просмотр нескольких снимков, протокол врача, SQLite и экспорт |
| `tests/` | Проверки чтения изображения, схем API и группировки серий |
| `notebooks/` | Выполненные исследовательские блокноты с пояснениями |
| `dataset.dvc` | Версия набора с манифестами и материалами ручной проверки |
| `dataset/sources`, `dataset/audit`, `dataset/data` | Исходный ZIP, результаты аудита, выборки и ручной набор |
| `dataset/pretrained`, `dataset/runs`, `dataset/models` | Исходные веса, результаты обучения, финальная модель и оценка |

## Подготовка данных и окружения

Используйте Python 3.12 и uv. Lock-файл фиксирует версии зависимостей для Linux x86_64 и Windows AMD64. Команды ниже рассчитаны на Bash. При размещении больших файлов на отдельном диске замените значение `ROOT` его абсолютным путём.

```bash
uv sync --frozen --all-groups
export ROOT="$PWD/dataset"
uv run --frozen --all-groups python scripts/fetch_assets.py "$ROOT"
uv run --frozen --all-groups python scripts/audit_dataset.py \
  "$ROOT/sources/pediatric-pneumonia-chest-xray.zip" "$ROOT/audit"
uv run --frozen --all-groups python scripts/prepare_data.py \
  "$ROOT/sources/pediatric-pneumonia-chest-xray.zip" "$ROOT/audit/source_manifest.csv" "$ROOT/data"
```

Скрипт загрузки сверяет SHA-256 исходного архива и трёх файлов весов. Аудит полностью декодирует изображения, сохраняет размеры и хеш пикселей. Группы серий определяются по именам файлов. Такой ключ приближённо отражает принадлежность снимков одному пациенту. Внешних медицинских идентификаторов в этом протоколе нет.

В исходном архиве 5856 изображений. После удаления пересечений и повторов в обучении участвуют 3802 изображения, в валидации 951, в итоговом тесте 598. Для демонстрации выделено 20 изображений с нейтральными именами. Ключ находится отдельно в `data/manual_key.csv`. Пространство исходного теста защищено от подбора архитектуры и порога.

## Эксперименты

```bash
bash scripts/train.sh configs/efficientnet.yaml "$ROOT" "$ROOT/runs/efficientnet"
bash scripts/train.sh configs/mobilenet.yaml "$ROOT" "$ROOT/runs/mobilenet"
bash scripts/train.sh configs/deit.yaml "$ROOT" "$ROOT/runs/deit"
uv run --frozen --group experiment python -m pneumonia.evaluate --root "$ROOT"
uv run --frozen --group experiment tensorboard --logdir "$ROOT/runs"
```

Bash-скрипт принимает путь к YAML, корень данных и необязательный каталог результата. Если третий аргумент пропущен, имя эксперимента берётся из YAML-файла. Для нового прогона используйте новый каталог. Запуск сохраняет конфигурацию, Git SHA, контрольные суммы данных и исходных весов, эпохи, лог, события TensorBoard и лучшие веса. Начальные энкодеры обучены на ImageNet. При фиксированном энкодере и детерминированном преобразовании признаки вычисляются один раз для каждого снимка. Градиентный спуск обучает новую голову на всех обучающих наблюдениях.

Выбор эпохи и архитектуры определяется максимумом ROC-AUC на валидации. Порог максимизирует сумму чувствительности и специфичности на этой же выборке. После выбора скрипт оценки записывает предсказания на итоговом тесте, матрицу ошибок и SHA-256 весов. При повторном сравнении используйте отдельный корень результатов.

## Результаты экспериментов

### Просмотр сохранённых запусков в MLflow

Во время обучения PyTorch записывал события TensorBoard. Для просмотра тех же трёх завершённых запусков в MLflow 3.18.0 запустите сервер из отдельного каталога. SQLite и артефакты хранятся на этой машине. В первом терминале выполните команды ниже.

```bash
mkdir -p "$ROOT/tracking-example"
cd "$ROOT/tracking-example"
uvx --from mlflow==3.18.0 mlflow server --backend-store-uri sqlite:///tracking.db \
  --artifacts-destination ./artifacts --host 127.0.0.1 --port 5000
```

Во втором терминале из корня репозитория импортируйте опубликованные JSON.

```bash
uv run --script scripts/import_mlflow.py --results results
```

Откройте http://127.0.0.1:5000, выберите **Model training**, затем эксперимент **Pediatric pneumonia - completed runs** и вкладку **Runs**. В каждой записи доступны конфигурация, Git SHA исходного опыта, ROC-AUC и потери по пяти эпохам, лучшая эпоха и исходный JSON. SHA-256 исходного результата защищает от дублирования при последовательном повторном импорте. Время регистрации соответствует импорту. Подготовка данных и обучение для этой демонстрации уже выполнены. [Руководство MLflow Tracking](https://mlflow.org/docs/latest/ml/tracking/quickstart/).

| Архитектура | Лучшая эпоха | Валидационная ROC-AUC | Время, мин |
|---|---:|---:|---:|
| tf_efficientnet_b2.in1k | 5 | 0.9972 | 12.2 |
| mobilenetv3_small_100.lamb_in1k | 4 | 0.9932 | 4.1 |
| deit_tiny_patch16_224.fb_in1k | 5 | 0.9912 | 11.0 |

На итоговой выборке из 598 снимков модель tf_efficientnet_b2.in1k получила ROC-AUC 0.9518, чувствительность 0.9788 и специфичность 0.6425 при пороге 0.5710. Файлы в results содержат полные параметры, контрольные суммы и метрики. Файл experiments.zip в релизе содержит журналы TensorBoard и сохранённые тестовые предсказания.

## Фильтр допустимых изображений

До оценки пневмонии API проверяет формат файла, подтверждение возраста и проекции, затем признаки изображения. При отказе возвращается HTTP 422 с полем `detail`. Клиент показывает причину и предлагает выбрать другой снимок. Допускаются фронтальные рентгенограммы грудной клетки пациентов младше 18 лет. Основной классификатор обучался на более узкой возрастной группе исходного набора.

Фильтр использует признаки фиксированной EfficientNetB2 для изображения в оттенках серого и логистическую регрессию. Нормализация обучена на тренировочной части. Порог 0.50714 выбран на валидации по наибольшему из четырёх 95-х процентилей оценок посторонних изображений. ROC-AUC фильтра на отложенных данных составляет 0.9916. При фиксированном пороге получены следующие числа.

| Тестовая группа | Допущено | Всего |
|---|---:|---:|
| Детские фронтальные, исходный проект | 150 | 150 |
| Детские фронтальные, NIH | 17 | 31 |
| Взрослые фронтальные, NIH | 2 | 50 |
| Боковые, Indiana | 0 | 46 |
| Снимки опорно-двигательной системы, FracAtlas | 2 | 70 |
| Фотографии Caltech-101 | 0 | 89 |

Для исходного набора использованы существующие части и группы серий, для NIH - идентификатор пациента, для Indiana - исследования, для Caltech - категории, для FracAtlas - исходные файлы. Удалены точные повторы тензоров. Семь повреждённых файлов FracAtlas пропущены при декодировании. Двадцать изображений для защиты исключены из обучения и выбора порога. Различия источников и протоколов съёмки могут влиять на оценку. Для боковых снимков детей отдельной подтверждённой выборки нет. Ошибки на NIH показывают, почему сведения об исследовании необходимы для подтверждения возраста.

Чтобы повторить обучение, подготовьте основной набор и сохраните опубликованный model.pt в "$ROOT/models". Исходные медицинские изображения остаются локально. Соблюдайте условия каждого источника. Архив FracAtlas берётся из версии Figshare, файл 65518038. CSV и результаты записываются в "$ROOT/gate".

```bash
mkdir -p "$ROOT/gate/sources"
curl -fL --retry 3 https://ndownloader.figshare.com/files/65518038 -o "$ROOT/gate/sources/frac.zip"
echo "fe9da2c7c285915ebee69dfdab8fd396  $ROOT/gate/sources/frac.zip" | md5sum -c -
uv run --frozen --all-groups python -m scripts.fetch_gate_photos "$ROOT/gate/photos"
uv run --frozen --all-groups python -m scripts.fetch_gate_views "$ROOT/gate/views"
uv run --frozen --all-groups python -m scripts.train_input_gate "$ROOT"
```

Метрики по всем частям хранятся в results/input_gate.json. Скрипты получения проверяют версию источника. [FracAtlas](https://doi.org/10.6084/m9.figshare.22363012), [Caltech-101](https://doi.org/10.22002/D1.20086), [NIH Chest X-ray](https://nihcc.app.box.com/v/ChestXray-NIHCC), [NLM Open-i](https://openi-vip.nlm.nih.gov/faq).

## DVC и проверки

История Git сохраняет этапы подготовки набора. Первая содержит ZIP из Kaggle, вторая также включает аудит, манифест разбиения и независимый комплект для демонстрации. Файлы снимков хранятся вне Git. Локальный DVC remote используется для проверки версий на рабочей машине. На другом компьютере набор можно восстановить приведёнными выше командами получения и подготовки. Каталоги `pretrained`, `runs` и `models` создаются для экспериментов и не входят в опубликованную контрольную сумму DVC-каталога. Перечисленные пути исключены через .dvcignore. Служебные даты в ZIP демонстрации берутся из исходного архива для побайтовой воспроизводимости.

```bash
git log --oneline -- dataset.dvc
uv run --frozen --all-groups dvc remote add --local -d coursework /path/to/existing/dvc-storage
uv run --frozen --all-groups dvc pull
uv run --frozen --all-groups dvc status
uv run --frozen --all-groups ruff check .
uv run --frozen --all-groups pytest -q
```

## Проверки рабочего места и новый эксперимент

Воспроизводимые команды из корня проекта приведены ниже. Передайте путь к дереву данных с ZIP в `sources/`, манифестом в `data/`, двумя весами и `test_predictions.csv` в `models/`. Файл предсказаний лежит в исходном комплекте результатов экспериментов.

```bash
uv run --frozen --all-groups pytest -q
uv run --frozen --all-groups ruff check .
uv run --frozen --group experiment python -m scripts.evaluate_cascade "$ROOT" results-local
uv run --frozen --group experiment python scripts/diagnostic_plots.py \
  "$ROOT/models/test_predictions.csv" results-local
python3 scripts/benchmark_service.py "$ROOT/data/manual" results-local
```

Парная проверка на 598 тестовых случаях воспроизвела все исходные классы. Фильтр допустил 595 файлов и отказал трём снимкам NORMAL, которые основной классификатор распознал бы верно. Среди получивших ответ совпали 508/595, среди всех обращений итоговый верный класс получили 508/598. AP равна 0,966 при доле положительного класса 0,630. [Числа эксперимента](results/cascade.json).

Кнопка «Показать карту вклада» вызывает `POST /explain` с той же схемой входа, что у `/predict`. Ответ дополнительно содержит PNG в Base64 и размер сетки. Для EfficientNetB2 вычисляется CAM по весам линейной головы и картам перед глобальным усреднением. Выделяется положительная часть вклада в выбранный класс, у NORMAL знак меняется. Нормализация индивидуальна для каждого кадра. Подсветка не является сегментацией воспаления. Проверены 20 реальных карт и шесть ошибочных запросов к двум маршрутам.

В тестах архива проверяются состав ZIP, корректность HTML, обязательный комментарий при несогласии, неизменность пиксельного файла и повторная или одновременная запись. Браузерная проверка включала переход к другому файлу и возврат к черновику, чтение реального результата, сохранение и выгрузку. Скрипт нагрузки отправляет по 20 настоящих запросов при 1, 2 и 4 клиентах после прогрева. Сохранены [результаты замера](results/load.json). Длительность характеризует конкретный прогон.

Если страница не открывается, проверьте `docker compose ps`, затем `docker compose logs --tail 40 api ui`. Для ошибки весов сверьте `MODEL_DIR` и SHA256SUMS. Если сохранение не удалось, проверьте свободное место и доступность `ARCHIVE_DIR` для записи. Остановка из каталога комплекта: `docker compose down`. Сохранённые файлы доступны после повторного запуска.

Для воспроизведения браузерного сценария нужен Node.js с Playwright 1.62.1 и установленным Chromium. Модуль доступен через обычный поиск модулей Node или `NODE_PATH`. У браузера может быть задан путь `CHROME_BIN`. Из каталога комплекта выполните `node scripts/check_browser.cjs demo demo/outside.png results-local/browser`. Проверка сохраняет один учебный протокол с синтетическими полями и скриншоты в указанном каталоге.

## Источники изображений и методов

Три финальные архитектуры сравнивались после пяти эпох обучения своих голов. У используемой EfficientNetB2 последняя карта имеет размер 1408 × 7 × 7. Глобальное среднее, dropout и линейный слой преобразуют её в логит. Дополнительный фильтр использует 1408 серых признаков, стандартизацию и взвешенную логистическую регрессию. Повторное обучение фильтра по зафиксированному разбиению сохраняет исходные рабочие веса при запуске с отдельным каталогом результатов:

```bash
uv run --frozen --group experiment python -m scripts.train_input_gate "$ROOT" --output results-local/gate
uv run --frozen --group experiment python -m scripts.manual_experiments "$ROOT" results-local
```

Для первой команды нужны исходные данные фильтра или кеши признаков всех шести групп из исходного опыта, для второй - три обученные модели в `runs/` и ручной набор. Подробные результаты [повторения фильтра](results/gate_repeat.json), [парного сравнения моделей и JPEG-копий](results/manual_experiments.json) и [двух внешних контролей](results/external_controls.json) доступны без повторного обучения. Котёнок и рентгенограмма детской стопы в локальном комплекте лежат в `demo/kitten.jpg` и `demo/foot.jpg`: оба запроса вернули 422. [Фотография Dcoetzee](https://commons.wikimedia.org/wiki/File:Tabby_kitten_sitting.jpg), [рентгенограмма из Bonepit/UC San Diego](https://commons.wikimedia.org/wiki/File:X-ray_of_a_normal_foot_of_a_12_year_old_male_-_dorsoplantar.jpg).

- Фон предоставлен автором задания для демонстрационного интерфейса. Иллюстрация на фоне не используется моделью. Рентгенограмма с авторской отметкой показана отдельно: Hart A., Lee E. Y., *Pediatric Chest Disorders: Practical Imaging Approach to Diagnosis*, рис. 10.7, 2019. Изменён только размер отображения. [Глава](https://doi.org/10.1007/978-3-030-11149-6_10), [лицензия CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

- Исходные изображения и аннотации предоставили D. Kermany, K. Zhang и M. Goldbaum. Версия архива для проекта опубликована пользователем Larxel на Kaggle под CC BY 4.0. Изменения в проекте включают формирование выборок, удаление повторов и переименование демонстрационных копий. [Исходный набор](https://data.mendeley.com/datasets/rscbjbr9sj/2), [версия Kaggle](https://www.kaggle.com/datasets/andrewmvd/pediatric-pneumonia-chest-xray), [лицензия](https://creativecommons.org/licenses/by/4.0/).
- Базовый протокол EfficientNetB2 адаптирован из ноутбука Miloud Bendjedda. Реализация на PyTorch использует отдельный протокол группировки и выбора модели. [Бенчмарк Kaggle](https://www.kaggle.com/code/miloudbendjedda/rsna-pediatric-ds-with-efficientnetb2).
- Исходные веса и реализации архитектур распространяются через timm. [EfficientNetB2](https://huggingface.co/timm/tf_efficientnet_b2.in1k), [MobileNetV3-Small](https://huggingface.co/timm/mobilenetv3_small_100.lamb_in1k), [DeiT-Tiny](https://huggingface.co/timm/deit_tiny_patch16_224.fb_in1k).
