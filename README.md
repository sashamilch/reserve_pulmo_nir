# Pulmo Consilium

Исследование бинарной классификации детских рентгенограмм грудной клетки и локальная демонстрация на FastAPI и Streamlit. Сервис предназначен для учебных данных. Клиническая пригодность не установлена. Не загружайте персональные данные или снимки пациентов из медицинских систем.

[Отчёт в PDF](docs/report.pdf) · [Модели и эксперименты](https://github.com/thepaypal/pediatric-pneumonia-ml/releases/tag/v2.0.0) · [Блокнот Colab](notebooks/colab_reproduction.ipynb) · [Все метрики](results/study/study.json) · [Версия 1.1](https://github.com/thepaypal/pediatric-pneumonia-ml/tree/v1.1.0)

## Идея и проверка

Отправной точкой стал доклад Юрия Горишнего о [TabPack](https://arxiv.org/abs/2607.05380) на [Yandex Research Reading Group в московском ШАДе](https://cs.hse.ru/big-data/yandexlab/announcements/1229565399.html) 15 декабря 2026 года. В работе проверяется перенос идеи ансамблирования на рентгенограммы после PCA. Для парного опыта с фиксированной шириной и глубиной использован [TabM](https://arxiv.org/abs/2410.24210). TabPack сам отбирает сети, поэтому рассмотрен отдельно.

## Что показал эксперимент

На 598 снимках из 406 групп ансамбль TabM с Adam лучше ранжировал примеры, чем одиночный MLP с тем же входом. Эффект на F₂ зависел от признаков. В таблице приведены средние трёх инициализаций. Интервалы получены в 5 000 парных повторов по группам файлов. Настоящие идентификаторы пациентов недоступны.

| Вход | ROC-AUC MLP | ROC-AUC TabM | Разность ROC-AUC и 95% ДИ | Разность F₂ |
|---|---:|---:|---:|---:|
| Яркость 128 × 128, PCA 95% | 0,9161 | 0,9263 | +0,0102 [+0,0026, +0,0180] | +0,0088 |
| EfficientNet-B2, 1 408 признаков | 0,9514 | 0,9638 | +0,0124 [+0,0043, +0,0216] | −0,0062 |

![Разности метрик, вертикальная линия соответствует отсутствию эффекта](docs/figures/effects.png)

Последняя строка рисунка показывает разность эффектов между B2 и PCA. В сравнении линейных голов замена B2 на EfficientNetV2-B2 и добавление полей не дали убедительного роста ROC-AUC. Muon применялся к двум скрытым матрицам, остальные параметры обновлял Adam. Устойчивого преимущества Muon не выявлено. [TabPack](results/study/tabpack.json) проверен отдельно на валидации с восемью кандидатами.

После основной серии добавлена [логистическая регрессия](results/study/logistic.json) на тех же PCA-матрицах. На тесте ROC-AUC равна 0,9064, F₂ равна 0,9207. У TabM с Adam прирост ROC-AUC составил 0,0199 (95% ДИ от 0,0109 до 0,0299). Интервал разности F₂ от −0,00004 до 0,01355 включает ноль. Контроль не участвовал в выборе модели. Доступны [веса](results/study/logistic.npz) и [оценки всех 598 случаев](results/study/logistic.csv).

Важное ограничение выявил [контроль по геометрии](results/study/controls.json). Только по ширине, высоте и их отношению получена ROC-AUC 0,905 на валидации. Необходима независимая проверка на другой аппаратуре и в других учреждениях.

### Какую модель использует демонстрация

Правило выбора зафиксировано в [selection.json](results/study/selection.json). Для каждой инициализации порог максимизировал F₂ на внутренних 761 снимке. После повторного обучения на 3 802 снимках он перенесён без изменения. Семейство выбрано по средней F₂ на 951 валидационном снимке, экземпляр для сервиса всегда имеет seed 42. Приведённые ниже результаты рассчитаны до фильтра допуска.

| Версия | Порог | TP | FN | TN | FP | ROC-AUC | F₂ |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1.1 · B2, линейная голова | 0,570998 | 369 | 8 | 142 | 79 | 0,9518 | 0,9433 |
| 2.0 · B2, TabM, Muon + Adam | 0,015527 | 377 | 0 | 73 | 148 | 0,9550 | 0,9272 |

Победитель на валидации дал 69 дополнительных ложных тревог и устранил 8 пропусков. [Разность F₂](results/study/versions.json) составила −0,0161 с интервалом от −0,0308 до −0,0020. Эти результаты не обосновывают замену прежней модели в клиническом процессе. Тест использовался и в предыдущей работе. Порог по нему не корректировался.

![Проверка открытого учебного снимка в браузере](docs/figures/service.png)

В одной сессии проверены [отказ на фотографии котёнка](docs/figures/gate.png) и [выгрузка учебного протокола](docs/figures/export.png). Автор фотографии — Dcoetzee, [Wikimedia Commons, общественное достояние](https://commons.wikimedia.org/wiki/File:Tabby_kitten_sitting.jpg).

## Запуск локально

Для запуска из клона достаточно CPU, Docker Compose и curl. В Bash из корня проекта выполните команды ниже. Порты опубликованы только на loopback.

```bash
mkdir -p models
BASE=https://github.com/thepaypal/pediatric-pneumonia-ml/releases/download/v2.0.0
for f in model.pt input_gate.pt study_head.pt SHA256SUMS; do
  curl -fL --retry 3 "$BASE/$f" -o "models/$f" || exit 1
done
(cd models && sha256sum -c SHA256SUMS) || exit 1
docker compose up --build -d --wait
curl -fsS http://127.0.0.1:8000/health
```

[Интерфейс](http://127.0.0.1:8501) · [Документация API](http://127.0.0.1:8000/docs). Для остановки выполните `docker compose down`. На Windows после загрузки весов можно запустить `Запустить сервис.cmd` с WSL2, Ubuntu-24.04 и Docker Engine. Используйте образы, собранные для данной версии.

Файл `model.pt` содержит энкодер и исходную голову. Фильтр `input_gate.pt` и новый классификатор `study_head.pt` проверяют привязку к SHA-256 энкодера. В ответе `/health` ожидается `b2-TabM-Muon-0.01-0.2-42`. Для воспроизведения версии 1.1 скопируйте только первые два файла в отдельный каталог и укажите его в `MODEL_DIR` перед запуском. Если файла новой головы нет, API загружает старую линейную модель.

1. Загрузите учебные JPEG или PNG до 8 МиБ и 20 мегапикселей. Подтвердите детский возраст и фронтальную проекцию по сведениям об исследовании.
2. Выберите снимок и нажмите «Проверить снимок». Оценка PNEUMONIA не калибрована как индивидуальный риск. Фильтр может ошибаться.
3. Заполните демонстрационную анкету. При несогласии оставьте комментарий. Протокол и изображение сохраняются в локальной SQLite в каталоге `archive/`. Выгрузка создаёт ZIP. Передачи в клиническую систему нет.

`POST /predict` принимает JSON с полями `image_base64` и `confirmed_pediatric_frontal` (логическое значение). Возвращает `label`, `score`, `threshold`, `architecture`. Некорректный запрос или отказ фильтра дают 422. Для TabM запрос `/explain` возвращает 409. Кнопка «Сравнить с CNN и показать Grad-CAM» вызывает `/explain/cnn`. После проверки входа исходная EfficientNet-B2 с линейной головой выдаёт собственные оценку, порог, класс и карту. Прогноз TabM в протоколе не меняется.

![Исходный снимок и Grad-CAM отдельной CNN](docs/figures/gradcam.png)

В [реализации Grad-CAM](pneumonia/explain.py) градиент логита выбранного класса усредняется по пространственным координатам последнего свёрточного блока. Для NORMAL знак логита меняется. После взвешивания каналов сохраняется положительная часть карты. Цвет нормируется отдельно для каждого снимка. Карта не очерчивает очаг и не подтверждает диагноз. Метод описан в [работе Selvaraju и соавторов](https://openaccess.thecvf.com/content_ICCV_2017/papers/Selvaraju_Grad-CAM_Visual_Explanations_ICCV_2017_paper.pdf).

После PCA признаки не образуют пространственной сетки. Для связки CNN и TabM градиент можно провести к свёрточному слою, однако такая карта не показывает отдельно роль каждой ветви ансамбля. В демонстрации Grad-CAM строится только для самостоятельной CNN.

## Воспроизведение исследования

[Прогнозы всех 54 запусков](results/study/scores.csv) содержат индексы снимка и группы, метку и оценки. [Истории эпох](results/study/epochs.json) позволяют восстановить кривые. В [архиве экспериментов](https://github.com/thepaypal/pediatric-pneumonia-ml/releases/download/v2.0.0/experiments.zip) лежат веса, преобразования, результаты внутреннего обучения, повторного обучения и пилотов. Исходные медицинские архивы и персональные данные не входят в комплект. Скрипт `python -m scripts.check_results` проверяет опубликованные метрики без доступа к архиву снимков. Загружайте сериализованные модели, особенно joblib, только из доверенного источника.

### Данные и журнал

Используются Python 3.12 и uv. Сначала скачайте комплект весов в `models/` и запустите в отдельном терминале локальный MLflow.

```bash
uvx --from mlflow==3.18.0 mlflow server --backend-store-uri sqlite:///tracking.db \
  --artifacts-destination ./artifacts --host 127.0.0.1 --port 5000
```

В [MLflow](http://127.0.0.1:5000) можно следить за эпохами. Здесь используется стандартный эксперимент 0. Для отдельного эксперимента задайте его существующий идентификатор в переменной EXP. Выберите новый каталог для каждого независимого повтора. Команды пропускают уже рассчитанные варианты и проверяют зафиксированный выбор.

```bash
set -e
uv sync --frozen --all-groups
ROOT="$PWD/dataset"
OUT="$PWD/results-local/reproduction"
EXP=0
V2="$ROOT/pretrained/tf_efficientnetv2_b2.in1k.safetensors"
mkdir -p "$OUT" "$ROOT/models"
cp models/model.pt models/input_gate.pt "$ROOT/models/"
runpy() { uv run --frozen --all-groups python -m "scripts.$1" "${@:2}"; }
runpy fetch_assets "$ROOT"
ZIP="$ROOT/sources/pediatric-pneumonia-chest-xray.zip"
runpy audit_dataset "$ZIP" "$ROOT/audit"
runpy prepare_data "$ZIP" "$ROOT/audit/source_manifest.csv" "$ROOT/data"
```

Публичное [издание Larxel](https://www.kaggle.com/datasets/andrewmvd/pediatric-pneumonia-chest-xray) содержит 5 856 снимков. Аудит и правила группировки описаны в главе 2 отчёта. В истории проекта доступен `dataset.dvc`. Команды `dvc pull` и `dvc status` требуют доступа к ранее настроенному хранилищу. Приведённый выше путь воспроизводит подготовку напрямую.

### Два повтора на T4

[Блокнот](notebooks/colab_reproduction.ipynb) содержит код фактических запусков GoogLeNet и ResNet-50. Исходный тест Kaggle включает 624 снимка и отличается от теста основной серии. Веса и журналы T4 можно получить без нового обучения.

```bash
for f in pulmo_t4.zip pulmo_resnet.zip; do
  curl -fL --retry 3 "$BASE/$f" -o "$OUT/$f"
done
runpy verify_colab "$ROOT" "$OUT" "$OUT" --experiment "$EXP"
```

Проверяются 5 856 хешей и метрики по сохранённым прогнозам. На T4 обновление весов заняло 182,0 с для GoogLeNet и 2 907,8 с для пяти разбиений ResNet-50. Результаты и контрольные суммы весов приведены в [сводке](results/study/colab/summary.json).

### Основная серия на CPU

```bash
runpy optimizer_pilot "$ROOT" "$OUT/pilot" --experiment "$EXP"
runpy summarize_pilot "$OUT/pilot"
runpy study_data "$ROOT" "$OUT" --experiment "$EXP"
runpy input_controls "$ROOT" "$OUT"
runpy local_encoders "$ROOT" "$OUT" "$V2" --experiment "$EXP"
for feature in pca b2 v2 pad; do
  runpy study "$ROOT" "$OUT" "$feature" --experiment "$EXP"
done
runpy study_results "$ROOT" "$OUT" --experiment "$EXP" --lock-only
runpy study_results "$ROOT" "$OUT" --experiment "$EXP"
runpy paired_logistic "$ROOT" "$OUT" "$OUT" --experiment "$EXP"
runpy group_sensitivity "$ROOT" "$OUT" --experiment "$EXP"
runpy tabpack_pilot "$ROOT" "$OUT" --experiment "$EXP"
runpy study_figures "$ROOT" "$OUT" "$OUT/figures"
runpy export_study "$ROOT" "$OUT" "$OUT/models" "$V2"
runpy replay_study "$ROOT" "$OUT" "$OUT/models"
```

Путь к кэшу энкодеров имеет историческое имя `gpu/`. Все три массива признаков основной серии вычислены локально на CPU. Вложенная PCA обучена на 3 041 снимке, итоговая на 3 802. Повторы с разными версиями библиотек и оборудования могут давать небольшие численные отличия. Новые веса сохраняются отдельно от опубликованных.

## Сравнение архитектур в MLflow

![Сравнение MLP и TabM на PCA в MLflow](docs/figures/mlflow.png)

На панели MLflow показаны два запуска с Adam и начальным состоянием 42. Каждая точка соответствует одной эпохе. Слева показана валидационная ROC-AUC, в центре и справа — потери на валидации и обучении. У MLP после четвёртой эпохи эти кривые расходятся. Чтобы открыть ту же пару, в разделе Runs выберите вид Charts и задайте фильтр `attributes.run_name LIKE 'pca-%-Adam-0.001-0.2-42-refit'`.

[Выгрузка MLflow](results/mlflow) содержит 12 запусков по 15 эпох с начальным состоянием 17, 42 или 71. Четыре показателя каждой эпохи сверены с журналами обучения. На сводных графиках для [PCA](docs/figures/pca_curves.png) и [EfficientNet-B2](docs/figures/b2_curves.png) заливка показывает размах трёх повторов.

Построить обе панели из сохранённой выгрузки можно без сервера и исходных снимков.

```bash
uv run --frozen --all-groups python -m scripts.mlflow_curves results/mlflow figures
```

Для проверки собственного повтора после обучения используйте тот же эксперимент и каталог журналов. Для каждой конфигурации нужен один завершённый запуск.

```bash
runpy mlflow_curves "$OUT/export" "$OUT/figures" --archive "$OUT" --experiment "$EXP"
```

## Проверки и производительность

В полном прогоне прошёл 41 тест. Без PULMO_TEST_ROOT три проверки с реальными файлами пропускаются. Для них нужны файлы `data/manual/`, `gate/photos/2.png` и комплект весов. Для браузерной проверки нужны работающий интерфейс, Node.js, Playwright и Chromium. При необходимости задайте CHROME_BIN.

```bash
uv run --frozen --all-groups ruff check .
uv run --frozen --all-groups python -m scripts.check_results
PULMO_TEST_ROOT="$ROOT" MODEL_PATH="$PWD/models/model.pt" uv run --frozen --all-groups pytest -q
runpy benchmark_service "$ROOT/data/manual" "$OUT/load"
runpy benchmark_inference "$ROOT/data/manual" models "$OUT/load"
node scripts/check_browser.cjs "$ROOT/data/manual" "$ROOT/gate/photos/2.png" "$OUT/ui"
```

На Ryzen 5 3500U при четырёх клиентах p95 полного HTTP-ответа составил 891,4 мс. В отдельной серии p95 классификатора составил 295,6 мс. В каждом режиме проверено 20 запросов после прогрева. Длительная доступность и отказоустойчивость не проверялись. [HTTP](results/study/load/load.json) · [Инференс](results/study/load/inference.json) · [Браузер](results/study/ui.json) · [Сверка 598 снимков](results/study/replay.json).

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
uv run --frozen --all-groups python -m scripts.train_input_gate "$ROOT" --output results-local/gate
```

Метрики по всем частям хранятся в results/input_gate.json. Скрипты получения проверяют версию источника. [FracAtlas](https://doi.org/10.6084/m9.figshare.22363012), [Caltech-101](https://doi.org/10.22002/D1.20086), [NIH Chest X-ray](https://nihcc.app.box.com/v/ChestXray-NIHCC), [NLM Open-i](https://openi-vip.nlm.nih.gov/faq).


## Источники и лицензии

- Фон предоставлен автором задания для демонстрационного интерфейса. Иллюстрация на фоне не используется моделью. Рентгенограмма с авторской отметкой показана отдельно. Hart A., Lee E. Y., *Pediatric Chest Disorders: Practical Imaging Approach to Diagnosis*, рис. 10.7, 2019. Изменён только размер отображения. [Глава](https://doi.org/10.1007/978-3-030-11149-6_10), [лицензия CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

- Исходные изображения и аннотации предоставили D. Kermany, K. Zhang и M. Goldbaum. Версия архива для проекта опубликована пользователем Larxel на Kaggle под CC BY 4.0. Изменения в проекте включают формирование выборок, удаление повторов и переименование демонстрационных копий. [Исходный набор](https://data.mendeley.com/datasets/rscbjbr9sj/2), [версия Kaggle](https://www.kaggle.com/datasets/andrewmvd/pediatric-pneumonia-chest-xray), [лицензия](https://creativecommons.org/licenses/by/4.0/).
- Базовый протокол EfficientNetB2 адаптирован из ноутбука Miloud Bendjedda. Реализация на PyTorch использует отдельный протокол группировки и выбора модели. [Бенчмарк Kaggle](https://www.kaggle.com/code/miloudbendjedda/rsna-pediatric-ds-with-efficientnetb2).
- Исходные веса и реализации архитектур распространяются через timm. [EfficientNetB2](https://huggingface.co/timm/tf_efficientnet_b2.in1k), [MobileNetV3-Small](https://huggingface.co/timm/mobilenetv3_small_100.lamb_in1k), [DeiT-Tiny](https://huggingface.co/timm/deit_tiny_patch16_224.fb_in1k).
