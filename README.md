# GigaAM v3 MLX

<p align="center">
  <strong>Нативное оффлайн-распознавание русской речи для iPhone, iPad и Mac</strong>
</p>

<p align="center">
  <a href="https://huggingface.co/kruatech/gigaam-v3-mlx"><img alt="Hugging Face" src="https://img.shields.io/badge/Hugging%20Face-gigaam--v3--mlx-yellow"></a>
  <a href="https://huggingface.co/ai-sage/GigaAM-v3"><img alt="Base model" src="https://img.shields.io/badge/model-GigaAM%20v3%20RNNT-blue"></a>
  <img alt="MLX" src="https://img.shields.io/badge/runtime-MLX%20Swift-000000">
  <img alt="Apple" src="https://img.shields.io/badge/Apple-iPhone%20%7C%20iPad%20%7C%20Mac-lightgrey">
  <img alt="Offline" src="https://img.shields.io/badge/offline-no%20cloud-success">
  <img alt="License" src="https://img.shields.io/badge/license-MIT-green">
</p>

---

## Зачем это

**GigaAM v3 MLX** — Swift/MLX runtime для локального распознавания русской речи на Apple-платформах. Он нужен, когда ASR должен работать прямо внутри iOS/macOS-приложения: без Python-сервиса, без облака и без отправки аудио на сервер.

MLX выбран как Apple-first runtime: он хорошо подходит для Swift Package Manager, Apple Silicon и нативной интеграции в приложения для iPhone, iPad и Mac.

Модель: [kruatech/gigaam-v3-mlx](https://huggingface.co/kruatech/gigaam-v3-mlx)

---

## Быстрый старт

### 1. Скачать модель

```bash
hf download kruatech/gigaam-v3-mlx \
  --repo-type model \
  --local-dir Models/GigaAM-v3-MLX
```

### 2. Собрать CLI

```bash
make build
```

### 3. Запустить распознавание

```bash
.build/arm64-apple-macosx/release/gigaamkit \
  --model-dir Models/GigaAM-v3-MLX \
  path/to/audio.wav
```

Информация о runtime и модели:

```bash
.build/arm64-apple-macosx/release/gigaamkit \
  --model-dir Models/GigaAM-v3-MLX \
  --info
```

---

## Интеграция через Swift Package Manager

Добавьте репозиторий в Xcode:

```text
File → Add Package Dependencies…
```

Или через `Package.swift`:

```swift
.package(url: "https://github.com/kruatech/gigaam-v3-mlx", from: "0.1.0")
```

Для разработки можно временно использовать `branch: "main"`, но для production лучше фиксировать версию релиза.

Подключите продукт:

```swift
.product(name: "GigaAMKit", package: "gigaam-v3-mlx")
```

Минимальный пример:

```swift
import Foundation
import GigaAMKit

let recognizer = try GigaAMRecognizer(
    configuration: .init(
        modelDirectory: URL(fileURLWithPath: "Models/GigaAM-v3-MLX")
    )
)

let result = try await recognizer.transcribe(
    url: URL(fileURLWithPath: "audio.wav")
)

print(result.text)
```

### Пословные таймстемпы

`GigaAMResult.words` содержит слова с временными границами. Таймстемпы строятся из трассы жадного RNNT-декодера: у каждого эмитированного токена известен индекс кадра энкодера (разрешение — один кадр, 40 мс: mel hop 10 мс × 4 subsampling). Начало слова — кадр первого токена, конец — кадр последнего + 1; пунктуация e2e-модели прикрепляется к предыдущему слову.

```swift
for word in result.words {
    print(String(format: "[%6.2f – %6.2f] %@", word.start, word.end, word.text))
}
```

Отдельного прохода выравнивания нет — тайминги считаются из тех же данных, что и текст, бесплатно по времени инференса.

---

## Архитектура runtime

```mermaid
flowchart LR
    A[Audio file / PCM] --> B[Native audio loader]
    B --> C[16 kHz mono Float32]
    C --> D[Mel spectrogram]
    D --> E[Conformer encoder]
    E --> F[RNNT greedy decoder]
    F --> G[SentencePiece tokenizer]
    G --> H[Text]
```

Модель использует **Conformer encoder**: архитектуру, которая сочетает self-attention и convolution blocks — хорошо подходит для речи.

**RNNT** позволяет выполнять последовательное декодирование без внешней языковой модели. В этом runtime используется greedy RNNT decoding: простой и быстрый вариант для offline-инференса.

---

## Платформы

| Платформа               | Статус                              |
| ----------------------- | ----------------------------------- |
| macOS Apple Silicon     | ✅ проверено                        |
| iOS (iPhone 15 Pro Max) | ✅ проверено                        |
| iPadOS (iPad Pro 6th gen) | ✅ проверено                      |

---

## Качество распознавания

Замеры выполнены на **Apple M1 Max**, release build.

Методика: каждый клип распознавался независимо без языковой модели. Reference и hypothesis нормализованы одинаково: нижний регистр, пунктуация удалена, пробелы схлопнуты.

| Датасет | Split | Тип | Клипов | WER | CER |
| ------- | ----- | --- | -----: | --: | --: |
| [CV Scripted Speech 25.0 ru](https://mozilladatacollective.com/datasets/cmn2h1dg201gro107lpynbbd6) | test | чтение текста | 995 | **6.76%** | **2.55%** |
| [CV Spontaneous Speech 3.0 ru](https://mozilladatacollective.com/datasets/cmn1pnb4n00vfmm07eqydzilq) | test | разговорная речь | 276 | **9.86%** | **5.83%** |

Spontaneous Speech — сложный сценарий: разговорная речь, слова-паразиты, нестандартная лексика. WER на чтении текстов ожидаемо ниже.

---

## Производительность

Замеры выполнены на **Apple M1 Max**, release build.

### Inference

| Сценарий                   |        Значение |
| -------------------------- | --------------: |
| Короткое аудио, ~6 секунд  |      ~0.168 сек |
| Скорость на коротком аудио | ~35.8× realtime |
| Long-form, 15 мин 11 сек   |       ~24.2 сек |
| Скорость long-form         | ~37.6× realtime |
| Peak RSS, long-form        |        ~1.15 GB |

### Benchmark на 276 клипах (CV Spontaneous Speech 3.0)

| Режим | Время / клип | RTF avg | RTF median | Speed avg | Peak RSS |
| ----- | -----------: | ------: | ---------: | --------: | -------: |
| Cold (per-process) | 1.87s | 0.16 | 0.12 | ~6.3× | 992 MB |
| Warm (batch, модель в памяти) | 0.49s | 0.05 | 0.03 | ~20× | 981 MB |

**Cold** — каждый клип запускает новый процесс, включая загрузку модели (~1.4s overhead).
**Warm** — модель загружена один раз, все клипы обрабатываются последовательно в одном процессе.

---

## Требования

| Компонент    | Значение                                              |
| ------------ | ----------------------------------------------------- |
| Swift        | 5.10+                                                 |
| Runtime      | MLX Swift                                             |
| macOS        | Apple Silicon                                         |
| iOS / iPadOS | arm64 Apple devices                                   |
| Audio        | WAV/PCM, приводится к 16 kHz mono                     |
| RAM          | ~1.0–1.2 GB peak RSS; проверено на M1 Max, iPhone 15 Pro Max и iPad Pro 6th gen |

---

## Аудио

Основной проверенный сценарий:

| Параметр    | Значение |
| ----------- | -------- |
| Container   | WAV      |
| Encoding    | PCM16    |
| Channels    | mono     |
| Sample rate | 16 kHz   |

Runtime содержит native audio loader. Поддержка дополнительных форматов зависит от Apple audio stack и должна проверяться отдельно для конкретного приложения.

---

## Ограничения

* Long-form аудио обрабатывается чанками.
* Android/backend/server runtime не является целью этого репозитория.

---

## Roadmap

* [x] Проверка на реальных iPhone устройствах (iPhone 15 Pro Max ✅).
* [x] Проверка на iPad (iPad Pro 6th gen ✅).
* [ ] Overlap-aware chunk merging для long-form аудио.
* [ ] Timestamp-aware segmentation.
* [x] Word-level timestamps.
* [ ] Пример iOS-приложения.

---

## Contributing

Issues и pull requests приветствуются.

Полезные направления:

* iPad device benchmarks;
* улучшение audio loader;
* long-form chunking;
* timestamps;
* подготовка стабильных релизов и версионирование SPM;
* примеры интеграции в iOS/macOS приложения.

---

## Лицензия

MIT.
