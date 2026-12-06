# APEX BIO V13 · интеграционный пилот

[Аудит истории и выводы](AUDIT_RU.md) · [Мастер-промпт для 500 000 ячеек](MASTER_PROMPT_RU.md)

В отдельном архиве поставки уже есть исходные веса и решатели в models, physical и controls. В Git-каталоге v13 доступны код пилота и измерения. Для сборки из Git скачайте два исходных архива и выполните из v13:

```sh
python prepare.py APEX_BIO_V1-V12_recovery.zip APEX_BIO_early_speech_replay.zip .
```

[Восстановленные V1–V12](https://chatgpt.com/library?file_id=libfile_9212bc5909608191953122e70a6fd627&account_id=b559bab2-3ebc-44f3-89da-3a3f977fe3c8) · [Архив ранней речи](https://chatgpt.com/library?file_id=libfile_db38f67086c081918aafd0580d4dcb66&account_id=b559bab2-3ebc-44f3-89da-3a3f977fe3c8)

Проверено в Linux с Python 3.12, NumPy 2.3.5 и Numba 0.68.1. Сравнение с V12 использует Node.js. Запускайте из корня распакованного комплекта, в каталоге с правом записи для кеша JIT и состояний.

```sh
python -m pip install numpy==2.3.5 numba==0.68.1
python memory_cli.py models physical demo.npz write 0 белка
python memory_cli.py models physical demo.npz read 0
python memory_cli.py models physical demo.npz revise 0 мальчик
python memory_cli.py models physical demo.npz read 0
```

read получает только ключ. write создаёт или обновляет файл проводимостей; revise дополнительно считывает исправленный и соседние ключи и при необходимости повторяет запись. При неудаче оставляет предыдущее состояние. Вывод включает числа спайков, выбранного персонажа, саму фразу и остановку.

Для независимого повтора измерений:

```sh
python pilot.py models physical --output pilot-rerun.json
python compare_stories.py models controls/v12/recovery --output compare-rerun.json
python new_stories.py models --output new-rerun.json
python check_revisions.py models physical --output revision-rerun.json
python check_revisions.py models physical --seeds 305 306 307 --output diagnostic-rerun.json
python scale_probe.py models --output scale-rerun.json
node controls/v10/relational_transfer.js > transfer-rerun.json
node controls/v11/active_transfer.js > active-rerun.json
```

pilot_results.json хранит настройки декодера и все ответы до и после вмешательств. Сравните повторённые метрики с одноимёнными исходными файлами. У графовых контролей сравнивайте объект results. В scale.json время и RSS зависят от компьютера. При создании нового пилота сохраните прежние контрольные точки.
