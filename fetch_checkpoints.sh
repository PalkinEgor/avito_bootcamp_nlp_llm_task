#!/bin/bash
# Скачивает чекпоинты ансамбля (~2 ГБ) с Google Drive и распаковывает в checkpoints/
# (в git не помещаются: лимит GitHub - 100 МБ на файл; при сбое curl подскажет gdown).
set -e

FILE_ID="1fYVMlranv6wIadWjEwJCVTJLOn_jPx7d"
CHECKPOINTS_URL="https://drive.usercontent.google.com/download?id=${FILE_ID}&export=download&confirm=t"
FALLBACK_URL="https://drive.google.com/file/d/${FILE_ID}/view"
ZIP="checkpoints.zip"

if [ -d checkpoints/catboost ] && [ -d checkpoints/ruRoBERTa-large ] && [ -d checkpoints/RuModernBERT ]; then
    echo "checkpoints/ уже на месте — ничего не делаю"
    exit 0
fi

if [ ! -f "$ZIP" ]; then
    echo "качаю $ZIP (~2 ГБ) с Google Drive..."
    if ! curl -L --fail --retry 3 --retry-delay 5 -o "$ZIP" "$CHECKPOINTS_URL"; then
        echo "curl не смог. Попробуй gdown:"
        echo "  pip install gdown"
        echo "  gdown --fuzzy '$FALLBACK_URL' -O $ZIP"
        echo "  bash fetch_checkpoints.sh"
        exit 1
    fi
fi

# проверка 1: это настоящий zip, а не html-страница ошибки Drive
SIGNATURE="$(head -c 4 "$ZIP" | od -An -c | tr -d ' \n')"
if [ "$SIGNATURE" != "PK003004" ]; then
    echo "ошибка: $ZIP — не zip (Drive, похоже, отдал html-страницу)"
    rm -f "$ZIP"
    exit 1
fi
# проверка 2: zip скачан целиком — сигнатура оглавления в 22 байтах от конца
EOCD="$(tail -c 22 "$ZIP" | head -c 4 | od -An -c | tr -d ' \n')"
if [ "$EOCD" != "PK005006" ]; then
    echo "ошибка: $ZIP выглядит обрезанным (нет End-of-Central-Directory)"
    rm -f "$ZIP"
    echo "перезапусти: bash fetch_checkpoints.sh"
    exit 1
fi

if command -v unzip >/dev/null 2>&1; then
    EXTRACT="unzip -q"
else
    EXTRACT="python3 -m zipfile -e"
fi
if ! $EXTRACT "$ZIP" .; then
    echo "ошибка распаковки — удаляю $ZIP, перезапусти для новой загрузки"
    rm -f "$ZIP"
    exit 1
fi
echo "готово: checkpoints/ на месте"
