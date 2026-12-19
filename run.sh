#!/bin/bash
# InteriorAR Studio Başlatma Betiği
# Proje kök dizinini çözer ve yerel .venv Python ortamıyla uygulamayı çalıştırır.
DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"
cd "$DIR"

echo "Starting InteriorAR..."
"$DIR/.venv/bin/python3" "$DIR/main.py" "$@"
