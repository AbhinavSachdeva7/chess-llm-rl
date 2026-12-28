#!/usr/bin/env bash
# setup_stockfish.sh — Download and verify Stockfish 18 binary
set -euo pipefail

STOCKFISH_DIR="./stockfish"
mkdir -p "$STOCKFISH_DIR"

OS="$(uname -s 2>/dev/null || echo Windows)"

if [[ "$OS" == "Linux" ]]; then
    FILENAME="stockfish-ubuntu-x86-64-avx2.tar"
    URL="https://github.com/official-stockfish/Stockfish/releases/download/sf_18/${FILENAME}"
    DEST="$STOCKFISH_DIR/$FILENAME"
    BIN="$STOCKFISH_DIR/stockfish"

    if [[ -x "$BIN" ]] && printf "uci\nquit\n" | "$BIN" 2>/dev/null | grep -q "uciok"; then
        echo "Stockfish binary already verified at $BIN — skipping download."
        exit 0
    fi

    echo "Downloading Stockfish 18 for Linux..."
    curl -fSL --retry 3 -o "$DEST" "$URL"

    TMP_EXTRACT="$STOCKFISH_DIR/_extract_tmp"
    rm -rf "$TMP_EXTRACT"
    mkdir -p "$TMP_EXTRACT"
    tar -xf "$DEST" -C "$TMP_EXTRACT"
    rm -f "$DEST"

    SF_BIN="$(find "$TMP_EXTRACT" -name 'stockfish-ubuntu-x86-64-avx2' -type f | head -n1)"
    if [[ -z "$SF_BIN" ]]; then
        SF_BIN="$(find "$TMP_EXTRACT" -name 'stockfish*' -type f | head -n1)"
    fi
    if [[ -z "$SF_BIN" ]]; then
        echo "ERROR: Could not locate extracted Stockfish binary." >&2
        rm -rf "$TMP_EXTRACT"
        exit 1
    fi

    mv -f "$SF_BIN" "$BIN"
    rm -rf "$TMP_EXTRACT"
    chmod +x "$BIN"

    if ! printf "uci\nquit\n" | "$BIN" | grep -q "uciok"; then
        echo "ERROR: Downloaded Stockfish binary failed UCI check." >&2
        exit 1
    fi
    echo "Stockfish 18 verified at $BIN"

elif [[ "$OS" == "Windows_NT" || "$OS" == "Windows" || "$OS" =~ MINGW || "$OS" =~ MSYS || "$OS" =~ CYGWIN ]]; then
    FILENAME="stockfish-windows-x86-64-avx2.zip"
    URL="https://github.com/official-stockfish/Stockfish/releases/download/sf_18/${FILENAME}"
    DEST="$STOCKFISH_DIR/$FILENAME"
    BIN="$STOCKFISH_DIR/stockfish.exe"

    if [[ -f "$BIN" ]]; then
        echo "Stockfish binary already exists at $BIN — skipping download."
        exit 0
    fi

    echo "Downloading Stockfish 18 for Windows..."
    curl -fSL --retry 3 -o "$DEST" "$URL"

    TMP_EXTRACT="$STOCKFISH_DIR/_extract_tmp"
    rm -rf "$TMP_EXTRACT"
    mkdir -p "$TMP_EXTRACT"
    powershell -NoProfile -Command "Expand-Archive -Path '${DEST}' -DestinationPath '${TMP_EXTRACT}' -Force"
    rm -f "$DEST"

    SF_EXE="$(find "$TMP_EXTRACT" -name 'stockfish*.exe' -type f | head -n1)"
    if [[ -z "$SF_EXE" ]]; then
        echo "ERROR: Could not locate extracted Stockfish .exe." >&2
        rm -rf "$TMP_EXTRACT"
        exit 1
    fi

    mv -f "$SF_EXE" "$BIN"
    rm -rf "$TMP_EXTRACT"
    echo "Stockfish 18 installed at $BIN"

else
    echo "ERROR: Unsupported OS: $OS" >&2
    exit 1
fi
