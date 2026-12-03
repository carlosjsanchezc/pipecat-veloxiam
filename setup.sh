#!/usr/bin/env bash
# =============================================================================
# setup.sh — Instala Python 3.12 y deja corriendo el motor de voz Pipecat-Veloxiam
#
# Uso:
#   ./setup.sh            instala todo y arranca el servidor como servicio
#   ./setup.sh install    solo instala (Python 3.12 + .venv + dependencias)
#   ./setup.sh start      arranca el servicio
#   ./setup.sh stop       detiene el servicio
#   ./setup.sh restart    reinicia el servicio
#   ./setup.sh status     estado del servicio + GET /health
#   ./setup.sh logs       sigue el log en vivo
#   ./setup.sh run        corre en primer plano (Ctrl+C para salir)
#   ./setup.sh uninstall  quita el servicio (no borra .venv ni .env)
#
# Variables opcionales:
#   PIPECAT_HOST (default 127.0.0.1)  usa 0.0.0.0 para aceptar conexiones de fuera
#   PIPECAT_PORT (default 8000)
#   PIPECAT_SERVICE_MODE=nohup        fuerza proceso en segundo plano sin launchd/systemd
#
# Servicio:
#   macOS -> LaunchAgent (~/Library/LaunchAgents), arranca al iniciar sesión y
#            se reinicia si se cae.
#   Linux -> systemd (pide sudo), arranca con el sistema y se reinicia si se cae.
#   Sin launchd/systemd -> nohup con PID en logs/pipecat.pid.
# =============================================================================
set -euo pipefail

PY_VERSION="3.12"
APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="$APP_DIR/.venv"
LOG_DIR="$APP_DIR/logs"
LOG_FILE="$LOG_DIR/pipecat.log"
PID_FILE="$LOG_DIR/pipecat.pid"
HOST="${PIPECAT_HOST:-127.0.0.1}"
PORT="${PIPECAT_PORT:-8000}"
LABEL="com.veloxiam.pipecat"
SERVICE_NAME="pipecat-veloxiam"
OS="$(uname -s)"
# En servidores corriendo como root muchas veces no hay sudo instalado.
if [[ $EUID -eq 0 ]]; then SUDO=""; else SUDO="sudo"; fi

c_info()  { printf '\033[1;34m==>\033[0m %s\n' "$*"; }
c_ok()    { printf '\033[1;32m✔\033[0m  %s\n' "$*"; }
c_warn()  { printf '\033[1;33m!\033[0m  %s\n' "$*" >&2; }
c_err()   { printf '\033[1;31m✘\033[0m  %s\n' "$*" >&2; }
die()     { c_err "$*"; exit 1; }

service_mode() {
  if [[ "${PIPECAT_SERVICE_MODE:-}" == "nohup" ]]; then echo nohup; return; fi
  if [[ "$OS" == "Darwin" ]]; then echo launchd; return; fi
  if command -v systemctl >/dev/null 2>&1 && [[ -d /run/systemd/system ]]; then echo systemd; return; fi
  echo nohup
}

# ----------------------------------------------------------------------------
# 1. Python 3.12
# ----------------------------------------------------------------------------
is_py312() { [[ -x "$1" ]] && "$1" -c 'import sys; sys.exit(0 if sys.version_info[:2]==(3,12) else 1)' 2>/dev/null; }

find_python() {
  local c
  for c in \
    "$(command -v python${PY_VERSION} 2>/dev/null || true)" \
    /opt/homebrew/opt/python@${PY_VERSION}/bin/python${PY_VERSION} \
    /usr/local/opt/python@${PY_VERSION}/bin/python${PY_VERSION} \
    /usr/bin/python${PY_VERSION} \
    "$(command -v python3 2>/dev/null || true)"; do
    if [[ -n "$c" ]] && is_py312 "$c"; then echo "$c"; return 0; fi
  done
  return 1
}

ensure_uv() {
  export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
  if ! command -v uv >/dev/null 2>&1; then
    c_info "Instalando uv (gestor de Python de Astral)…"
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
  fi
  command -v uv >/dev/null 2>&1 || die "No se pudo instalar uv."
}

install_python() {
  if [[ "$OS" == "Darwin" ]]; then
    if ! command -v brew >/dev/null 2>&1 && [[ -x /opt/homebrew/bin/brew ]]; then
      eval "$(/opt/homebrew/bin/brew shellenv)"
    fi
    if command -v brew >/dev/null 2>&1; then
      c_info "Instalando python@${PY_VERSION} con Homebrew…"
      brew install python@${PY_VERSION}
      return
    fi
  elif [[ "$OS" == "Linux" ]] && command -v apt-get >/dev/null 2>&1; then
    c_info "Intentando instalar python${PY_VERSION} con apt (pide sudo)…"
    if $SUDO apt-get update -y && $SUDO apt-get install -y python${PY_VERSION} python${PY_VERSION}-venv python${PY_VERSION}-dev; then
      return
    fi
    c_warn "apt no tiene python${PY_VERSION}; uso uv."
  fi
  ensure_uv
  c_info "Instalando Python ${PY_VERSION} con uv…"
  uv python install "${PY_VERSION}"
}

get_python() {
  local py
  if py="$(find_python)"; then echo "$py"; return; fi
  install_python >&2
  if py="$(find_python)"; then echo "$py"; return; fi
  # Python instalado por uv (no queda en PATH por defecto)
  if command -v uv >/dev/null 2>&1; then
    py="$(uv python find "${PY_VERSION}" 2>/dev/null || true)"
    if [[ -n "$py" ]] && is_py312 "$py"; then echo "$py"; return; fi
  fi
  die "No encontré Python ${PY_VERSION} después de instalarlo."
}

# ----------------------------------------------------------------------------
# 2. .venv + dependencias
# ----------------------------------------------------------------------------
setup_venv() {
  local py="$1"
  if [[ -d "$VENV" ]] && ! is_py312 "$VENV/bin/python"; then
    local bak="$VENV.bak-$(date +%Y%m%d%H%M%S)"
    c_warn ".venv existe pero no funciona con Python ${PY_VERSION}; lo muevo a $(basename "$bak")"
    mv "$VENV" "$bak"
  fi
  if [[ ! -d "$VENV" ]]; then
    c_info "Creando .venv con $py"
    "$py" -m venv "$VENV"
  fi
  c_info "Instalando dependencias (requirements.txt)…"
  "$VENV/bin/python" -m pip install --upgrade pip wheel >/dev/null
  "$VENV/bin/python" -m pip install -r "$APP_DIR/requirements.txt"
  if [[ "$OS" == "Linux" ]]; then fix_opencv_linux; fi
  "$VENV/bin/python" -c 'import pipecat, fastapi, uvicorn, cv2' \
    || die "Las dependencias no importan bien; revisa la salida de pip."
  c_ok "Dependencias listas ($("$VENV/bin/python" --version))"
}

# Pipecat (SmallWebRTC) importa cv2. La rueda opencv-python necesita libGL, que
# un servidor sin escritorio no trae ("ImportError: libGL.so.1"). En Linux se
# cambia por opencv-python-headless (mismo módulo cv2, sin GUI) y, si aún falla,
# se instalan las librerías de sistema con apt.
fix_opencv_linux() {
  local py="$VENV/bin/python" ver
  if "$py" -m pip show opencv-python >/dev/null 2>&1; then
    ver="$("$py" -m pip show opencv-python | awk '/^Version:/{print $2}')"
    c_info "Cambiando opencv-python por opencv-python-headless ${ver} (servidor sin GUI)…"
    "$py" -m pip uninstall -y opencv-python >/dev/null
    "$py" -m pip install "opencv-python-headless==${ver}" >/dev/null \
      || "$py" -m pip install opencv-python-headless >/dev/null
  fi
  "$py" -c 'import cv2' 2>/dev/null && return 0
  if command -v apt-get >/dev/null 2>&1; then
    c_info "Instalando librerías de sistema para OpenCV (libgl1, libglib2.0-0)…"
    $SUDO apt-get update -y >/dev/null
    $SUDO apt-get install -y libgl1 libglib2.0-0 >/dev/null || true
  fi
  "$py" -c 'import cv2' 2>/dev/null || c_warn "cv2 sigue sin importar; revisa: $py -c 'import cv2'"
}

# ----------------------------------------------------------------------------
# 3. .env
# ----------------------------------------------------------------------------
env_value() {  # valor de una variable en .env, sin comentario ni comillas
  local v
  v="$(grep -E "^[[:space:]]*$1=" "$APP_DIR/.env" | tail -n1 | cut -d= -f2- || true)"
  v="${v%%#*}"; v="$(echo "$v" | xargs 2>/dev/null || echo "$v")"
  echo "$v"
}

check_env() {
  if [[ ! -f "$APP_DIR/.env" ]]; then
    cp "$APP_DIR/.env.example" "$APP_DIR/.env"
    chmod 600 "$APP_DIR/.env"
    die "Creé .env desde .env.example. Rellena DEEPGRAM_API_KEY, CARTESIA_API_KEY y LLM_RESPONSE_URL y vuelve a correr ./setup.sh"
  fi
  local missing=() v
  for v in DEEPGRAM_API_KEY CARTESIA_API_KEY LLM_RESPONSE_URL; do
    [[ -n "$(env_value "$v")" ]] || missing+=("$v")
  done
  if (( ${#missing[@]} )); then
    die "Faltan valores en .env: ${missing[*]}"
  fi
  c_ok ".env con las variables requeridas"
}

# ----------------------------------------------------------------------------
# 4. Servicio
# ----------------------------------------------------------------------------
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
UNIT="/etc/systemd/system/$SERVICE_NAME.service"

run_cmd() { echo "$VENV/bin/python -m uvicorn main:app --host $HOST --port $PORT"; }

write_launchd() {
  mkdir -p "$(dirname "$PLIST")" "$LOG_DIR"
  cat > "$PLIST" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>$LABEL</string>
  <key>WorkingDirectory</key><string>$APP_DIR</string>
  <key>ProgramArguments</key>
  <array>
    <string>$VENV/bin/python</string>
    <string>-m</string><string>uvicorn</string><string>main:app</string>
    <string>--host</string><string>$HOST</string>
    <string>--port</string><string>$PORT</string>
  </array>
  <key>EnvironmentVariables</key>
  <dict><key>PYTHONUNBUFFERED</key><string>1</string></dict>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>ThrottleInterval</key><integer>10</integer>
  <key>StandardOutPath</key><string>$LOG_FILE</string>
  <key>StandardErrorPath</key><string>$LOG_FILE</string>
</dict>
</plist>
EOF
}

write_systemd() {
  local tmp; tmp="$(mktemp)"
  cat > "$tmp" <<EOF
[Unit]
Description=Pipecat-Veloxiam voice engine
After=network-online.target
Wants=network-online.target

[Service]
User=$(id -un)
WorkingDirectory=$APP_DIR
Environment=PYTHONUNBUFFERED=1
ExecStart=$(run_cmd)
Restart=always
RestartSec=5
StandardOutput=append:$LOG_FILE
StandardError=append:$LOG_FILE

[Install]
WantedBy=multi-user.target
EOF
  mkdir -p "$LOG_DIR"
  $SUDO mv "$tmp" "$UNIT"
  $SUDO chmod 644 "$UNIT"
  $SUDO systemctl daemon-reload
  $SUDO systemctl enable "$SERVICE_NAME" >/dev/null
}

nohup_running() { [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; }

port_in_use() {
  if command -v lsof >/dev/null 2>&1; then lsof -iTCP:"$PORT" -sTCP:LISTEN -t >/dev/null 2>&1
  else (exec 3<>"/dev/tcp/127.0.0.1/$PORT") 2>/dev/null; fi
}

start_service() {
  [[ -x "$VENV/bin/python" ]] || die "No hay .venv; corre primero ./setup.sh install"
  check_env
  mkdir -p "$LOG_DIR"
  local mode; mode="$(service_mode)"
  stop_service quiet
  if port_in_use; then
    die "El puerto $PORT ya está en uso por otro proceso. Detenlo o usa PIPECAT_PORT=<otro>."
  fi
  case "$mode" in
    launchd)
      write_launchd
      launchctl bootstrap "gui/$(id -u)" "$PLIST" 2>/dev/null || launchctl load -w "$PLIST"
      ;;
    systemd)
      write_systemd
      $SUDO systemctl restart "$SERVICE_NAME"
      ;;
    nohup)
      cd "$APP_DIR"
      PYTHONUNBUFFERED=1 nohup $(run_cmd) >>"$LOG_FILE" 2>&1 &
      echo $! > "$PID_FILE"
      ;;
  esac
  c_info "Arrancando ($mode) en http://$HOST:$PORT …"
  wait_health
}

stop_service() {
  local mode; mode="$(service_mode)"
  case "$mode" in
    launchd)
      launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null || { [[ -f "$PLIST" ]] && launchctl unload "$PLIST" 2>/dev/null; } || true ;;
    systemd)
      [[ -f "$UNIT" ]] && $SUDO systemctl stop "$SERVICE_NAME" || true ;;
    nohup)
      if nohup_running; then kill "$(cat "$PID_FILE")"; sleep 1; fi
      rm -f "$PID_FILE" ;;
  esac
  [[ "${1:-}" == "quiet" ]] || c_ok "Servicio detenido"
}

health_url() { local h="$HOST"; [[ "$h" == "0.0.0.0" ]] && h="127.0.0.1"; echo "http://$h:$PORT/health"; }

wait_health() {
  local i
  for i in $(seq 1 60); do
    if curl -fsS "$(health_url)" >/dev/null 2>&1; then
      c_ok "Servidor corriendo: $(curl -fsS "$(health_url)")"
      c_info "Log: $LOG_FILE"
      return 0
    fi
    sleep 1
  done
  c_err "El servidor no respondió en 60 s. Últimas líneas del log:"
  tail -n 40 "$LOG_FILE" 2>/dev/null || true
  exit 1
}

status_service() {
  local mode; mode="$(service_mode)"
  case "$mode" in
    launchd) launchctl print "gui/$(id -u)/$LABEL" 2>/dev/null | grep -E '^\s*(state|pid|last exit code)' || echo "LaunchAgent no cargado" ;;
    systemd) systemctl --no-pager status "$SERVICE_NAME" | head -n 5 || true ;;
    nohup)   nohup_running && echo "Corriendo (pid $(cat "$PID_FILE"))" || echo "No está corriendo" ;;
  esac
  if curl -fsS "$(health_url)" 2>/dev/null; then echo; else c_warn "GET /health no responde"; fi
}

uninstall_service() {
  stop_service quiet
  case "$(service_mode)" in
    launchd) rm -f "$PLIST" ;;
    systemd) if [[ -f "$UNIT" ]]; then $SUDO systemctl disable "$SERVICE_NAME" >/dev/null 2>&1 || true; $SUDO rm -f "$UNIT"; $SUDO systemctl daemon-reload; fi ;;
  esac
  c_ok "Servicio eliminado (.venv y .env se conservan)"
}

do_install() {
  c_info "Proyecto: $APP_DIR"
  local py; py="$(get_python)"
  c_ok "Python ${PY_VERSION}: $py"
  setup_venv "$py"
  check_env
}

case "${1:-all}" in
  all)       do_install; start_service ;;
  install)   do_install ;;
  start)     start_service ;;
  stop)      stop_service ;;
  restart)   stop_service quiet; start_service ;;
  status)    status_service ;;
  logs)      touch "$LOG_FILE" 2>/dev/null || true; tail -n 100 -f "$LOG_FILE" ;;
  run)       check_env; cd "$APP_DIR"; exec $(run_cmd) ;;
  uninstall) uninstall_service ;;
  -h|--help|help) sed -n '2,27p' "$0" ;;
  *) die "Comando desconocido: $1 (usa ./setup.sh help)" ;;
esac
