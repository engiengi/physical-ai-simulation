#!/usr/bin/env bash
# One persistent, localhost-only desktop for the course's MuJoCo/SAPIEN windows.
set -euo pipefail
state="${XDG_RUNTIME_DIR:-/tmp}/physical-ai-desktop-${UID}"
export DISPLAY=:98
export XAUTHORITY="$state/Xauthority"
case "${1:-status}" in
  install)
    sudo apt-get update
    sudo apt-get install -y xvfb x11vnc novnc websockify openbox xauth x11-utils
    ;;
  start)
    for program in Xvfb x11vnc websockify openbox xauth; do command -v "$program" >/dev/null || { echo "Run: bash 도구/course_desktop.sh install"; exit 1; }; done
    mkdir -p "$state"; chmod 700 "$state"
    if [[ -f "$state/x.pid" ]] && kill -0 "$(cat "$state/x.pid")" 2>/dev/null; then
      echo 'Desktop already running. Use the env command in your simulation terminal.'; exit 0
    fi
    [[ ! -e /tmp/.X98-lock ]] || { echo 'Display :98 is occupied; inspect it before starting.'; exit 1; }
    touch "$XAUTHORITY"; chmod 600 "$XAUTHORITY"
    xauth -f "$XAUTHORITY" add "$DISPLAY" . "$(od -An -N16 -tx1 /dev/urandom | tr -d ' \n')"
    nohup Xvfb "$DISPLAY" -screen 0 1600x1000x24 -nolisten tcp -auth "$XAUTHORITY" >"$state/x.log" 2>&1 & echo $! >"$state/x.pid"
    for attempt in {1..40}; do xdpyinfo >/dev/null 2>&1 && break; sleep .25; done
    xdpyinfo >/dev/null
    nohup openbox >"$state/wm.log" 2>&1 & echo $! >"$state/wm.pid"
    nohup x11vnc -display "$DISPLAY" -auth "$XAUTHORITY" -localhost -rfbport 5902 -forever -shared -nopw >"$state/vnc.log" 2>&1 & echo $! >"$state/vnc.pid"
    nohup websockify --web=/usr/share/novnc 127.0.0.1:6081 127.0.0.1:5902 >"$state/web.log" 2>&1 & echo $! >"$state/web.pid"
    echo 'Connect through SSH port 6081. Browser: http://localhost:6081/vnc.html'
    ;;
  env)
    printf 'export DISPLAY=%q\nexport XAUTHORITY=%q\nexport MUJOCO_GL=glfw\nunset PYOPENGL_PLATFORM\n' "$DISPLAY" "$XAUTHORITY"
    ;;
  stop)
    for name in web vnc wm x; do
      pidfile="$state/$name.pid"
      [[ -f "$pidfile" ]] || continue
      pid=$(cat "$pidfile")
      # Only our UID and the expected executable can be stopped.
      case "$name" in web) expected=websockify;; vnc) expected=x11vnc;; wm) expected=openbox;; x) expected=Xvfb;; esac
      if [[ "$(stat -c %u "/proc/$pid" 2>/dev/null || true)" == "$UID" ]] && tr '\0' ' ' <"/proc/$pid/cmdline" 2>/dev/null | grep -q "$expected"; then kill "$pid"; fi
      rm -f "$pidfile"
    done
    ;;
  status) [[ -f "$state/x.pid" ]] && kill -0 "$(cat "$state/x.pid")" 2>/dev/null && echo running || echo stopped;;
  *) echo 'Usage: course_desktop.sh install|start|env|status|stop'; exit 2;;
esac
