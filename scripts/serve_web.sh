#!/usr/bin/env bash
# 启动 SuperMap 可视化页面 (Rerun web viewer)
# 用法: bash scripts/serve_web.sh [rrd文件] [web端口]
set -e
RRD=${1:-/home/jx/codes/SuperMap/outputs/supermap.rrd}
PORT=${2:-9090}
RERUN=/home/jx/miniconda3/envs/mast3r-slam/bin/rerun
pkill -f "rerun --serve-web" 2>/dev/null || true
sleep 1
echo "Serving $RRD"
echo "浏览器打开: http://127.0.0.1:$PORT/?url=rerun%2Bhttp%3A%2F%2Flocalhost%3A9876%2Fproxy"
exec $RERUN --serve-web "$RRD" --bind 0.0.0.0 --web-viewer-port "$PORT" --server-memory-limit 2GB
