#!/bin/sh
# 沙箱启动脚本：处理端口兜底，清除可能为空的 Streamlit 端口环境变量
unset STREAMLIT_SERVER_PORT
PORT="${PORT:-3000}"
cd "$(dirname "$0")"
exec streamlit run src/app.py \
  --server.port="$PORT" \
  --server.address=0.0.0.0 \
  --server.headless=true \
  --browser.gatherUsageStats=false
