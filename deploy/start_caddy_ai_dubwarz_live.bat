@echo off
title Caddy HTTPS Reverse Proxy — https://ai.dubwarz.live -> 127.0.0.1:8912
set CADDY_EXE=caddy
if exist "C:\STARTUPSAAS\caddy.exe" set CADDY_EXE=C:\STARTUPSAAS\caddy.exe
"%CADDY_EXE%" validate --config "E:\PROJECTS\jinxai-rf-compute\deploy\Caddyfile.ai.dubwarz.live"
"%CADDY_EXE%" run --config "E:\PROJECTS\jinxai-rf-compute\deploy\Caddyfile.ai.dubwarz.live"
pause
