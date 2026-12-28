@echo off
cd /d "%~dp0"
python sim/vectors.py || exit /b 1
iverilog -g2005-sv -s baud -o baud.vvp sim/baud.v rtl/uart.v && vvp baud.vvp || exit /b 1
iverilog -g2005-sv -Irtl -s tb -o original.vvp sim/tb.v rtl/board_top.v rtl/uart.v rtl/sr_top.v rtl/conv_layer.v rtl/tapmem.v rtl/mac.v rtl/requant.v && vvp original.vvp || exit /b 1
iverilog -g2005-sv -DSHARED_CORE -Irtl -s tb -o shared.vvp sim/tb.v rtl/board_top.v rtl/uart.v rtl/shared_core.v rtl/mac.v rtl/requant.v && vvp shared.vvp || exit /b 1
