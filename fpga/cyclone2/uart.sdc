create_clock -name clk50 -period 20.000 [get_ports {clk50}]
derive_clock_uncertainty
# Human-visible LED pins have no external synchronous timing requirement.
set_false_path -to [get_ports {heartbeat_n loaded_n busy_n uart_tx}]
set_false_path -from [get_ports {uart_rx}]
