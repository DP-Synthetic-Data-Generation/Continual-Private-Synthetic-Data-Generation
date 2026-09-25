# Completed London binary runtime plots, n=200

All k=4,8,16 sweeps contain 10 successful trials per mechanism at each horizon T=50,100,...,500 (600 timings). rho=beta=0.05. Violin distributions show individual mechanism-call times; curves show arithmetic means. External data loading, shared truth preparation, error evaluation and plotting are outside the timers.

- k=4: [london_smartmeter_binary_n200_k4_dfc6228b_runtime_vs_T.png](../london_smartmeter_binary_n200_k4_dfc6228b_runtime_vs_T.png) and [PDF](../london_smartmeter_binary_n200_k4_dfc6228b_runtime_vs_T.pdf).
- k=8: [london_smartmeter_binary_n200_k8_ac10bd87_runtime_vs_T.png](../london_smartmeter_binary_n200_k8_ac10bd87_runtime_vs_T.png) and [PDF](../london_smartmeter_binary_n200_k8_ac10bd87_runtime_vs_T.pdf).
- k=16: [london_smartmeter_binary_n200_k16_3cddc077_runtime_vs_T.png](../london_smartmeter_binary_n200_k16_3cddc077_runtime_vs_T.png) and [PDF](../london_smartmeter_binary_n200_k16_3cddc077_runtime_vs_T.pdf).

PNG/PDF copies: outputs-v2-selected/running_time/ and experiment-figures-v3/running_time/.
Speedup factors are ratios of unrounded mean durations at the same horizon, in speedup_ratios.csv.
London categorical n=200 sweeps are not saved; categorical comparisons still refer to n=946.
