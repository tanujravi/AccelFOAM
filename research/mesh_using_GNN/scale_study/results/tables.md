### S_np1  (reference p-solve 0.81 s, repeat spread ~0.022)

| procAgglom | mergeLevels | c2 | c10 | c50 | c250 | c1000 |
|---|---|---|---|---|---|---|
| none | 1 | 0.932 | 1.000 | 0.937 | 1.005 | inf |
| none | 2 | 0.750 | 0.728 | **0.713** | 0.973 | 1.297 |

best ('none', 2, 50); within noise: [('none', 2, 50), ('none', 2, 10)]

### M_np1  (reference p-solve 7.45 s, repeat spread ~0.013)

| procAgglom | mergeLevels | c2 | c10 | c50 | c250 | c1000 |
|---|---|---|---|---|---|---|
| none | 1 | 0.995 | 1.000 | 0.990 | 1.001 | 1.062 |
| none | 2 | 0.794 | **0.730** | 0.737 | 0.736 | 0.816 |

best ('none', 2, 10); within noise: [('none', 2, 10), ('none', 2, 250), ('none', 2, 50)]

### M_np2  (reference p-solve 5.64 s, repeat spread ~0.020)

| procAgglom | mergeLevels | c2 | c10 | c50 | c250 | c1000 |
|---|---|---|---|---|---|---|
| eager | 1 | 1.229 | 1.240 | 1.218 | 1.306 | 1.526 |
| eager | 2 | 0.789 | 0.784 | 0.791 | 0.843 | 1.191 |
| masterCoarsest | 1 | 0.984 | 1.000 | 1.007 | 1.051 | 1.359 |
| masterCoarsest | 2 | **0.730** | 0.739 | 0.743 | 0.830 | 1.213 |
| none | 1 | 0.994 | 1.000 | 0.997 | 1.032 | 1.196 |
| none | 2 | 0.737 | 0.736 | 0.731 | 0.788 | 1.048 |

best ('masterCoarsest', 2, 2); within noise: [('masterCoarsest', 2, 2), ('none', 2, 50), ('none', 2, 10), ('none', 2, 2), ('masterCoarsest', 2, 10), ('masterCoarsest', 2, 50)]

### M_np6  (reference p-solve 2.41 s, repeat spread ~0.078)

| procAgglom | mergeLevels | c2 | c10 | c50 | c250 | c1000 |
|---|---|---|---|---|---|---|
| eager | 1 | 1.724 | 1.736 | 1.792 | 2.219 | 3.548 |
| eager | 2 | 0.949 | 0.971 | 1.020 | 1.319 | 1.551 |
| masterCoarsest | 1 | 1.037 | 1.050 | 1.150 | 1.706 | 4.517 |
| masterCoarsest | 2 | **0.753** | 0.766 | 0.923 | 1.535 | inf |
| none | 1 | 1.023 | 1.000 | 1.064 | 1.170 | 1.639 |
| none | 2 | 0.784 | 0.788 | 0.821 | 0.962 | 1.613 |

best ('masterCoarsest', 2, 2); within noise: [('masterCoarsest', 2, 2), ('masterCoarsest', 2, 10), ('none', 2, 2), ('none', 2, 10), ('none', 2, 50)]

### L_np6  (reference p-solve 10.99 s, repeat spread ~0.015)

| procAgglom | mergeLevels | c2 | c10 | c50 | c250 | c1000 |
|---|---|---|---|---|---|---|
| eager | 1 | 1.742 | 1.745 | 1.758 | 2.099 | 3.482 |
| eager | 2 | 1.020 | 1.022 | 1.049 | 1.514 | 2.692 |
| masterCoarsest | 1 | 0.986 | 0.993 | 1.023 | 1.459 | 3.086 |
| masterCoarsest | 2 | 0.813 | 0.817 | 0.863 | 1.383 | 3.407 |
| none | 1 | 0.998 | 1.000 | 0.993 | 1.062 | 1.368 |
| none | 2 | **0.807** | 0.820 | 0.832 | 0.922 | 1.329 |

best ('none', 2, 2); within noise: [('none', 2, 2), ('masterCoarsest', 2, 2), ('masterCoarsest', 2, 10), ('none', 2, 10)]

| point | best (procAgglom, mergeLevels, c) | rel | within noise |
|---|---|---|---|
| S_np1 | ('none', 2, 50) | 0.713 | 2 configs |
| M_np1 | ('none', 2, 10) | 0.730 | 3 configs |
| M_np2 | ('masterCoarsest', 2, 2) | 0.730 | 6 configs |
| M_np6 | ('masterCoarsest', 2, 2) | 0.753 | 5 configs |
| L_np6 | ('none', 2, 2) | 0.807 | 4 configs |
